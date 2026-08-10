#!/usr/bin/env python3
"""
Client MCP FundedNext - Analyse Complète & Multi-Comptes (Mode Manuel & Automatique)
- Calcule la durée moyenne globale, des trades gagnants et perdants.
- Top 3 des durées de trade optimales.
- Top 3 des meilleurs jours de prise de position.
- Top 3 des meilleures et mauvaises heures d'entrée (Heure de Dakar GMT+0).
- Classements par ordre décroissant de performance.

Usage (Mode Manuel) :
  python main.py --token "VOTRE_TOKEN" --accounts 14113303 14113304 --export
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

DEFAULT_URL = os.environ.get("FUNDEDNEXT_MCP_URL", "https://mcp.fundednext.com")
PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"]


def safe_float(val: Any) -> float:
    """Convertit de manière sécurisée n'importe quelle valeur numérique/texte en float."""
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.replace("$", "").replace(",", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    if isinstance(val, dict):
        for k in ["value", "amount", "val", "current", "balance", "total", "loss", "equity", "drawdown"]:
            if k in val and val[k] is not None:
                res = safe_float(val[k])
                if res != 0.0 or val[k] in (0, 0.0, "0", "0.0"):
                    return res
        for v in val.values():
            res = safe_float(v)
            if res != 0.0 or v in (0, 0.0, "0", "0.0"):
                return res
        return 0.0
    return 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extraction et analyse avancée des trades multi-comptes FundedNext."
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("FUNDEDNEXT_BEARER_TOKEN"),
        help="Jeton Bearer FundedNext.",
    )
    parser.add_argument(
        "--accounts",
        nargs="*",
        default=[],
        help="Numéros de compte spécifiques (ex: --accounts 14113303 14113304).",
    )
    parser.add_argument(
        "--account",
        default=None,
        help="Rétrocompatibilité compte unique.",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"URL du serveur MCP. Défaut : {DEFAULT_URL}",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Exporte l'historique fusionné dans 'all_trades_combined.csv'.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Timeout HTTP en secondes.",
    )
    return parser.parse_args()


def deep_find_key(data: Any, target_keys: List[str]) -> Any:
    targets = [k.lower() for k in target_keys]
    if isinstance(data, dict):
        for k, v in data.items():
            if k.lower() in targets and v is not None and v != "":
                return v
            res = deep_find_key(v, target_keys)
            if res is not None:
                return res
    elif isinstance(data, list):
        for item in data:
            res = deep_find_key(item, target_keys)
            if res is not None:
                return res
    return None


def extract_accounts_from_payload(data: Any) -> List[Dict[str, Any]]:
    accounts = []
    if isinstance(data, list):
        for elem in data:
            if isinstance(elem, dict):
                accounts.append(elem)
    elif isinstance(data, dict):
        for k in ["accounts", "data", "result", "items"]:
            if k in data and isinstance(data[k], list):
                return extract_accounts_from_payload(data[k])
        if "login" in data or "id" in data or "account_id" in data:
            accounts.append(data)
    return accounts


class FundedNextMCPClient:
    def __init__(self, base_url: str, token: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session_id: Optional[str] = None
        self.protocol_version: Optional[str] = None
        self._rpc_id = 0
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "User-Agent": "check_fundednext.py/2.2",
            }
        )

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method, "id": self._next_id()}
        if params is not None:
            payload["params"] = params

        headers = {}
        if self.protocol_version:
            headers["Mcp-Protocol-Version"] = self.protocol_version
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        response = self.session.post(self.base_url, headers=headers, data=json.dumps(payload), timeout=self.timeout)
        if not self.session_id and response.headers.get("Mcp-Session-Id"):
            self.session_id = response.headers["Mcp-Session-Id"]

        data = response.json() if "application/json" in response.headers.get("Content-Type", "") else json.loads(response.text)
        if isinstance(data, dict) and "result" in data:
            return data["result"]
        return data

    def initialize(self) -> Dict[str, Any]:
        result = self.rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSIONS[0],
            "capabilities": {},
            "clientInfo": {"name": "check_fundednext.py", "version": "2.2.0"},
        })
        self.protocol_version = result.get("protocolVersion", PROTOCOL_VERSIONS[0])
        return result

    def list_tools(self) -> List[Dict[str, Any]]:
        result = self.rpc("tools/list", {})
        return result.get("tools", []) if isinstance(result, dict) else []

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return self.rpc("tools/call", {"name": name, "arguments": arguments})


def parse_payload_data(payload: Dict[str, Any]) -> Any:
    if isinstance(payload, dict) and "content" in payload:
        content = payload.get("content", [])
        if isinstance(content, list) and content and "text" in content[0]:
            try:
                return json.loads(content[0]["text"])
            except Exception:
                return content[0]["text"]
    return payload


def convert_series_to_dakar_datetime(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return series
    s_numeric = pd.to_numeric(series, errors="coerce")
    if s_numeric.notna().sum() > 0 and (s_numeric.dropna() > 1e8).all():
        sample_val = s_numeric.dropna().iloc[0]
        dt_series = pd.to_datetime(s_numeric, unit="ms" if sample_val > 1e11 else "s", utc=True)
    else:
        dt_series = pd.to_datetime(series, errors="coerce", utc=True)

    if dt_series.dt.tz is None:
        dt_series = dt_series.dt.tz_localize("+03:00")
    else:
        dt_series = dt_series.dt.tz_convert("+03:00")
    return dt_series.dt.tz_convert("Africa/Dakar")


def fetch_all_paginated_trades(client: FundedNextMCPClient, tool_name: str, account_id: str) -> List[Dict[str, Any]]:
    all_trades: List[Dict[str, Any]] = []
    page = 1
    last_page = 1

    while page <= last_page:
        res = client.call_tool(tool_name, {"account_id": str(account_id), "page": page, "per_page": 50})
        parsed = parse_payload_data(res)

        if isinstance(parsed, dict):
            batch = parsed.get("data", [])
            if isinstance(batch, list):
                all_trades.extend(batch)
            if "last_page" in parsed:
                last_page = int(parsed["last_page"])
        elif isinstance(parsed, list):
            all_trades.extend(parsed)
            break
        else:
            break

        page += 1
        if page > 50:
            break

    return all_trades


def format_duration(minutes: float) -> str:
    if math.isnan(minutes) or minutes < 0:
        return "0 min"
    if minutes < 60:
        return f"{minutes:.1f} min"
    hours = minutes / 60.0
    return f"{hours:.1f} hrs ({int(minutes)} min)"


# ==============================================================================
# MODULE D'ANALYSE DU GRAND HISTORIQUE CUMULÉ
# ==============================================================================

def analyser_grand_historique_cumule(df: pd.DataFrame, total_accounts: int) -> None:
    print("\n" + "=" * 75)
    print(f" 📈 ANALYSE DU GRAND HISTORIQUE CUMULÉ ({len(df)} TRADES DEPUIS {total_accounts} COMPTES)")
    print("=" * 75)

    if df.empty:
        print("Aucun trade trouvé dans l'historique fusionné.")
        return

    # Tri chronologique strict par heure d'ouverture à Dakar
    df = df.sort_values("open_dt_dakar").reset_index(drop=True)

    # Reconstitution de la courbe de profit cumulé
    df["cum_profit"] = df["profit"].cumsum()
    df["peak_profit"] = df["cum_profit"].cummax()
    df["drawdown_val"] = df["cum_profit"] - df["peak_profit"]

    # Calcul de la durée du trade en minutes
    if "duration_min" not in df.columns or df["duration_min"].isna().all():
        df["duration_min"] = (df["close_dt_dakar"] - df["open_dt_dakar"]).dt.total_seconds() / 60.0

    # Découpage en tranches de durée
    bins = [0, 15, 60, 240, 720, float('inf')]
    labels = ["< 15 min", "15 min - 1h", "1h - 4h", "4h - 12h", "> 12h"]
    df["duration_range"] = pd.cut(df["duration_min"], bins=bins, labels=labels, right=False)

    # Séparation Gains / Pertes
    wins = df[df["profit"] > 0]
    losses = df[df["profit"] < 0]
    be = df[df["profit"] == 0]

    n_trades = len(df)
    n_wins = len(wins)
    n_losses = len(losses)

    pnl_total = df["profit"].sum()
    gross_profit = wins["profit"].sum()
    gross_loss = abs(losses["profit"].sum())

    win_rate = (n_wins / n_trades * 100) if n_trades > 0 else 0.0
    avg_win = wins["profit"].mean() if not wins.empty else 0.0
    avg_loss = abs(losses["profit"].mean()) if not losses.empty else 0.0

    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)

    max_drawdown_dollar = abs(df["drawdown_val"].min()) if not df.empty else 0.0

    # Durées moyennes
    avg_duration_all = df["duration_min"].mean() if not df.empty else 0.0
    avg_duration_win = wins["duration_min"].mean() if not wins.empty else 0.0
    avg_duration_loss = losses["duration_min"].mean() if not losses.empty else 0.0

    print("\n--- 1. BILAN GLOBAL DU PORTEFEUILLE FUSIONNÉ ---")
    print(f"• Nombre Total de Trades  : {n_trades} (Gagnants: {n_wins} | Perdants: {n_losses} | BE: {len(be)})")
    print(f"• PnL Cumulé Total        : ${pnl_total:+,.2f}")
    print(f"• Win Rate Global         : {win_rate:.2f}%")
    print(f"• Profit Factor           : {profit_factor:.2f}")
    print(f"• Gain Moyen par Trade    : ${avg_win:,.2f}")
    print(f"• Perte Moyenne par Trade : ${avg_loss:,.2f}")
    print(f"• Ratio Gain/Perte (R:R)  : 1 : {payoff_ratio:.2f}")
    print(f"• Espérance Mathématique  : ${expectancy:+,.2f} / trade")
    print(f"• Max Drawdown Cumulé     : -${max_drawdown_dollar:,.2f}")

    print("\n--- 2. DURÉES MOYENNES DES TRADES ---")
    print(f"• Durée Moyenne Globale   : {format_duration(avg_duration_all)}")
    print(f"• Durée Moyenne Gagnants  : {format_duration(avg_duration_win)}")
    print(f"• Durée Moyenne Perdants  : {format_duration(avg_duration_loss)}")

    # 3. TOP 3 TRANCHES DE DURÉE OPTIMALE
    print("\n--- 3. TOP 3 TRANCHES DE DURÉE OPTIMALE (PAR PnL DÉCROISSANT) ---")
    dur_stats = df.groupby("duration_range", observed=False).agg(
        PnL=("profit", "sum"),
        Trades=("profit", "count"),
        WinRate=("profit", lambda x: (x > 0).mean() * 100 if len(x) > 0 else 0)
    ).sort_values("PnL", ascending=False)

    top3_duration = dur_stats.head(3)
    for rank, (tranche, row) in enumerate(top3_duration.iterrows(), 1):
        print(f"  {rank}. Tranche [{tranche:<12}] : PnL = ${row['PnL']:+10,.2f} | {int(row['Trades']):3d} trades | WinRate = {row['WinRate']:5.1f}%")

    # 4. TOP 3 MEILLEURS JOURS DE PRISE DE POSITION
    print("\n--- 4. TOP 3 MEILLEURS JOURS DE PRISE DE POSITION (PAR PnL DÉCROISSANT) ---")
    day_stats = df.groupby("open_day_name").agg(
        PnL=("profit", "sum"),
        Trades=("profit", "count"),
        WinRate=("profit", lambda x: (x > 0).mean() * 100 if len(x) > 0 else 0)
    ).sort_values("PnL", ascending=False)

    top3_days = day_stats.head(3)
    for rank, (day, row) in enumerate(top3_days.iterrows(), 1):
        print(f"  {rank}. {day:<10} : PnL = ${row['PnL']:+10,.2f} | {int(row['Trades']):3d} trades | WinRate = {row['WinRate']:5.1f}%")

    # 5. TOP 3 BONNES HEURES D'ENTRÉE (DAKAR GMT+0)
    print("\n--- 5. TOP 3 DES BONNES HEURES D'ENTRÉE (DAKAR GMT+0 - PAR PnL DÉCROISSANT) ---")
    hour_stats = df.groupby("open_hour").agg(
        PnL=("profit", "sum"),
        Trades=("profit", "count"),
        WinRate=("profit", lambda x: (x > 0).mean() * 100 if len(x) > 0 else 0)
    ).sort_values("PnL", ascending=False)

    top3_best_hours = hour_stats.head(3)
    for rank, (hour, row) in enumerate(top3_best_hours.iterrows(), 1):
        print(f"  {rank}. {hour:02d}h00 Dakar : PnL = ${row['PnL']:+10,.2f} | {int(row['Trades']):3d} trades | WinRate = {row['WinRate']:5.1f}%")

    # 6. TOP 3 MAUVAISES HEURES D'ENTRÉE (DAKAR GMT+0)
    print("\n--- 6. TOP 3 DES MAUVAISES HEURES D'ENTRÉE (DAKAR GMT+0 - DE LA PIRE À LA MOINS PIRE) ---")
    worst_hours_sorted = hour_stats.sort_values("PnL", ascending=True).head(3)
    for rank, (hour, row) in enumerate(worst_hours_sorted.iterrows(), 1):
        print(f"  {rank}. {hour:02d}h00 Dakar : PnL = ${row['PnL']:+10,.2f} | {int(row['Trades']):3d} trades | WinRate = {row['WinRate']:5.1f}%")

    # 7. PERFORMANCE PAR INSTRUMENT / ACTIF
    if "symbol" in df.columns or "pair" in df.columns:
        sym_col = "symbol" if "symbol" in df.columns else "pair"
        print("\n--- 7. PERFORMANCE PAR INSTRUMENT / ACTIF (PAR PnL DÉCROISSANT) ---")
        symbol_stats = df.groupby(sym_col).agg(
            Trades=("profit", "count"),
            PnL_Total=("profit", "sum"),
            Win_Rate=("profit", lambda x: (x > 0).mean() * 100 if len(x) > 0 else 0),
            Gain_Moyen=("profit", lambda x: x[x > 0].mean() if (x > 0).any() else 0),
            Perte_Moyenne=("profit", lambda x: abs(x[x < 0].mean()) if (x < 0).any() else 0)
        ).sort_values("PnL_Total", ascending=False)

        print(symbol_stats.to_string())


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> int:
    args = parse_args()
    if not args.token:
        print("Erreur : aucun jeton fourni. Utilisez --token.", file=sys.stderr)
        return 2

    client = FundedNextMCPClient(base_url=args.url, token=args.token, timeout=args.timeout)

    try:
        client.initialize()
        tools = client.list_tools()
        tool_map = {t.get("name"): t for t in tools if isinstance(t, dict)}

        account_targets: List[Dict[str, Any]] = []

        # Mode Manuel
        manual_accounts = args.accounts if args.accounts else ([args.account] if args.account else [])

        if manual_accounts:
            print(f"\n🔍 Mode Manuel Activé : Traitement des comptes {manual_accounts}")
            for acc in manual_accounts:
                account_targets.append({"login": acc, "account_id": None})
        else:
            # Mode Automatique de Secours
            print("\n🤖 Mode Automatique : Recherche de vos comptes...")
            if "get_accounts" in tool_map:
                res_accounts = client.call_tool("get_accounts", {})
                parsed_accs = parse_payload_data(res_accounts)
                extracted = extract_accounts_from_payload(parsed_accs)

                for item in extracted:
                    login = item.get("login", item.get("account_number", item.get("id")))
                    acc_id = item.get("account_id", item.get("id"))
                    if login or acc_id:
                        account_targets.append({"login": str(login or acc_id), "account_id": str(acc_id or login)})

                print(f"✅ {len(account_targets)} compte(s) détecté(s).")
            else:
                print("⚠️ Impossible d'obtenir la liste automatiquement. Spécifiez --accounts.")
                return 1

        all_trades_list: List[Dict[str, Any]] = []

        print(f"\n🚀 TÉLÉCHARGEMENT DE L'HISTORIQUE SUR LES COMPTES SÉLECTIONNÉS...")

        for target in account_targets:
            target_login = target["login"]
            account_id = target["account_id"]

            if not account_id and "resolve_account" in tool_map:
                resolved = client.call_tool("resolve_account", {"login": int(target_login) if str(target_login).isdigit() else target_login})
                account_id = deep_find_key(parse_payload_data(resolved), ["account_id", "id"])

            if not account_id:
                account_id = target_login

            print(f"  ➜ Compte : {target_login} ...", end="", flush=True)

            trades_tool_name = next((name for name in ["get_closed_trades", "get_trades", "get_trading_history"] if name in tool_map), None)

            if trades_tool_name:
                acc_trades = fetch_all_paginated_trades(client, trades_tool_name, str(account_id))
                for t in acc_trades:
                    if isinstance(t, dict):
                        t["account_login"] = str(target_login)
                        all_trades_list.append(t)
                print(f" ✅ ({len(acc_trades)} trades)")
            else:
                print(" ⚠️ [Outil non disponible]")

        if not all_trades_list:
            print("\nAucun trade n'a été trouvé.")
            return 0

        df_raw = pd.DataFrame(all_trades_list)
        open_col = next((c for c in ["open_time", "open_time_str", "opentime", "created_at"] if c in df_raw.columns), None)
        close_col = next((c for c in ["close_time", "close_time_str", "closetime", "updated_at"] if c in df_raw.columns), None)
        profit_col = next((c for c in df_raw.columns if c.lower() == "profit"), "profit")

        if open_col and close_col:
            df_raw["open_dt_dakar"] = convert_series_to_dakar_datetime(df_raw[open_col])
            df_raw["close_dt_dakar"] = convert_series_to_dakar_datetime(df_raw[close_col])
            df_raw["profit"] = pd.to_numeric(df_raw[profit_col], errors="coerce").fillna(0)
            df_raw["duration_min"] = (df_raw["close_dt_dakar"] - df_raw["open_dt_dakar"]).dt.total_seconds() / 60.0
            df_raw["open_day_name"] = df_raw["open_dt_dakar"].dt.day_name()
            df_raw["open_hour"] = df_raw["open_dt_dakar"].dt.hour

            # EXECUTION DE L'ANALYSE COMPLET
            analyser_grand_historique_cumule(df_raw, len(account_targets))

            if args.export:
                export_file = "all_trades_combined.csv"
                df_raw.to_csv(export_file, index=False)
                print(f"\n[OK] L'historique complet de {len(df_raw)} trades a été exporté sous : {export_file}")

        return 0

    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())