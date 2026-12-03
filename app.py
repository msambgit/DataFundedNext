#!/usr/bin/env python3
"""
Serveur Flask pour l'Analyse Avancée Multi-Comptes FundedNext.
Classements Généraux Intelligents & Normalisés (Paires, Heures, Killzones, Jours).
Détection Dynamique du Solde de Compte (Stellar, Free Trial, Express, etc.).
Lancement : python app.py
Accès Web  : http://127.0.0.1:5000
"""

import json
import math
import os
from typing import Any, Dict, List, Optional
from flask import Flask, render_template, request, jsonify, Response
import pandas as pd
import numpy as np
import requests

app = Flask(__name__)

DEFAULT_URL = os.environ.get("FUNDEDNEXT_MCP_URL", "https://mcp.fundednext.com")
LAST_ANALYZED_DF = None


def sanitize_for_json(o: Any) -> Any:
    """Remplace récursivement NaN et Inf par 0.0 pour respecter le standard JSON."""
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return 0.0
        return o
    elif isinstance(o, dict):
        return {k: sanitize_for_json(v) for k, v in o.items()}
    elif isinstance(o, list):
        return [sanitize_for_json(v) for v in o]
    return o


def safe_float(val: Any) -> float:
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
        for k in ["value", "amount", "val", "current", "balance", "total", "loss", "equity", "drawdown",
                  "initial_balance"]:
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


def extract_dynamic_initial_balance(account_data: Any, trades_list: List[Dict[str, Any]] = None) -> float:
    target_keys = [
        "initial_balance", "starting_balance", "starting_equity",
        "initial_equity", "balance", "starting_capital", "account_size"
    ]

    found_balance = safe_float(deep_find_key(account_data, target_keys))
    if found_balance > 0:
        return found_balance

    if trades_list and isinstance(trades_list, list) and len(trades_list) > 0:
        for trade in trades_list:
            if isinstance(trade, dict):
                profit = safe_float(trade.get("profit", trade.get("close_profit")))
                profit_pct = safe_float(trade.get("profit_pct", trade.get("profit_percentage")))

                if profit != 0 and profit_pct != 0:
                    calculated_balance = abs(profit / (profit_pct / 100.0))
                    if calculated_balance > 0:
                        return round(calculated_balance, 2)

    fallback_keys = ["current_balance", "equity", "current_equity"]
    fallback_balance = safe_float(deep_find_key(account_data, fallback_keys))
    if fallback_balance > 0:
        return fallback_balance

    return 0.0


class FundedNextMCPClient:
    def __init__(self, base_url: str, token: str, timeout: int = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self._rpc_id = 0
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "check_fundednext_web/1.3",
            }
        )

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method, "id": self._next_id()}
        if params is not None:
            payload["params"] = params

        try:
            response = self.session.post(self.base_url, json=payload, timeout=self.timeout)
        except requests.RequestException as e:
            raise Exception(f"Erreur de connexion réseau au serveur MCP: {str(e)}")

        # Interception explicite de l'erreur 401 / Token invalide
        if response.status_code == 401:
            raise Exception("Token MCP invalide, expiré ou révoqué par FundedNext. Veuillez renouveler votre token.")

        if response.status_code != 200:
            raise Exception(f"Erreur HTTP {response.status_code}: {response.text}")

        data = response.json()
        if isinstance(data, dict) and "error" in data:
            err_msg = data["error"].get("message", str(data["error"])) if isinstance(data["error"], dict) else str(
                data["error"])
            raise Exception(f"Erreur RPC ({data['error'].get('code', 'Inconnu')}): {err_msg}")

        if isinstance(data, dict) and "result" in data:
            return data["result"]
        return data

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

    def parse_single_datetime(val: Any) -> pd.Timestamp:
        if pd.isna(val) or val is None or val == "":
            return pd.NaT
        try:
            num = float(val)
            if num > 1e11:
                return pd.to_datetime(num, unit="ms")
            elif num > 1e8:
                return pd.to_datetime(num, unit="s")
        except (ValueError, TypeError):
            pass
        val_str = str(val).replace(".", "-").strip()
        try:
            return pd.to_datetime(val_str)
        except Exception:
            return pd.NaT

    parsed = series.apply(parse_single_datetime)

    def adjust_server_time_to_dakar(dt: Any) -> Any:
        if pd.isna(dt):
            return pd.NaT
        if dt.tz is None:
            dt = dt.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="shift_forward")
        return dt.tz_convert("Africa/Dakar")

    return parsed.apply(adjust_server_time_to_dakar)


def extract_trades_and_pagination(parsed_json: Any) -> tuple[List[Dict[str, Any]], int]:
    trades_list = []
    last_page = 1

    if not isinstance(parsed_json, dict):
        if isinstance(parsed_json, list):
            return parsed_json, 1
        return [], 1

    def search_trades(obj):
        nonlocal trades_list
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            if any(k in obj[0] for k in ["ticket", "symbol", "profit", "close_profit", "type", "open_price", "pnl"]):
                trades_list = obj
                return True
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if search_trades(v):
                    return True
        return False

    search_trades(parsed_json)

    def search_last_page(obj):
        nonlocal last_page
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ["last_page", "total_pages", "page_count"] and isinstance(v, (int, float, str)):
                    try:
                        last_page = int(v)
                        return True
                    except ValueError:
                        pass
                if search_last_page(v):
                    return True
        return False

    search_last_page(parsed_json)

    return trades_list, max(1, last_page)


def fetch_all_paginated_trades(client: FundedNextMCPClient, tool_name: str, account_id: Any) -> List[Dict[str, Any]]:
    all_trades: List[Dict[str, Any]] = []
    page = 1
    last_page = 1

    try:
        clean_account_id = int(account_id) if str(account_id).isdigit() else account_id
    except ValueError:
        clean_account_id = account_id

    while page <= last_page:
        payload = {
            "account_id": clean_account_id,
            "page": page,
            "per_page": 50
        }

        try:
            res = client.call_tool(tool_name, payload)
            parsed = parse_payload_data(res)
            batch, detected_last_page = extract_trades_and_pagination(parsed)
        except Exception as e:
            print(f"[ERROR MCP Tool Call] {tool_name}: {e}")
            break

        if batch:
            all_trades.extend(batch)
            last_page = max(last_page, detected_last_page)
        else:
            break

        page += 1
        if page > 50:
            break

    print(f"[DEBUG Engine] Compte {account_id} | Total trades extraits : {len(all_trades)}")
    return all_trades


def get_smc_killzone(hour: int) -> str:
    if 0 <= hour < 4:
        return "Asian Session"
    elif 7 <= hour < 10:
        return "London Open"
    elif 12 <= hour < 15:
        return "New York Open"
    elif 15 <= hour < 17:
        return "London Close"
    return "Hors Killzone"


def calculate_smc_score(pnl_pct_list: List[float], win_rate: float, profit_factor: float) -> Dict[str, Any]:
    if not pnl_pct_list or len(pnl_pct_list) == 0:
        return {"score": 0.0, "expectancy_pct": 0.0, "total_pnl_pct": 0.0}

    n_trades = len(pnl_pct_list)
    total_pnl_pct = float(np.sum(pnl_pct_list))
    expectancy_pct = total_pnl_pct / n_trades

    confidence_factor = min(1.0, n_trades / 5.0)

    score_brut = (
            (total_pnl_pct * 1.5) +
            (expectancy_pct * 2.0) +
            ((win_rate - 50.0) * 0.05)
    )

    final_score = score_brut * confidence_factor

    if total_pnl_pct < 0:
        final_score = -abs(final_score) if final_score < 0 else -final_score

    return {
        "score": round(float(final_score), 2),
        "expectancy_pct": round(float(expectancy_pct), 2),
        "total_pnl_pct": round(total_pnl_pct, 2)
    }


def calculer_ratios_financiers(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty or len(df) < 2:
        return {"sharpe": 0.0, "sortino": 0.0}

    mean_return = float(df["profit_pct"].mean())
    std_return = float(df["profit_pct"].std())

    sharpe = (mean_return / std_return) if std_return > 0 else 0.0

    downside_returns = df[df["profit_pct"] < 0]["profit_pct"]
    if len(downside_returns) > 1:
        downside_std = float(downside_returns.std())
    elif len(downside_returns) == 1:
        downside_std = abs(float(downside_returns.iloc[0]))
    else:
        downside_std = 0.0

    sortino = (mean_return / downside_std) if downside_std > 0 else (sharpe * 1.5 if sharpe > 0 else 0.0)

    return {
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2)
    }


def calculer_metrics_groupe(df_group: pd.DataFrame, nom_cle: str) -> List[Dict[str, Any]]:
    resultats = []
    for val, group in df_group:
        if group.empty:
            continue

        pnl_list = group["profit_pct"].tolist()
        n_trades = len(group)
        wins = group[group["profit_pct"] > 0]
        losses = group[group["profit_pct"] < 0]

        winrate = (len(wins) / n_trades) * 100.0 if n_trades > 0 else 0.0
        gross_profit_pct = float(wins["profit_pct"].sum())
        gross_loss_pct = abs(float(losses["profit_pct"].sum()))

        profit_factor = (gross_profit_pct / gross_loss_pct) if gross_loss_pct > 0 else (
            gross_profit_pct if gross_profit_pct > 0 else 0.0)

        group_cum = group["profit_pct"].cumsum()
        group_peak = group_cum.cummax()
        group_dd = abs(float((group_cum - group_peak).min())) if not group.empty else 0.0

        score_metrics = calculate_smc_score(pnl_list, winrate, profit_factor)

        resultats.append({
            nom_cle: str(val),
            "trades": n_trades,
            "pnl_pct": score_metrics["total_pnl_pct"],
            "winrate": round(winrate, 1),
            "profit_factor": round(profit_factor, 2),
            "expectancy_pct": score_metrics["expectancy_pct"],
            "max_dd_pct": round(group_dd, 2),
            "score": score_metrics["score"]
        })

    return resultats


def analyser_durees_et_correlations(df: pd.DataFrame) -> Dict[str, Any]:
    if "open_dt_dakar" not in df.columns or "close_dt_dakar" not in df.columns:
        return {}

    df["duration_min"] = (df["close_dt_dakar"] - df["open_dt_dakar"]).dt.total_seconds() / 60.0

    valid_df = df.dropna(subset=["duration_min", "profit_pct"])
    if len(valid_df) > 1 and valid_df["duration_min"].std() > 0:
        corr_val = float(valid_df["duration_min"].corr(valid_df["profit_pct"]))
    else:
        corr_val = 0.0

    if len(valid_df) > 2:
        lag1_val = float(valid_df["profit_pct"].autocorr(lag=1))
    else:
        lag1_val = 0.0

    bins = [0, 30, 240, 1440, 4320, np.inf]
    labels = ["Scalping (<30m)", "Intraday (30m-4h)", "Swing CT (4h-24h)", "Swing MT (1-3j)", "Swing LT (>3j)"]

    df["style_category"] = pd.cut(df["duration_min"], bins=bins, labels=labels, right=False)

    styles_summary = []
    for style_name, group in df.groupby("style_category", observed=False):
        if group.empty:
            continue
        n_trades = len(group)
        pnl_tot = float(group["profit_pct"].sum())
        wr = (len(group[group["profit_pct"] > 0]) / n_trades * 100.0) if n_trades > 0 else 0.0
        exp = pnl_tot / n_trades if n_trades > 0 else 0.0

        styles_summary.append({
            "style": str(style_name),
            "trades": n_trades,
            "pnl_pct": round(pnl_tot, 2),
            "winrate": round(wr, 1),
            "expectancy": round(exp, 2)
        })

    return {
        "duration_corr": round(corr_val, 2),
        "autocorr_lag1": round(lag1_val, 2),
        "styles": styles_summary
    }


def predire_futures_performances(df: pd.DataFrame) -> Dict[str, Any]:
    n_trades = len(df)
    if n_trades == 0:
        return {}

    wins = df[df["profit_pct"] > 0]
    losses = df[df["profit_pct"] < 0]
    win_rate = (len(wins) / n_trades) * 100.0
    pnl_tot = df["profit_pct"].sum()
    expectancy = pnl_tot / n_trades

    gross_profit = wins["profit_pct"].sum()
    gross_loss = abs(losses["profit_pct"].sum())
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 1.5

    projections = {}
    for horizons in [10, 50, 100]:
        pnl_est = expectancy * horizons
        score_est = calculate_smc_score([expectancy] * horizons, win_rate, pf)["score"]

        projections[f"trades_{horizons}"] = {
            "pnl_est_pct": round(float(pnl_est), 2),
            "score_est": round(float(score_est), 1)
        }

    return projections


def generer_classements_generaux(df: pd.DataFrame) -> Dict[str, Any]:
    classements = {}

    sym_col = next((c for c in ["symbol", "pair"] if c in df.columns), None)
    if sym_col:
        pairs_stats = calculer_metrics_groupe(df.groupby(sym_col), "paire")

        top_pairs = [p for p in pairs_stats if p["pnl_pct"] >= 0]
        top_pairs.sort(key=lambda x: x["score"], reverse=True)

        flop_pairs = [p for p in pairs_stats if p["pnl_pct"] < 0]
        flop_pairs.sort(key=lambda x: x["score"])

        classements["paires_top"] = top_pairs
        classements["paires_flop"] = flop_pairs

    df["open_hour_formatted"] = df["open_hour"].apply(lambda h: f"{int(h):02d}h00")
    hours_stats = calculer_metrics_groupe(df.groupby("open_hour_formatted"), "heure")

    top_hours = [h for h in hours_stats if h["pnl_pct"] >= 0]
    top_hours.sort(key=lambda x: x["score"], reverse=True)

    flop_hours = [h for h in hours_stats if h["pnl_pct"] < 0]
    flop_hours.sort(key=lambda x: x["score"])

    classements["heures_top"] = top_hours
    classements["heures_flop"] = flop_hours

    kz_stats = calculer_metrics_groupe(df.groupby("killzone"), "killzone")
    classements["killzones_ranking"] = sorted(kz_stats, key=lambda x: x["score"], reverse=True)

    days_stats = calculer_metrics_groupe(df.groupby("open_day_name"), "jour")
    classements["jours_ranking"] = sorted(days_stats, key=lambda x: x["score"], reverse=True)

    return classements


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    global LAST_ANALYZED_DF
    data = request.json or {}
    token = data.get("token")
    accounts_str = data.get("accounts", "")

    if not token:
        return jsonify({"error": "Token requis."}), 400

    accounts = [a.strip() for a in accounts_str.split() if a.strip()]
    client = FundedNextMCPClient(base_url=DEFAULT_URL, token=token)

    try:
        tools = client.list_tools()
        tool_map = {t.get("name"): t for t in tools if isinstance(t, dict)}

        # Détection de l'outil de récupération de l'historique des trades
        trades_tool = next(
            (n for n in ["get_trading_history", "get_closed_trades", "get_trades", "list_trades"] if n in tool_map),
            None
        )

        all_trades_list = []

        for target_login in accounts:
            target_login_str = str(target_login)
            internal_id = None

            # Résolution de l'ID interne via l'outil MCP canonique resolve_account
            if "resolve_account" in tool_map and target_login_str.isdigit():
                try:
                    res_resolve = client.call_tool("resolve_account", {"login": int(target_login_str)})
                    parsed_res = parse_payload_data(res_resolve)
                    if isinstance(parsed_res, dict):
                        internal_id = parsed_res.get("account_id") or parsed_res.get("id")
                    elif isinstance(parsed_res, (int, str)):
                        internal_id = str(parsed_res)
                except Exception as e:
                    print(f"[DEBUG Resolve Account] Exception pour {target_login_str}: {e}")

            # Fallback sur le login direct si resolution non trouvée
            if not internal_id:
                internal_id = target_login_str

            acc_trades = []
            if trades_tool:
                acc_trades = fetch_all_paginated_trades(client, trades_tool, internal_id)

            if not acc_trades:
                print(f"[INFO] Compte {target_login} ignoré (0 trade extrait ou identifiant inaccessible).")
                continue

            # Extraction du solde initial
            initial_balance = 0.0
            parsed_overview = None

            if "get_account_overview" in tool_map:
                try:
                    overview = client.call_tool("get_account_overview", {"account_id": internal_id})
                    parsed_overview = parse_payload_data(overview)
                    initial_balance = extract_dynamic_initial_balance(parsed_overview, acc_trades)
                except Exception as e:
                    print(f"[DEBUG Overview] Erreur pour {internal_id}: {e}")

            if initial_balance == 0.0:
                initial_balance = extract_dynamic_initial_balance(parsed_overview or {}, acc_trades)

            print(f"[DEBUG Dynamic] Compte Login: {target_login} | ID Interne: {internal_id} | Solde Initial: {initial_balance} $")

            for t in acc_trades:
                if isinstance(t, dict):
                    profit_usd = safe_float(t.get("profit", t.get("close_profit", t.get("pnl", 0.0))))
                    commission = safe_float(t.get("commission", 0.0))
                    swap = safe_float(t.get("swap", 0.0))
                    net_profit_usd = profit_usd + commission + swap
                    profit_pct = (net_profit_usd / initial_balance * 100.0) if initial_balance > 0 else 0.0

                    t["account_login"] = target_login_str
                    t["initial_account_balance"] = initial_balance
                    t["net_profit_usd"] = round(net_profit_usd, 2)
                    t["profit_pct"] = round(profit_pct, 4)

                    all_trades_list.append(t)

        if not all_trades_list:
            return jsonify({"error": "Aucun trade trouvé pour les comptes spécifiés."}), 404

        df = pd.DataFrame(all_trades_list)

        open_col = next((c for c in ["open_time", "open_time_str", "opentime", "created_at"] if c in df.columns), None)
        close_col = next((c for c in ["close_time", "close_time_str", "closetime", "updated_at"] if c in df.columns), None)

        if close_col:
            df["close_dt_dakar"] = convert_series_to_dakar_datetime(df[close_col])
            df = df.sort_values(by="close_dt_dakar").reset_index(drop=True)
        else:
            df["close_dt_dakar"] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq="h")

        if open_col:
            df["open_dt_dakar"] = convert_series_to_dakar_datetime(df[open_col])
        else:
            df["open_dt_dakar"] = df["close_dt_dakar"]

        df["open_day_name"] = df["open_dt_dakar"].dt.day_name()
        df["open_hour"] = df["open_dt_dakar"].dt.hour
        df["killzone"] = df["open_hour"].apply(get_smc_killzone)

        LAST_ANALYZED_DF = df.copy()

        n_trades = len(df)
        wins = df[df["profit_pct"] > 0]
        losses = df[df["profit_pct"] < 0]

        win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0
        gross_profit = wins["profit_pct"].sum()
        gross_loss = abs(losses["profit_pct"].sum())
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else gross_profit

        pnl_pct_total = df["profit_pct"].sum()
        avg_win = wins["profit_pct"].mean() if not wins.empty else 0.0
        avg_loss = abs(losses["profit_pct"].mean()) if not losses.empty else 0.0
        expectancy_pct = ((win_rate / 100.0) * avg_win) - ((1.0 - (win_rate / 100.0)) * avg_loss)

        ratios = calculer_ratios_financiers(df)

        df["cum_pnl_pct"] = df["profit_pct"].cumsum()
        chart_labels = df["close_dt_dakar"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        chart_data = df["cum_pnl_pct"].round(2).tolist()

        peak = df["cum_pnl_pct"].cummax()
        max_dd = abs((df["cum_pnl_pct"] - peak).min()) if not df.empty else 0.0

        durees_corr_data = analyser_durees_et_correlations(df)
        predictions_data = predire_futures_performances(df)
        classements = generer_classements_generaux(df)

        payload = {
            "total_trades": n_trades,
            "pnl_pct_total": round(float(pnl_pct_total), 2),
            "win_rate": round(float(win_rate), 1),
            "profit_factor": round(float(profit_factor), 2),
            "expectancy_pct": round(float(expectancy_pct), 2),
            "max_drawdown_pct": round(float(max_dd), 2),
            "sharpe_ratio": ratios["sharpe"],
            "sortino_ratio": ratios["sortino"],
            "chart_labels": chart_labels,
            "chart_data": chart_data,
            "classements": classements,
            "correlations": {
                "duration_vs_profit_corr": durees_corr_data.get("duration_corr", 0.0),
                "serial_autocorrelation_lag1": durees_corr_data.get("autocorr_lag1", 0.0)
            },
            "styles_duree": durees_corr_data.get("styles", []),
            "predictions": predictions_data
        }

        return jsonify(sanitize_for_json(payload))

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/csv", methods=["GET"])
def export_csv():
    global LAST_ANALYZED_DF
    if LAST_ANALYZED_DF is None or LAST_ANALYZED_DF.empty:
        return jsonify({"error": "Aucune donnée analysée à exporter. Lancez d'abord une analyse."}), 400

    cols_to_export = [c for c in [
        "account_login", "symbol", "type", "volume", "open_dt_dakar", "close_dt_dakar",
        "open_price", "close_price", "initial_account_balance", "profit", "commission",
        "swap", "net_profit_usd", "profit_pct", "killzone"
    ] if c in LAST_ANALYZED_DF.columns]

    df_export = LAST_ANALYZED_DF[cols_to_export] if cols_to_export else LAST_ANALYZED_DF

    csv_data = df_export.to_csv(index=False, encoding="utf-8-sig")
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=historique_comptes_fundednext.csv"}
    )


@app.route("/api/analytics/<tool_name>", methods=["GET"])
def api_analytics_tool(tool_name):
    global LAST_ANALYZED_DF
    if LAST_ANALYZED_DF is None or LAST_ANALYZED_DF.empty:
        return jsonify(
            {"error": "Veuillez d'abord exécuter une analyse de vos comptes dans le menu 'Vue Globale'."}), 400

    df = LAST_ANALYZED_DF.copy()

    if tool_name == "series":
        losses_before_win = []
        wins_before_loss = []
        current_loss_streak = 0
        current_win_streak = 0
        all_loss_streaks = []
        all_win_streaks = []

        for profit in df["profit_pct"]:
            if profit > 0:
                if current_loss_streak > 0:
                    losses_before_win.append(current_loss_streak)
                    all_loss_streaks.append(current_loss_streak)
                    current_loss_streak = 0
                current_win_streak += 1
            elif profit < 0:
                if current_win_streak > 0:
                    wins_before_loss.append(current_win_streak)
                    all_win_streaks.append(current_win_streak)
                    current_win_streak = 0
                current_loss_streak += 1

        if current_loss_streak > 0:
            all_loss_streaks.append(current_loss_streak)
        if current_win_streak > 0:
            all_win_streaks.append(current_win_streak)

        return jsonify(sanitize_for_json({
            "avg_losses_before_win": round(float(np.mean(losses_before_win)), 2) if losses_before_win else 0.0,
            "max_loss_streak": int(max(all_loss_streaks)) if all_loss_streaks else 0,
            "avg_wins_before_loss": round(float(np.mean(wins_before_loss)), 2) if wins_before_loss else 0.0,
            "max_win_streak": int(max(all_win_streaks)) if all_win_streaks else 0,
        }))

    elif tool_name == "montecarlo":
        returns = df["profit_pct"].values
        if len(returns) < 5:
            return jsonify({"error": "Historique insuffisant pour exécuter Monte-Carlo."}), 400

        simulations = 1000
        horizon = min(50, len(returns))
        max_drawdowns = []

        for _ in range(simulations):
            sim_returns = np.random.choice(returns, size=horizon, replace=True)
            cum_returns = np.cumsum(sim_returns)
            peak = np.maximum.accumulate(cum_returns)
            dd = np.max(peak - cum_returns)
            max_drawdowns.append(dd)

        return jsonify(sanitize_for_json({
            "risk_dd_gt_5pct": round(float(np.mean(np.array(max_drawdowns) > 5.0) * 100), 1),
            "expected_max_dd": round(float(np.mean(max_drawdowns)), 2),
            "worst_case_dd": round(float(np.max(max_drawdowns)), 2)
        }))

    elif tool_name == "risksizing":
        r_multiples = df["profit_pct"].values
        pnl_05 = sum(r * 0.5 for r in r_multiples)
        pnl_10 = sum(r * 1.0 for r in r_multiples)
        pnl_20 = sum(r * 2.0 for r in r_multiples)

        return jsonify(sanitize_for_json({
            "pnl_at_05_pct": round(float(pnl_05), 2),
            "pnl_at_10_pct": round(float(pnl_10), 2),
            "pnl_at_20_pct": round(float(pnl_20), 2)
        }))

    elif tool_name == "overtrading":
        df = df.sort_values("open_dt_dakar").copy()
        df["time_diff_min"] = df["open_dt_dakar"].diff().dt.total_seconds() / 60.0

        rapid_trades = df[df["time_diff_min"] < 15]
        df["prev_profit"] = df["profit_pct"].shift(1)
        revenge_trades = df[(df["time_diff_min"] < 15) & (df["prev_profit"] < 0)]

        revenge_pnl = revenge_trades["profit_pct"].sum() if not revenge_trades.empty else 0.0

        return jsonify(sanitize_for_json({
            "total_rapid_trades": int(len(rapid_trades)),
            "revenge_trades_count": int(len(revenge_trades)),
            "revenge_trades_pnl": round(float(revenge_pnl), 2)
        }))

    elif tool_name == "timing":
        sym_col = next((c for c in ["symbol", "pair"] if c in df.columns), None)

        if not sym_col:
            return jsonify({"error": "Colonne de symbole/paire non disponible."}), 400

        df["duration_min"] = (df["close_dt_dakar"] - df["open_dt_dakar"]).dt.total_seconds() / 60.0

        results_by_pair = {}

        for pair, pair_df in df.groupby(sym_col):
            if pair_df.empty:
                continue

            winning_trades = pair_df[pair_df["profit_pct"] > 0]
            hourly_pnl = pair_df.groupby("open_hour")["profit_pct"].sum()

            best_hours = hourly_pnl[hourly_pnl > 0].sort_values(ascending=False).index.tolist()
            worst_hours = hourly_pnl[hourly_pnl < 0].sort_values().index.tolist()

            kz_pnl = pair_df.groupby("killzone")["profit_pct"].sum()
            best_killzone = kz_pnl.idxmax() if not kz_pnl.empty else "N/A"

            avg_win_duration_min = float(winning_trades["duration_min"].mean()) if not winning_trades.empty else 0.0

            if not winning_trades.empty:
                top_wins = winning_trades.sort_values(by="profit_pct", ascending=False).head(
                    max(1, len(winning_trades) // 4))
                optimal_median = float(top_wins["duration_min"].median())
                opt_min = optimal_median * 0.8
                opt_max = optimal_median * 1.2
                optimal_range_str = format_duration_range(opt_min, opt_max)
            else:
                optimal_range_str = "N/A"

            results_by_pair[str(pair)] = {
                "total_trades": int(len(pair_df)),
                "best_killzone": str(best_killzone),
                "best_hours": [int(h) for h in best_hours[:3]],
                "worst_hours": [int(h) for h in worst_hours[:3]],
                "avg_duration_winning": format_duration(avg_win_duration_min),
                "optimal_duration_range": optimal_range_str
            }

        return jsonify(sanitize_for_json(results_by_pair))

    return jsonify({"error": f"Outil '{tool_name}' non reconnu."}), 400


def format_duration(total_minutes):
    if total_minutes is None or pd.isna(total_minutes) or total_minutes <= 0:
        return '0 min'

    try:
        total_minutes = int(round(float(total_minutes)))
    except (ValueError, TypeError, OverflowError):
        return '0 min'

    if total_minutes < 60:
        return f'{total_minutes} min'

    days = total_minutes // (24 * 60)
    remaining_minutes = total_minutes % (24 * 60)
    hours = remaining_minutes // 60
    mins = remaining_minutes % 60

    parts = []
    if days > 0:
        parts.append(f'{days}j')
    if hours > 0:
        parts.append(f'{hours}h')
    if mins > 0 or (days == 0 and hours == 0):
        parts.append(f'{mins}min')

    return ' '.join(parts)


def format_duration_range(min_minutes, max_minutes):
    if pd.isna(min_minutes) or pd.isna(max_minutes):
        return "N/A"
    return f'{format_duration(min_minutes)} - {format_duration(max_minutes)}'



def get_fundednext_tolerance(symbol: str, open_price: float) -> float:
    """
    Retourne la tolérance dynamique sur le prix ajustée aux symboles FundedNext.
    """
    sym = str(symbol).upper().strip()

    # 1. OR (XAUUSD)
    if "XAU" in sym or "GOLD" in sym:
        return 0.50  # $0.50 sur l'or

    # 2. ARGENT (XAGUSD)
    elif "XAG" in sym or "SILVER" in sym:
        return 0.05  # $0.05 sur l'argent

    # 3. INDICE NASDAQ 100 (NAS100 / US100 / NDX)
    elif any(idx in sym for idx in ["NAS", "US100", "NDX", "USTECH"]):
        return 4.0  # 4 points d'indice

    # 4. PÉTROLE WTI (USOIL / WTI / CRUDE)
    elif any(oil in sym for oil in ["USOIL", "WTI", "CRUDE", "OIL"]):
        return 0.08  # $0.08 sur le baril

    # 5. FOREX JPY (ex: USDJPY, EURJPY)
    elif "JPY" in sym:
        return 0.03  # 3 pips JPY

    # 6. FOREX STANDARD (ex: EURUSD, GBPUSD)
    else:
        return 0.0002  # 2 pips Forex


def analyze_be_positions_dynamic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Détecte l'état du Break-Even avec une tolérance dynamique par actif.
    """
    if df is None or df.empty:
        return df

    df = df.copy()

    # Nettoyage préalable du symbole à l'échelle globale du DataFrame (1 seule fois)
    df['clean_symbol'] = (
        df['symbol']
        .astype(str)
        .str.upper()
        .str.extract(r'([A-Z0-9]+)')[0]
        .fillna(df['symbol'])
    )

    def apply_be_logic(row):
        clean_sym = row.get("clean_symbol", "EURUSD")
        open_price = safe_float(row.get("open_price", row.get("open_p", row.get("price", 0))))
        close_price = safe_float(row.get("close_price", row.get("close_p", 0)))
        sl = safe_float(row.get("sl", row.get("stop_loss", row.get("stoploss", 0))))
        trade_type = str(row.get("type", "")).upper()
        profit = safe_float(row.get("profit", 0.0))

        if open_price == 0:
            return "NON_BE"

        # Calcul de la tolérance dynamique basée sur le symbole nettoyé
        tolerance = get_fundednext_tolerance(clean_sym, open_price)

        # 1. Vérification si la sortie s'est faite au niveau de l'Open Price (+/- tolérance)
        is_exit_at_be = abs(close_price - open_price) <= tolerance

        # 2. Vérification si le SL était positionné à BE ou mieux (Sécurisé)
        if "BUY" in trade_type:
            sl_is_secured = (sl >= (open_price - tolerance)) if sl > 0 else False
        elif "SELL" in trade_type:
            sl_is_secured = (sl <= (open_price + tolerance)) if sl > 0 else False
        else:
            sl_is_secured = False

        # 3. Catégorisation
        if is_exit_at_be:
            return "EXIT_AT_BE"
        elif profit > 0 and sl_is_secured:
            return "WIN_WITH_BE_SET"
        elif profit > 0 and not sl_is_secured:
            return "WIN_WITHOUT_BE"
        else:
            return "LOSS"

    df["be_status"] = df.apply(apply_be_logic, axis=1)
    return df

@app.route("/api/analytics/break_even_stats", methods=["GET"])
def get_be_stats():
    global LAST_ANALYZED_DF
    if LAST_ANALYZED_DF is None or LAST_ANALYZED_DF.empty:
        return jsonify({"error": "Aucune donnée disponible."}), 400

    # Application du script de tolérance dynamique
    df_analyzed = analyze_be_positions_dynamic(LAST_ANALYZED_DF)

    # Compte par catégorie
    counts = df_analyzed["be_status"].value_counts().to_dict()

    # Calcul des sous-statistiques
    total_trades = len(df_analyzed)
    exit_at_be = counts.get("EXIT_AT_BE", 0)
    win_with_be = counts.get("WIN_WITH_BE_SET", 0)
    win_without_be = counts.get("WIN_WITHOUT_BE", 0)
    losses = counts.get("LOSS", 0)

    # Winrate effectif (trades clôturés en gain)
    total_wins = win_with_be + win_without_be
    winrate_secured = round((win_with_be / total_wins * 100), 1) if total_wins > 0 else 0

    return jsonify({
        "total_trades": total_trades,
        "metrics": {
            "exit_at_be": exit_at_be,
            "win_with_be": win_with_be,
            "win_without_be": win_without_be,
            "losses": losses,
            "winrate_secured_pct": winrate_secured
        }
    })

if __name__ == "__main__":
    print("🚀 Serveur Flask démarré sur http://127.0.0.1:5000")
    app.run(debug=True, port=5000, use_reloader=False)