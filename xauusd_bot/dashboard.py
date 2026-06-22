from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from xauusd_bot.config import load_config
from xauusd_bot.notifier import telegram_status


WARNING_RE = re.compile(r"decision_support_warning=([0-9.]+)")
SUPPORT_RE = re.compile(r"decision_support_supportive=([0-9.]+)")
MIN_CONF_RE = re.compile(r"min_conf=([0-9.]+)")
MIN_EXP_R_RE = re.compile(r"min_expected_r=([0-9.]+)")


STATUS_STYLE = {
    "ok": {"label": "Ready", "color": "#16824a", "bg": "#e9f8ef", "border": "#8fd3aa"},
    "warning": {"label": "Waiting", "color": "#9a5b00", "bg": "#fff5dd", "border": "#f0c36d"},
    "error": {"label": "Needs Attention", "color": "#b42318", "bg": "#fff0ed", "border": "#f3a79d"},
    "neutral": {"label": "No Data", "color": "#475467", "bg": "#f4f6f8", "border": "#d0d5dd"},
}


def read_table(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM {table}", conn)


def extract_metric(text: str, pattern: re.Pattern[str]) -> float | None:
    match = pattern.search(str(text))
    return float(match.group(1)) if match else None


def runtime_state_map(runtime_state: pd.DataFrame) -> dict[str, str]:
    if runtime_state.empty:
        return {}
    return {
        str(row["key"]): str(row["value"])
        for _, row in runtime_state.iterrows()
    }


def runtime_health_summary(runtime_map: dict[str, str], daemon_events: pd.DataFrame) -> dict[str, str | int]:
    ipc_timeout_count = 0
    if not daemon_events.empty:
        ipc_timeout_count = int(
            daemon_events["message"].astype(str).str.lower().str.contains("ipc timeout").sum()
        )
    last_processed = runtime_map.get("last_processed_timestamp", "")
    freshness = "unknown"
    if last_processed:
        try:
            last_dt = pd.to_datetime(last_processed)
            age_minutes = (pd.Timestamp.utcnow().tz_localize(None) - last_dt).total_seconds() / 60.0
            if age_minutes <= 15:
                freshness = f"fresh ({age_minutes:.1f}m)"
            elif age_minutes <= 720:
                freshness = f"stale ({age_minutes:.1f}m)"
            else:
                freshness = f"very stale ({age_minutes / 60.0:.1f}h)"
        except Exception:
            freshness = "invalid timestamp"
    return {
        "mt5_status": runtime_map.get("mt5_connect_status", "unknown"),
        "prelive_ready": runtime_map.get("prelive_ready", "0"),
        "go_live_ready": runtime_map.get("go_live_ready", "0"),
        "ipc_timeout_count": ipc_timeout_count,
        "runtime_freshness": freshness,
        "dashboard_url": "http://localhost:8504",
        "log_dir": str(Path.cwd() / "storage" / "logs"),
    }


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        .main .block-container { padding-top: 1.3rem; }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
        }
        .status-card {
            border-radius: 8px;
            padding: 0.9rem 1rem;
            border: 1px solid;
            min-height: 108px;
            margin-bottom: 0.65rem;
        }
        .status-kicker {
            font-size: 0.78rem;
            color: #667085;
            margin-bottom: 0.25rem;
            font-weight: 600;
        }
        .status-title {
            font-size: 1.02rem;
            line-height: 1.25;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .status-detail {
            font-size: 0.86rem;
            line-height: 1.35;
            color: #344054;
        }
        .soft-panel {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        .next-action {
            background: #eef4ff;
            border: 1px solid #b2ccff;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            color: #1849a9;
            font-weight: 650;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def classify_status(value: str | bool | None, *, stale_is_warning: bool = True) -> str:
    if isinstance(value, bool):
        return "ok" if value else "error"
    text = str(value or "").lower()
    if text in {"", "unknown", "none"}:
        return "neutral"
    if any(token in text for token in ["connected", "ready=true", "fresh", "ok", "true"]):
        return "ok"
    if any(token in text for token in ["stale", "waiting", "warning", "market closed"]):
        return "warning" if stale_is_warning else "error"
    if any(token in text for token in ["failed", "error", "timeout", "false", "down"]):
        return "error"
    return "neutral"


def render_status_card(title: str, value: str, detail: str, status: str) -> None:
    style = STATUS_STYLE.get(status, STATUS_STYLE["neutral"])
    st.markdown(
        f"""
        <div class="status-card" style="background:{style['bg']}; border-color:{style['border']};">
            <div class="status-kicker">{title}</div>
            <div class="status-title" style="color:{style['color']};">{value}</div>
            <div class="status-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def summarize_next_action(runtime_map: dict[str, str], service_health: dict[str, str | int], open_trades: int) -> str:
    mt5_status = str(service_health.get("mt5_status", "unknown")).lower()
    freshness = str(service_health.get("runtime_freshness", "unknown")).lower()
    if "failed" in mt5_status or "timeout" in mt5_status:
        return "MT5 needs attention. Run Recover System, then rerun Prelive Check."
    if runtime_map.get("prelive_ready") != "1" or runtime_map.get("go_live_ready") != "1":
        return "Run Prelive Check before trusting the demo session."
    if "stale" in freshness or "unknown" in freshness:
        return "System is ready but waiting for a new market candle. This is normal while the market is closed."
    if open_trades:
        return f"System is running with {open_trades} open paper trade(s). Monitor TP/SL and risk state."
    return "System looks ready. Keep MT5 open and monitor the next closed candle."


def run_ops_command(command: list[str], timeout: int) -> dict[str, str | int]:
    try:
        completed = subprocess.run(
            command,
            cwd=Path.cwd(),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        output = "\n".join(part for part in [completed.stdout.strip(), completed.stderr.strip()] if part).strip()
        return {
            "returncode": completed.returncode,
            "output": output[-4000:] if output else "(no output)",
            "command": " ".join(command),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": -1,
            "output": f"Command timed out after {timeout}s. {exc}",
            "command": " ".join(command),
        }
    except Exception as exc:
        return {
            "returncode": -1,
            "output": str(exc),
            "command": " ".join(command),
        }


def render_command_result() -> None:
    result = st.session_state.get("last_command_result")
    if not result:
        return
    ok = int(result.get("returncode", -1)) == 0
    if ok:
        st.success("Command finished successfully.")
    else:
        st.error("Command finished with an error.")
    with st.expander("Command output", expanded=not ok):
        st.code(str(result.get("command", "")), language="powershell")
        st.text(str(result.get("output", "")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args, _ = parser.parse_known_args()
    config = load_config(args.config)

    st.set_page_config(page_title="XAUUSD Strategy Agent", layout="wide")
    inject_theme()
    st.title("XAUUSD Trading Cockpit")
    st.caption(f"Demo control center for {config.paper.get('symbol', config.symbol)}")

    if not config.storage.sqlite_path.exists():
        st.warning("No SQLite database found. Run: python -m xauusd_bot backtest --config config.yaml")
        return

    conn = sqlite3.connect(config.storage.sqlite_path)
    trades = read_table(conn, "trades")
    scores = read_table(conn, "strategy_scores")
    equity = read_table(conn, "equity_curve")
    decisions = read_table(conn, "agent_decisions")
    signals = read_table(conn, "strategy_signals")
    runtime_state = read_table(conn, "runtime_state") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='runtime_state'").fetchone() else pd.DataFrame()
    daemon_events = read_table(conn, "daemon_events") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='daemon_events'").fetchone() else pd.DataFrame()
    journal = read_table(conn, "trade_journal") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='trade_journal'").fetchone() else pd.DataFrame()
    wiki_notes = read_table(conn, "wiki_notes") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='wiki_notes'").fetchone() else pd.DataFrame()
    ab_runs = read_table(conn, "ab_compare_runs") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ab_compare_runs'").fetchone() else pd.DataFrame()
    ab_metrics = read_table(conn, "ab_compare_metrics") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ab_compare_metrics'").fetchone() else pd.DataFrame()
    blocked_audit_runs = read_table(conn, "blocked_decision_audit_runs") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='blocked_decision_audit_runs'").fetchone() else pd.DataFrame()
    blocked_audit_details = read_table(conn, "blocked_decision_audit_details") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='blocked_decision_audit_details'").fetchone() else pd.DataFrame()
    sweep_runs = read_table(conn, "policy_sweep_runs") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='policy_sweep_runs'").fetchone() else pd.DataFrame()
    sweep_results = read_table(conn, "policy_sweep_results") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='policy_sweep_results'").fetchone() else pd.DataFrame()
    scenario_runs = read_table(conn, "scenario_runs") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='scenario_runs'").fetchone() else pd.DataFrame()
    scenario_metrics = read_table(conn, "scenario_metrics") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='scenario_metrics'").fetchone() else pd.DataFrame()
    training_provenance = read_table(conn, "training_provenance_runs") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='training_provenance_runs'").fetchone() else pd.DataFrame()
    forward_gate_runs = read_table(conn, "forward_gate_audit_runs") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='forward_gate_audit_runs'").fetchone() else pd.DataFrame()
    forward_gate_details = read_table(conn, "forward_gate_audit_details") if conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='forward_gate_audit_details'").fetchone() else pd.DataFrame()
    runtime_map = runtime_state_map(runtime_state)

    closed = trades[trades["outcome"].isin(["tp", "sl", "open_end"])] if not trades.empty else trades
    open_trades_df = trades[trades["outcome"].isna()] if not trades.empty else trades
    total_pnl = float(closed["pnl"].sum()) if not closed.empty else 0.0
    win_rate = float((closed["outcome"] == "tp").mean() * 100) if not closed.empty else 0.0

    tab_overview, tab_trades, tab_reasoning, tab_scores, tab_research, tab_ops, tab_advanced = st.tabs(
        ["Cockpit", "Trades", "Decisions", "Strategy Scores", "Research", "Ops Logs", "Advanced"]
    )
    with tab_overview:
        service_health = runtime_health_summary(runtime_map, daemon_events)
        next_action = summarize_next_action(runtime_map, service_health, len(open_trades_df))
        st.markdown(f'<div class="next-action">Next action: {next_action}</div>', unsafe_allow_html=True)

        status_cols = st.columns(4)
        with status_cols[0]:
            render_status_card(
                "MT5",
                str(service_health["mt5_status"]).replace("_", " ").title(),
                runtime_map.get("mt5_last_connect_message", "No recent MT5 message."),
                classify_status(str(service_health["mt5_status"])),
            )
        with status_cols[1]:
            ready = runtime_map.get("prelive_ready") == "1" and runtime_map.get("go_live_ready") == "1"
            render_status_card(
                "Readiness",
                "Ready" if ready else "Check Needed",
                runtime_map.get("prelive_summary", "Run prelive check to refresh readiness."),
                "ok" if ready else "warning",
            )
        with status_cols[2]:
            freshness = str(service_health["runtime_freshness"])
            render_status_card(
                "Runtime",
                "Waiting For Candle" if "stale" in freshness or "unknown" in freshness else "Fresh",
                f"Last candle: {runtime_map.get('last_processed_timestamp', 'none')}",
                classify_status(freshness),
            )
        with status_cols[3]:
            ipc_count = int(service_health["ipc_timeout_count"])
            render_status_card(
                "Connection Noise",
                f"{ipc_count} IPC timeout events",
                "Recover if this number grows while MT5 is open.",
                "warning" if ipc_count else "ok",
            )

        telegram = telegram_status(config)
        telegram_card_status = "ok" if telegram.status == "ready" else ("neutral" if telegram.status == "disabled" else "warning")
        render_status_card(
            "Telegram Alerts",
            telegram.status.replace("_", " ").title(),
            f"Last sent: {runtime_map.get('telegram_last_sent_at', 'none')} | Last status: {runtime_map.get('telegram_last_status', 'none')}",
            telegram_card_status,
        )

        st.subheader("Account Snapshot")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Open Trades", len(open_trades_df))
        c2.metric("Closed Trades", len(closed))
        c3.metric("Total PnL", f"{total_pnl:,.2f}")
        c4.metric("TP Rate", f"{win_rate:.1f}%")

        st.subheader("Safe Controls")
        ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1, 1, 1, 1, 1])
        with ctrl1:
            if st.button("Refresh Dashboard", use_container_width=True):
                st.rerun()
        with ctrl2:
            if st.button("Run Prelive Check", use_container_width=True):
                st.session_state["last_command_result"] = run_ops_command(
                    [sys.executable, "-m", "xauusd_bot", "prelive-check", "--config", args.config],
                    timeout=180,
                )
        with ctrl3:
            if st.button("Start Stack", use_container_width=True):
                st.session_state["last_command_result"] = run_ops_command(
                    ["powershell.exe", "-ExecutionPolicy", "Bypass", "-File", str(Path.cwd() / "ops" / "start-autostart-stack.ps1")],
                    timeout=120,
                )
        with ctrl4:
            if st.button("Recover System", use_container_width=True):
                st.session_state["last_command_result"] = run_ops_command(
                    ["powershell.exe", "-ExecutionPolicy", "Bypass", "-File", str(Path.cwd() / "ops" / "recover-services.ps1")],
                    timeout=120,
                )
        with ctrl5:
            confirm_stop = st.checkbox("Confirm stop")
            if st.button("Stop Stack", disabled=not confirm_stop, use_container_width=True):
                st.session_state["last_command_result"] = run_ops_command(
                    ["powershell.exe", "-ExecutionPolicy", "Bypass", "-File", str(Path.cwd() / "ops" / "stop-autostart-stack.ps1")],
                    timeout=120,
                )
        alert_cols = st.columns([1, 4])
        with alert_cols[0]:
            if st.button("Send Test Alert", use_container_width=True):
                st.session_state["last_command_result"] = run_ops_command(
                    [sys.executable, "-m", "xauusd_bot", "test-telegram", "--config", args.config],
                    timeout=60,
                )
        render_command_result()

        if not equity.empty:
            equity["timestamp"] = pd.to_datetime(equity["timestamp"])
            st.subheader("Equity Curve")
            st.line_chart(equity.set_index("timestamp")["equity"])
        with st.expander("Advanced health details"):
            st.dataframe(pd.DataFrame([service_health]), use_container_width=True)

    with tab_scores:
        st.subheader("Strategy Scoreboard")
        if scores.empty:
            st.info("No scored trades yet.")
        else:
            scores["trades"] = scores["tp_count"] + scores["sl_count"]
            scores["win_rate"] = scores.apply(lambda r: r["tp_count"] / r["trades"] if r["trades"] else 0, axis=1)
            st.dataframe(scores.sort_values("score", ascending=False), use_container_width=True)

    with tab_trades:
        st.subheader("Trade History")
        if not trades.empty:
            show = trades.copy()
            show["strategy_ids"] = show["strategy_ids_json"].apply(lambda x: ", ".join(json.loads(x)))
            show["decision_support_warning"] = show["reason"].apply(lambda text: extract_metric(text, WARNING_RE))
            show["decision_support_supportive"] = show["reason"].apply(lambda text: extract_metric(text, SUPPORT_RE))
            st.dataframe(show.drop(columns=["strategy_ids_json"]), use_container_width=True)
        else:
            st.info("No trades found.")

    with tab_reasoning:
        st.subheader("Strategy Signals")
        if not signals.empty:
            st.dataframe(signals.tail(500), use_container_width=True)
        st.subheader("Blocked Decisions")
        if not decisions.empty:
            blocked = decisions[decisions["blocked_by_json"] != "[]"]
            st.dataframe(blocked.tail(200), use_container_width=True)
            enriched = decisions.copy()
            enriched["decision_support_warning"] = enriched["reason"].apply(lambda text: extract_metric(text, WARNING_RE))
            enriched["decision_support_supportive"] = enriched["reason"].apply(lambda text: extract_metric(text, SUPPORT_RE))
            enriched["adaptive_min_conf"] = enriched["reason"].apply(lambda text: extract_metric(text, MIN_CONF_RE))
            enriched["adaptive_min_expected_r"] = enriched["reason"].apply(lambda text: extract_metric(text, MIN_EXP_R_RE))
            support_cols = ["timestamp", "symbol", "side", "confidence", "decision_support_warning", "decision_support_supportive", "adaptive_min_conf", "adaptive_min_expected_r", "reason"]
            st.subheader("Decision Support Metrics")
            st.dataframe(enriched[support_cols].tail(200), use_container_width=True)

    with tab_ops:
        st.subheader("Runtime And Logs")
        if runtime_map:
            summary = pd.DataFrame(
                [
                    {
                        "paper_symbol": runtime_map.get("paper_symbol", config.paper.get("symbol", config.symbol)),
                        "mt5_status": runtime_map.get("mt5_connect_status", "unknown"),
                        "last_processed_timestamp": runtime_map.get("last_processed_timestamp", ""),
                        "prelive_summary": runtime_map.get("prelive_summary", ""),
                        "log_dir": str(Path.cwd() / "storage" / "logs"),
                    }
                ]
            )
            st.dataframe(summary, use_container_width=True)
        if not daemon_events.empty:
            st.subheader("Recent Events")
            st.dataframe(daemon_events.sort_values("created_at", ascending=False).head(100), use_container_width=True)
        else:
            st.info("No daemon events found yet.")
        with st.expander("Raw runtime state"):
            if runtime_state.empty:
                st.info("No runtime state found.")
            else:
                st.dataframe(runtime_state, use_container_width=True)

    with tab_research:
        st.subheader("Walk-Forward Report")
        configured_report = config.ml.get("walk_forward_report_path") if hasattr(config, "ml") else None
        report_path = config.storage.sqlite_path.parent / "walk_forward_report.csv"
        if configured_report:
            report_path = Path(configured_report)
            if not report_path.is_absolute():
                report_path = Path.cwd() / report_path
        dataset_path = config.storage.sqlite_path.parent / "ml_dataset.csv"
        model_path = config.storage.sqlite_path.parent / "meta_agent.joblib"
        configured_dataset = config.ml.get("dataset_path") if hasattr(config, "ml") else None
        configured_model = config.ml.get("model_path") if hasattr(config, "ml") else None
        if configured_dataset:
            dataset_path = Path(configured_dataset)
            if not dataset_path.is_absolute():
                dataset_path = Path.cwd() / dataset_path
        if configured_model:
            model_path = Path(configured_model)
            if not model_path.is_absolute():
                model_path = Path.cwd() / model_path
        if report_path.exists():
            report = pd.read_csv(report_path)
            st.dataframe(report, use_container_width=True)
            if not report.empty:
                if "threshold" in report.columns:
                    agg_spec = {
                        "folds": ("fold", "count"),
                        "positive_folds": ("total_r", lambda s: int((s > 0).sum())),
                        "total_r": ("total_r", "sum"),
                        "avg_win_rate": ("win_rate", "mean"),
                        "avg_expectancy_r": ("expectancy_r", "mean"),
                        "avg_profit_factor_r": ("profit_factor_r", "mean"),
                    }
                    if "baseline_total_r" in report.columns:
                        agg_spec["baseline_total_r"] = ("baseline_total_r", "sum")
                    if "beats_baseline_total_r" in report.columns:
                        agg_spec["beats_baseline_folds"] = ("beats_baseline_total_r", "sum")
                    summary = report.groupby("threshold").agg(**agg_spec).reset_index()
                    st.subheader("Threshold Summary")
                    st.dataframe(summary, use_container_width=True)
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", len(report))
                c2.metric("Total R", f"{report['total_r'].sum():.2f}")
                c3.metric("Avg Win Rate", f"{report['win_rate'].mean() * 100:.1f}%")
        else:
            st.info("No walk-forward report found. Run: python -m xauusd_bot walk-forward --config config.ml.yaml")
        st.caption(f"Dataset: {dataset_path if dataset_path.exists() else 'not found'}")
        st.caption(f"Model: {model_path if model_path.exists() else 'not found'}")

    with tab_research:
        st.subheader("A/B Compare")
        if ab_runs.empty or ab_metrics.empty:
            st.info("No A/B compare runs found. Run: python -m xauusd_bot compare-backtest --config config.long.yaml --compare-max-bars 1000 --train-tail-rows 30000")
        else:
            latest_run = ab_runs.sort_values("created_at", ascending=False).iloc[0]
            run_id = latest_run["run_id"]
            latest_metrics = ab_metrics[ab_metrics["run_id"] == run_id].copy()
            pivot = latest_metrics.pivot(index="variant", columns="metric_name", values="metric_value").sort_index()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Run ID", str(run_id)[:8])
            c2.metric("Test Start", str(latest_run["test_start"]))
            c3.metric("Compare Bars", int(latest_run["compare_max_bars"]) if pd.notna(latest_run["compare_max_bars"]) else 0)
            c4.metric("Train Tail Rows", int(latest_run["train_tail_rows"]) if pd.notna(latest_run["train_tail_rows"]) else 0)
            if {"baseline", "adaptive", "delta"}.issubset(set(pivot.index.astype(str))):
                metric_cols = ["total_pnl", "final_equity", "win_rate", "expectancy", "max_drawdown", "gate_blocked"]
                metric_cols = [col for col in metric_cols if col in pivot.columns]
                st.subheader("Latest Compare Metrics")
                st.dataframe(pivot[metric_cols], use_container_width=True)
                top_cols = [col for col in ["total_pnl", "win_rate", "gate_blocked", "max_drawdown"] if col in pivot.columns]
                metric_cards = st.columns(len(top_cols)) if top_cols else []
                for idx, col in enumerate(top_cols):
                    metric_cards[idx].metric(
                        col,
                        f"{pivot.loc['adaptive', col]:,.4f}",
                        delta=f"{pivot.loc['delta', col]:+,.4f}",
                    )
            st.subheader("Run History")
            st.dataframe(ab_runs.sort_values("created_at", ascending=False), use_container_width=True)

    with tab_research:
        st.subheader("Policy Sweep")
        if sweep_runs.empty or sweep_results.empty:
            st.info("No policy sweep found. Run: python -m xauusd_bot sweep-policy --config config.long.yaml --compare-max-bars 400 --train-tail-rows 15000")
        else:
            latest_sweep = sweep_runs.sort_values("created_at", ascending=False).iloc[0]
            sweep_run_id = latest_sweep["run_id"]
            latest_results = sweep_results[sweep_results["run_id"] == sweep_run_id].copy().sort_values("rank_score", ascending=False)
            c1, c2, c3 = st.columns(3)
            c1.metric("Run ID", str(sweep_run_id)[:8])
            c2.metric("Candidates", int(latest_sweep["candidate_count"]))
            c3.metric("Compare Bars", int(latest_sweep["compare_max_bars"]) if pd.notna(latest_sweep["compare_max_bars"]) else 0)
            if not latest_results.empty:
                best = latest_results.iloc[0]
                st.subheader("Best Candidate")
                st.json(json.loads(best["policy_json"]))
                st.dataframe(latest_results.drop(columns=["run_id"]), use_container_width=True)
            st.subheader("Sweep History")
            st.dataframe(sweep_runs.sort_values("created_at", ascending=False), use_container_width=True)

    with tab_research:
        st.subheader("Blocked Decision Audit")
        if blocked_audit_runs.empty or blocked_audit_details.empty:
            st.info("No blocked-decision audit found. Run: python -m xauusd_bot audit-blocked-decisions --config config.long.yaml --limit 50")
        else:
            latest_audit = blocked_audit_runs.sort_values("created_at", ascending=False).iloc[0]
            audit_run_id = latest_audit["run_id"]
            audit_details = blocked_audit_details[blocked_audit_details["run_id"] == audit_run_id].copy()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Audited", int(latest_audit["audited_count"]))
            c2.metric("TP", int(latest_audit["tp_count"]))
            c3.metric("SL", int(latest_audit["sl_count"]))
            c4.metric("Avg PnL", f"{float(latest_audit['avg_pnl']):,.4f}")
            if not audit_details.empty:
                outcome_mix = audit_details["outcome"].value_counts().rename_axis("outcome").reset_index(name="count")
                st.subheader("Outcome Mix")
                st.dataframe(outcome_mix, use_container_width=True)
                st.subheader("Audit Details")
                st.dataframe(audit_details.sort_values("decision_timestamp", ascending=False), use_container_width=True)
            st.subheader("Audit Run History")
            st.dataframe(blocked_audit_runs.sort_values("created_at", ascending=False), use_container_width=True)

    with tab_research:
        st.subheader("Forward Gate Audit")
        if forward_gate_runs.empty or forward_gate_details.empty:
            st.info("No forward gate audit found. Run: python -m xauusd_bot audit-forward-gate --config config.tomorrow.yaml")
        else:
            latest_gate = forward_gate_runs.sort_values("created_at", ascending=False).iloc[0]
            gate_run_id = latest_gate["run_id"]
            gate_details = forward_gate_details[forward_gate_details["run_id"] == gate_run_id].copy()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Reviewed", int(latest_gate["reviewed_count"]))
            c2.metric("Gate Blocked", int(latest_gate["gate_blocked_count"]))
            c3.metric("Gate Allowed", int(latest_gate["gate_allowed_count"]))
            c4.metric("Risk Blocked", int(latest_gate["risk_blocked_count"]))
            if not gate_details.empty:
                st.subheader("Action By Regime")
                action_mix = gate_details.groupby(["regime", "action"]).size().reset_index(name="count")
                st.dataframe(action_mix.sort_values(["regime", "action"]), use_container_width=True)
                st.subheader("Shock Tags")
                tagged = gate_details[gate_details["shock_tags"].notna() & (gate_details["shock_tags"].astype(str) != "none")]
                st.dataframe(tagged.sort_values("decision_timestamp", ascending=False), use_container_width=True)
                st.subheader("Gate Details")
                st.dataframe(gate_details.sort_values("decision_timestamp", ascending=False), use_container_width=True)
            st.subheader("Forward Gate Run History")
            st.dataframe(forward_gate_runs.sort_values("created_at", ascending=False), use_container_width=True)

    with tab_research:
        st.subheader("Scenario Evaluation")
        if scenario_runs.empty or scenario_metrics.empty:
            st.info("No scenario runs found. Run: python -m xauusd_bot build-scenarios --config config.long.yaml and python -m xauusd_bot compare-scenarios --config config.long.yaml")
        else:
            latest_run = scenario_runs.sort_values("created_at", ascending=False).iloc[0]
            run_id = latest_run["run_id"]
            latest_metrics = scenario_metrics[scenario_metrics["run_id"] == run_id].copy()
            pivot = latest_metrics.pivot_table(
                index=["variant", "scenario_family", "overlay_type", "data_origin"],
                columns="metric_name",
                values="metric_value",
                aggfunc="first",
            ).reset_index()
            c1, c2, c3 = st.columns(3)
            c1.metric("Scenario Run", str(run_id)[:8])
            c2.metric("Variant", str(latest_run["variant"]))
            c3.metric("Scenario Mode", str(latest_run["scenario_mode"]))
            if not training_provenance.empty:
                latest_prov = training_provenance.sort_values("created_at", ascending=False).iloc[0]
                st.subheader("Training Provenance")
                st.dataframe(pd.DataFrame([latest_prov]), use_container_width=True)
            if not pivot.empty:
                leaderboard = pivot.sort_values("total_r", ascending=False) if "total_r" in pivot.columns else pivot
                st.subheader("Scenario Leaderboard")
                st.dataframe(leaderboard, use_container_width=True)
                if "total_r" in pivot.columns:
                    weakest = pivot.sort_values("total_r", ascending=True).head(10)
                    st.subheader("Weakest Scenarios")
                    st.dataframe(weakest, use_container_width=True)
            st.subheader("Scenario Run History")
            st.dataframe(scenario_runs.sort_values("created_at", ascending=False), use_container_width=True)

    with tab_advanced:
        st.subheader("Trade Journal")
        if journal.empty:
            st.info("No journal records found. Run: python -m xauusd_bot journal-build --config config.yaml")
        else:
            show = journal.copy()
            for col in ["strategy_ids_json", "contributors_json", "blockers_json", "setup_tags_json", "market_regime_tags_json", "evidence_json"]:
                if col in show.columns:
                    show[col] = show[col].astype(str)
            st.dataframe(show.tail(300), use_container_width=True)

    with tab_advanced:
        st.subheader("Wiki Notes")
        if wiki_notes.empty:
            st.info("No wiki notes found. Run: python -m xauusd_bot wiki-sync --config config.yaml")
        else:
            note_types = ["All"] + sorted(wiki_notes["note_type"].astype(str).unique().tolist())
            selected = st.selectbox("Note Type", note_types, index=0)
            show = wiki_notes.copy()
            if selected != "All":
                show = show[show["note_type"] == selected]
            st.dataframe(show.sort_values("id", ascending=False), use_container_width=True)


if __name__ == "__main__":
    main()
