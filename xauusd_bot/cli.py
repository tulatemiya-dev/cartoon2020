from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .audit import audit_blocked_decisions, audit_forward_gate
from .backtest import Backtester
from .config import StorageConfig, load_config
from .dataset import build_dataset, save_dataset
from .journal import build_trade_journal, persist_analysis_notes, propose_optimization, retrieve_decision_support_context, review_backtest, review_runtime, search_wiki, sync_wiki
from .llm import LlmClient, load_llm_config
from .metrics import summarize_trades
from .ml_agent import load_model, save_model, train_meta_agent
from .ml_backtest import MlBacktester
from .notifier import notify_telegram, telegram_status
from .ops import bootstrap_knowledge, build_prelive_report, freeze_profile, persist_prelive_report
from .paper_runtime import PaperTrader
from .resample import resample_ohlc
from .scenario import (
    augment_dataset_with_scenarios,
    build_scenario_catalog,
    evaluate_scenarios,
    save_scenario_report,
    train_model_for_scenarios,
)
from .storage import Storage
from .walk_forward import run_walk_forward, save_walk_forward_report


def run_backtest(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    result = Backtester(config, storage).run(reset=True)
    print(f"Backtest complete")
    print(f"Trades: {result.trades}")
    print(f"Closed trades: {result.closed_trades}")
    print(f"Final equity: {result.final_equity:.2f}")
    print(f"Total PnL: {result.total_pnl:.2f}")
    print(f"SQLite: {config.storage.sqlite_path}")


def run_dashboard(config_path: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "xauusd_bot/dashboard.py", "--", "--config", config_path],
        check=False,
    )


def run_build_dataset(config_path: str, scenario_mode: str | None = None) -> None:
    config = load_config(config_path)
    if scenario_mode:
        config.ml["scenario_mode"] = scenario_mode
    base_dataset = build_dataset(config)
    dataset, summary = augment_dataset_with_scenarios(config, base_dataset)
    path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(path, index=False)
    storage = Storage(config.storage.sqlite_path)
    storage.save_training_provenance_run(
        str(uuid4()),
        config_path=str(Path(config_path).resolve()),
        dataset_path=str(path),
        scenario_mode=str(config.ml.get("scenario_mode", "real_plus_scenario")),
        summary=summary,
    )
    storage.commit()
    storage.close()
    dataset = pd.read_csv(path)
    print("Dataset complete")
    print(f"Rows: {len(dataset)}")
    print(f"Labels: {dataset['label'].value_counts().to_dict()}")
    print(f"Scenario mode: {config.ml.get('scenario_mode', 'real_plus_scenario')}")
    print(f"Provenance: {summary}")
    print(f"CSV: {path}")


def run_train_meta(config_path: str) -> None:
    config = load_config(config_path)
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        dataset_path = save_dataset(config)
    dataset = pd.read_csv(dataset_path)
    model, report = train_meta_agent(dataset, config.ml)
    model_path = save_model(model, config.ml.get("model_path", "storage/meta_agent.joblib"))
    print("Meta-agent trained")
    print(report)
    print(f"Model: {model_path}")


def run_walk_forward_command(config_path: str) -> None:
    config = load_config(config_path)
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        dataset_path = save_dataset(config)
    dataset = pd.read_csv(dataset_path)
    report = run_walk_forward(config, dataset)
    output = save_walk_forward_report(config, report)
    print("Walk-forward complete")
    if report.empty:
        print("No folds produced. Increase max_bars or reduce train/test windows.")
    else:
        print(report.to_string(index=False))
        if "threshold" in report.columns:
            summary = report.groupby("threshold").agg(
                folds=("fold", "count"),
                positive_folds=("total_r", lambda s: int((s > 0).sum())),
                total_r=("total_r", "sum"),
                avg_win_rate=("win_rate", "mean"),
                avg_expectancy_r=("expectancy_r", "mean"),
                avg_profit_factor_r=("profit_factor_r", "mean"),
                baseline_total_r=("baseline_total_r", "sum"),
                beats_baseline_folds=("beats_baseline_total_r", "sum"),
            )
            print("Threshold summary")
            print(summary.to_string())
        else:
            print(f"Total R: {report['total_r'].sum():.2f}")
            print(f"Average win rate: {report['win_rate'].mean():.3f}")
    print(f"Report: {output}")


def run_backtest_ml(config_path: str) -> None:
    config = load_config(config_path)
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        dataset_path = save_dataset(config)
    dataset = pd.read_csv(dataset_path).sort_values("timestamp").reset_index(drop=True)
    train_ratio = float(config.ml.get("backtest_train_ratio", 0.70))
    split_idx = max(1, min(len(dataset) - 1, int(len(dataset) * train_ratio)))
    train = dataset.iloc[:split_idx].copy()
    test_start = dataset.iloc[split_idx]["timestamp"]
    model, report = train_meta_agent(train, config.ml)
    model_path = save_model(model, config.ml.get("model_path", "storage/meta_agent.joblib"))
    config.ml["_backtest_start_timestamp"] = test_start
    storage = Storage(config.storage.sqlite_path)
    result = MlBacktester(config, storage, model).run(reset=True)
    print("Holdout training report")
    print(report)
    print(f"Model: {model_path}")
    print(f"Backtest starts: {test_start}")
    print("ML backtest complete")
    print(f"Trades: {result.trades}")
    print(f"Closed trades: {result.closed_trades}")
    print(f"Final equity: {result.final_equity:.2f}")
    print(f"Total PnL: {result.total_pnl:.2f}")
    print(f"SQLite: {config.storage.sqlite_path}")


def run_compare_backtest(config_path: str, compare_max_bars: int | None = None, train_tail_rows: int | None = None) -> None:
    config = load_config(config_path)
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        dataset_path = save_dataset(config)
    dataset = pd.read_csv(dataset_path).sort_values("timestamp").reset_index(drop=True)
    if train_tail_rows is not None and train_tail_rows > 0 and len(dataset) > train_tail_rows:
        dataset = dataset.tail(train_tail_rows).reset_index(drop=True)
    train_ratio = float(config.ml.get("backtest_train_ratio", 0.70))
    split_idx = max(1, min(len(dataset) - 1, int(len(dataset) * train_ratio)))
    train = dataset.iloc[:split_idx].copy()
    test_start = dataset.iloc[split_idx]["timestamp"]
    model, report = train_meta_agent(train, config.ml)

    with tempfile.TemporaryDirectory(prefix="xauusd_compare_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        baseline_db = tmpdir_path / "baseline.sqlite"
        adaptive_db = tmpdir_path / "adaptive.sqlite"
        _seed_compare_db(config.storage.sqlite_path, baseline_db)
        _seed_compare_db(config.storage.sqlite_path, adaptive_db)

        baseline_cfg = _config_for_compare(config, baseline_db, test_start, adaptive_enabled=False, compare_max_bars=compare_max_bars)
        adaptive_cfg = _config_for_compare(config, adaptive_db, test_start, adaptive_enabled=True, compare_max_bars=compare_max_bars)

        baseline_storage = Storage(baseline_cfg.storage.sqlite_path)
        adaptive_storage = Storage(adaptive_cfg.storage.sqlite_path)
        baseline_result = MlBacktester(baseline_cfg, baseline_storage, model).run(reset=True)
        adaptive_result = MlBacktester(adaptive_cfg, adaptive_storage, model).run(reset=True)
        baseline_summary = _compare_summary(baseline_storage, baseline_result, baseline_cfg.account.starting_balance, "baseline")
        adaptive_summary = _compare_summary(adaptive_storage, adaptive_result, adaptive_cfg.account.starting_balance, "adaptive")
        baseline_storage.close()
        adaptive_storage.close()

    compare_df = pd.DataFrame([baseline_summary, adaptive_summary]).set_index("variant")
    compare_df.loc["delta"] = {
        col: float(compare_df.loc["adaptive", col]) - float(compare_df.loc["baseline", col])
        for col in compare_df.columns
    }
    comparison_lines = []
    for metric in compare_df.columns:
        base_value = float(compare_df.loc["baseline", metric])
        adaptive_value = float(compare_df.loc["adaptive", metric])
        delta = adaptive_value - base_value
        comparison_lines.append(
            {
                "title": f"Compare {metric}",
                "summary": f"{metric}: baseline={base_value:.4f}, adaptive={adaptive_value:.4f}, delta={delta:+.4f}.",
                "evidence_score": abs(delta),
                "source_refs": [str(config.storage.sqlite_path)],
            }
        )

    source_storage = Storage(config.storage.sqlite_path)
    run_id = str(uuid4())
    source_storage.save_ab_compare_run(
        run_id,
        label="baseline_vs_adaptive_gate",
        config_path=str(Path(config_path).resolve()),
        dataset_path=str(dataset_path),
        model_path=str(Path(config.ml.get("model_path", "storage/meta_agent.joblib")).resolve() if Path(config.ml.get("model_path", "storage/meta_agent.joblib")).is_absolute() else (Path.cwd() / config.ml.get("model_path", "storage/meta_agent.joblib")).resolve()),
        test_start=str(test_start),
        compare_max_bars=compare_max_bars,
        train_tail_rows=train_tail_rows,
        metrics_by_variant={
            "baseline": {k: float(v) for k, v in baseline_summary.items() if k != "variant"},
            "adaptive": {k: float(v) for k, v in adaptive_summary.items() if k != "variant"},
            "delta": {k: float(v) for k, v in compare_df.loc["delta"].to_dict().items()},
        },
    )
    persisted = persist_analysis_notes(source_storage, "ab_compare", comparison_lines)
    source_storage.close()

    print("Holdout training report")
    print(report)
    print(f"Backtest starts: {test_start}")
    print("A/B comparison complete")
    print(f"Run ID: {run_id}")
    print(compare_df.to_string())
    print(f"Comparison notes saved: {persisted}")


def run_build_scenarios(config_path: str, output_dir: str | None = None) -> None:
    config = load_config(config_path)
    result = build_scenario_catalog(config, output_dir=output_dir)
    print("Scenario build complete")
    print(f"Catalog rows: {result.catalog_rows}")
    print(f"Catalog: {result.catalog_path}")
    print(f"Window dir: {result.window_dir}")


def run_backtest_scenarios(config_path: str, scenario_mode: str | None = None) -> None:
    config = load_config(config_path)
    if scenario_mode:
        config.ml["scenario_mode"] = scenario_mode
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        run_build_dataset(config_path, scenario_mode=scenario_mode)
    dataset = pd.read_csv(dataset_path)
    if "data_origin" not in dataset.columns or "scenario" not in set(dataset.get("data_origin", pd.Series(dtype=str)).astype(str).unique()):
        run_build_dataset(config_path, scenario_mode=scenario_mode or "real_plus_scenario")
        dataset = pd.read_csv(dataset_path)
    model, report = train_model_for_scenarios(config, dataset)
    model_path = save_model(model, config.ml.get("model_path", "storage/meta_agent.joblib"))
    storage = Storage(config.storage.sqlite_path)
    scenario_report, overall = evaluate_scenarios(config, storage, model, dataset)
    run_id = str(uuid4())
    storage.save_scenario_run(
        run_id,
        label="scenario_backtest",
        config_path=str(Path(config_path).resolve()),
        dataset_path=str(dataset_path),
        model_path=str(model_path),
        scenario_mode=str(config.ml.get("scenario_mode", "real_plus_scenario")),
        variant="all",
        total_rows=int(overall.get("scenario_rows", 0.0)),
        metrics=scenario_report.to_dict(orient="records"),
    )
    storage.commit()
    storage.close()
    output = save_scenario_report(config, scenario_report, suffix="scenario_backtest_report.csv")
    print("Scenario backtest complete")
    print(report)
    print(f"Run ID: {run_id}")
    print(f"Overall: {overall}")
    print(f"Report: {output}")


def run_compare_scenarios(config_path: str, scenario_mode: str | None = None) -> None:
    config = load_config(config_path)
    if scenario_mode:
        config.ml["scenario_mode"] = scenario_mode
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        run_build_dataset(config_path, scenario_mode=scenario_mode)
    dataset = pd.read_csv(dataset_path)
    if "data_origin" not in dataset.columns or "scenario" not in set(dataset.get("data_origin", pd.Series(dtype=str)).astype(str).unique()):
        run_build_dataset(config_path, scenario_mode=scenario_mode or "real_plus_scenario")
        dataset = pd.read_csv(dataset_path)
    model, report = train_model_for_scenarios(config, dataset)
    model_path = save_model(model, config.ml.get("model_path", "storage/meta_agent.joblib"))
    storage = Storage(config.storage.sqlite_path)
    scenario_report, overall = evaluate_scenarios(config, storage, model, dataset)
    run_id = str(uuid4())
    storage.save_scenario_run(
        run_id,
        label="scenario_compare",
        config_path=str(Path(config_path).resolve()),
        dataset_path=str(dataset_path),
        model_path=str(model_path),
        scenario_mode=str(config.ml.get("scenario_mode", "real_plus_scenario")),
        variant="baseline_vs_model_vs_adaptive",
        total_rows=int(overall.get("scenario_rows", 0.0)),
        metrics=scenario_report.to_dict(orient="records"),
    )
    comparison_notes = []
    if not scenario_report.empty:
        grouped = scenario_report.groupby(["variant"]).agg(total_r=("total_r", "sum"), avg_win_rate=("win_rate", "mean"), skip_rate=("skip_rate", "mean")).reset_index()
        for _, row in grouped.iterrows():
            comparison_notes.append(
                {
                    "title": f"Scenario {row['variant']}",
                    "summary": f"total_r={row['total_r']:.4f}, avg_win_rate={row['avg_win_rate']:.4f}, skip_rate={row['skip_rate']:.4f}.",
                    "evidence_score": abs(float(row["total_r"])),
                    "source_refs": [run_id, str(row["variant"])],
                }
            )
    persisted = persist_analysis_notes(storage, "scenario_compare", comparison_notes) if comparison_notes else 0
    storage.commit()
    storage.close()
    output = save_scenario_report(config, scenario_report, suffix="scenario_compare_report.csv")
    print("Scenario compare complete")
    print(report)
    print(f"Run ID: {run_id}")
    print(f"Overall: {overall}")
    if not scenario_report.empty:
        summary = scenario_report.groupby("variant").agg(total_r=("total_r", "sum"), avg_win_rate=("win_rate", "mean"), skip_rate=("skip_rate", "mean"))
        print(summary.to_string())
    print(f"Notes saved: {persisted}")
    print(f"Report: {output}")


def run_sweep_policy(config_path: str, compare_max_bars: int | None = None, train_tail_rows: int | None = None) -> None:
    config = load_config(config_path)
    dataset_path = Path(config.ml.get("dataset_path", "storage/ml_dataset.csv"))
    if not dataset_path.is_absolute():
        dataset_path = Path.cwd() / dataset_path
    if not dataset_path.exists():
        dataset_path = save_dataset(config)
    dataset = pd.read_csv(dataset_path).sort_values("timestamp").reset_index(drop=True)
    if train_tail_rows is not None and train_tail_rows > 0 and len(dataset) > train_tail_rows:
        dataset = dataset.tail(train_tail_rows).reset_index(drop=True)
    train_ratio = float(config.ml.get("backtest_train_ratio", 0.70))
    split_idx = max(1, min(len(dataset) - 1, int(len(dataset) * train_ratio)))
    train = dataset.iloc[:split_idx].copy()
    test_start = dataset.iloc[split_idx]["timestamp"]
    model, report = train_meta_agent(train, config.ml)
    candidates = list(config.llm.get("policy_sweep_candidates", []))
    if not candidates:
        raise SystemExit("No llm.policy_sweep_candidates configured.")

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="xauusd_sweep_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        for idx, candidate in enumerate(candidates, start=1):
            candidate_id = str(candidate.get("candidate_id", f"candidate_{idx}"))
            variant_db = tmpdir_path / f"{candidate_id}.sqlite"
            _seed_compare_db(config.storage.sqlite_path, variant_db)
            variant_cfg = _config_for_policy_candidate(
                config,
                variant_db,
                str(test_start),
                candidate,
                compare_max_bars=compare_max_bars,
            )
            variant_storage = Storage(variant_cfg.storage.sqlite_path)
            variant_result = MlBacktester(variant_cfg, variant_storage, model).run(reset=True)
            compare_summary = _compare_summary(variant_storage, variant_result, variant_cfg.account.starting_balance, candidate_id)
            blocked_audit = _audit_blocked_from_storage(variant_cfg, variant_storage, max_rows=50)
            variant_storage.close()
            rank_score = _policy_rank_score(compare_summary, blocked_audit)
            results.append(
                {
                    "candidate_id": candidate_id,
                    "rank_score": rank_score,
                    "total_pnl": float(compare_summary["total_pnl"]),
                    "max_drawdown": float(compare_summary["max_drawdown"]),
                    "win_rate": float(compare_summary["win_rate"]),
                    "gate_blocked": float(compare_summary["gate_blocked"]),
                    "blocked_tp": float(blocked_audit.tp_count),
                    "blocked_sl": float(blocked_audit.sl_count),
                    "blocked_open_end": float(blocked_audit.open_end_count),
                    "blocked_total_pnl": float(blocked_audit.total_pnl),
                    "policy": candidate,
                }
            )

    results = sorted(results, key=lambda item: item["rank_score"], reverse=True)
    run_id = str(uuid4())
    storage = Storage(config.storage.sqlite_path)
    storage.save_policy_sweep_run(
        run_id,
        label="adaptive_gate_policy_sweep",
        config_path=str(Path(config_path).resolve()),
        compare_max_bars=compare_max_bars,
        train_tail_rows=train_tail_rows,
        candidate_count=len(results),
        results=results,
    )
    notes = [
        {
            "title": f"Policy {item['candidate_id']}",
            "summary": (
                f"rank_score={item['rank_score']:.4f}, total_pnl={item['total_pnl']:.4f}, "
                f"max_drawdown={item['max_drawdown']:.4f}, win_rate={item['win_rate']:.4f}, "
                f"gate_blocked={item['gate_blocked']:.0f}, blocked_tp={item['blocked_tp']:.0f}, blocked_sl={item['blocked_sl']:.0f}."
            ),
            "evidence_score": float(item["rank_score"]),
            "source_refs": [run_id, item["candidate_id"]],
        }
        for item in results
    ]
    persisted = persist_analysis_notes(storage, "policy_sweep", notes)
    storage.commit()
    storage.close()
    print("Policy sweep complete")
    print(report)
    print(f"Run ID: {run_id}")
    print(pd.DataFrame(results).drop(columns=["policy"]).to_string(index=False))
    print(f"Notes saved: {persisted}")


def _seed_compare_db(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        shutil.copy2(source, target)
        return
    Storage(target).close()


def _config_for_compare(config, sqlite_path: Path, test_start: str, adaptive_enabled: bool, compare_max_bars: int | None = None):
    llm_cfg = dict(config.llm)
    policy = dict(llm_cfg.get("decision_support_policy", {}))
    policy["enabled"] = adaptive_enabled
    llm_cfg["decision_support_policy"] = policy
    llm_cfg["enabled"] = bool(config.llm.get("enabled", False)) if adaptive_enabled else False
    ml_cfg = dict(config.ml)
    ml_cfg["_backtest_start_timestamp"] = test_start
    execution_cfg = config.execution
    if compare_max_bars is not None:
        execution_cfg = replace(config.execution, max_bars=compare_max_bars)
    return replace(
        config,
        storage=StorageConfig(sqlite_path=sqlite_path),
        execution=execution_cfg,
        ml=ml_cfg,
        llm=llm_cfg,
    )


def _config_for_policy_candidate(config, sqlite_path: Path, test_start: str, candidate: dict, compare_max_bars: int | None = None):
    llm_cfg = dict(config.llm)
    policy = dict(llm_cfg.get("decision_support_policy", {}))
    policy.update({k: v for k, v in candidate.items() if k != "candidate_id"})
    llm_cfg["decision_support_policy"] = policy
    llm_cfg["enabled"] = bool(config.llm.get("enabled", False))
    execution_cfg = config.execution
    risk_cfg = dict(getattr(execution_cfg, "decision_support_risk", {}) or {})
    for key in ["block_warning_score", "size_scale_start", "min_size_scale"]:
        if key in candidate:
            risk_cfg[key] = candidate[key]
    execution_cfg = replace(execution_cfg, decision_support_risk=risk_cfg)
    if compare_max_bars is not None:
        execution_cfg = replace(execution_cfg, max_bars=compare_max_bars, decision_support_risk=risk_cfg)
    ml_cfg = dict(config.ml)
    ml_cfg["_backtest_start_timestamp"] = test_start
    return replace(
        config,
        storage=StorageConfig(sqlite_path=sqlite_path),
        execution=execution_cfg,
        ml=ml_cfg,
        llm=llm_cfg,
    )


def _compare_summary(storage: Storage, result, starting_balance: float, variant: str) -> dict[str, float | str]:
    trades = pd.read_sql_query("SELECT * FROM trades", storage.conn)
    decisions = pd.read_sql_query("SELECT * FROM agent_decisions", storage.conn)
    closed = trades[trades["outcome"].isin(["tp", "sl", "open_end"])] if not trades.empty else trades
    metrics = summarize_trades(closed, starting_balance=starting_balance)
    gate_blocked = 0
    non_none_decisions = 0
    if not decisions.empty:
        gate_blocked = int(decisions["reason"].astype(str).str.contains("Decision-support gate blocked entry", regex=False).sum())
        non_none_decisions = int((decisions["side"] != "none").sum())
    return {
        "variant": variant,
        "trades": float(result.trades),
        "closed_trades": float(result.closed_trades),
        "final_equity": float(result.final_equity),
        "total_pnl": float(result.total_pnl),
        "win_rate": float(metrics["win_rate"]),
        "expectancy": float(metrics["expectancy"]),
        "max_drawdown": float(metrics["max_drawdown"]),
        "profit_factor": float(metrics["profit_factor"]),
        "decision_rows": float(len(decisions)),
        "non_none_decisions": float(non_none_decisions),
        "gate_blocked": float(gate_blocked),
    }


def _audit_blocked_from_storage(config, storage: Storage, max_rows: int | None = None):
    from .audit import _simulate_blocked_decision, BlockedAuditResult
    decisions = pd.read_sql_query(
        "SELECT * FROM agent_decisions WHERE reason LIKE '%Decision-support gate blocked entry%' ORDER BY timestamp",
        storage.conn,
    )
    source_count = len(decisions)
    if decisions.empty:
        return BlockedAuditResult(0, 0, 0, 0, 0, 0.0, 0.0, [])
    if max_rows is not None and max_rows > 0:
        decisions = decisions.tail(max_rows).reset_index(drop=True)
    market = load_market_data(config.data)
    entry = market[config.entry_timeframe].copy().reset_index(drop=True)
    if config.execution.max_bars:
        entry = entry.tail(config.execution.max_bars).reset_index(drop=True)
    details = []
    tp_count = sl_count = open_end_count = 0
    total_pnl = 0.0
    for _, row in decisions.iterrows():
        detail = _simulate_blocked_decision(row, entry, config)
        if detail is None:
            continue
        details.append(detail)
        total_pnl += float(detail["pnl"])
        if detail["outcome"] == "tp":
            tp_count += 1
        elif detail["outcome"] == "sl":
            sl_count += 1
        else:
            open_end_count += 1
    audited_count = len(details)
    avg_pnl = total_pnl / audited_count if audited_count else 0.0
    return BlockedAuditResult(source_count, audited_count, tp_count, sl_count, open_end_count, total_pnl, avg_pnl, details)


def _policy_rank_score(compare_summary: dict[str, float | str], blocked_audit) -> float:
    pnl = float(compare_summary["total_pnl"])
    drawdown_penalty = abs(float(compare_summary["max_drawdown"])) * 0.25
    blocked_quality = blocked_audit.tp_count - blocked_audit.sl_count
    gate_penalty = float(compare_summary["gate_blocked"]) * 2.0
    return round(pnl - drawdown_penalty - blocked_quality * 5.0 - gate_penalty, 4)


def run_resample(input_path: str, output_dir: str, symbol: str) -> None:
    outputs = resample_ohlc(input_path, output_dir, symbol)
    print("Resample complete")
    for timeframe, path in outputs.items():
        print(f"{timeframe}: {path}")
    print(f"Report: {Path(output_dir) / f'{symbol}_resample_report.csv'}")


def run_paper(config_path: str, once: bool = False, max_loops: int | None = None) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    result = PaperTrader(config, storage).run(once=once, max_loops=max_loops)
    print("Paper runtime complete")
    print(f"Processed candles: {result.processed_candles}")
    print(f"Opened trades: {result.opened_trades}")
    print(f"Closed trades: {result.closed_trades}")
    print(f"Status: {result.status}")
    print(f"SQLite: {config.storage.sqlite_path}")


def run_paper_status(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    open_trades = storage.load_open_trades()
    recent_ipc_timeouts = storage.conn.execute(
        """
        SELECT COUNT(*)
        FROM daemon_events
        WHERE LOWER(message) LIKE '%ipc timeout%'
        """
    ).fetchone()[0]
    print("Paper status")
    print(f"SQLite: {config.storage.sqlite_path}")
    print(f"Paper symbol: {storage.get_state('paper_symbol') or config.paper.get('symbol', config.symbol)}")
    if storage.get_state("mt5_last_symbol"):
        print(f"Resolved MT5 symbol: {storage.get_state('mt5_last_symbol')}")
    print(f"MT5 status: {storage.get_state('mt5_connect_status') or 'unknown'}")
    if storage.get_state("mt5_last_connect_attempt_at"):
        print(f"MT5 last attempt: {storage.get_state('mt5_last_connect_attempt_at')}")
    if storage.get_state("mt5_last_connect_ok_at"):
        print(f"MT5 last success: {storage.get_state('mt5_last_connect_ok_at')}")
    if storage.get_state("mt5_last_symbol_resolved_at"):
        print(f"MT5 last symbol resolve: {storage.get_state('mt5_last_symbol_resolved_at')}")
    if storage.get_state("mt5_last_connect_message"):
        print(f"MT5 last message: {storage.get_state('mt5_last_connect_message')}")
    print(f"Recent IPC timeout events: {recent_ipc_timeouts}")
    print(f"Open trades: {len(open_trades)}")
    print(f"Last processed candle: {storage.get_state('last_processed_timestamp')}")
    print(f"Equity: {storage.get_state('equity') or config.account.starting_balance}")
    print(f"Trading halted: {storage.get_state('trading_halted') == '1'}")
    print(f"Prelive ready: {storage.get_state('prelive_ready') == '1'}")
    print(f"Go-live ready: {storage.get_state('go_live_ready') == '1'}")
    if storage.get_state("prelive_summary"):
        print(f"Prelive summary: {storage.get_state('prelive_summary')}")
    if storage.get_state("frozen_config_path"):
        print(f"Frozen config: {storage.get_state('frozen_config_path')}")
    if storage.get_state("frozen_config_hash"):
        print(f"Frozen config hash: {storage.get_state('frozen_config_hash')}")
    events = storage.conn.execute(
        "SELECT component, level, message, created_at FROM daemon_events ORDER BY id DESC LIMIT 10"
    ).fetchall()
    for event in events:
        print(f"[{event['created_at']}] {event['component']} {event['level']}: {event['message']}")
    storage.close()


def run_ops_health(config_path: str, dashboard_url: str | None = None) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    dashboard_target = dashboard_url or "http://localhost:8504"
    recent_ipc_timeouts = int(
        storage.conn.execute(
            """
            SELECT COUNT(*)
            FROM daemon_events
            WHERE LOWER(message) LIKE '%ipc timeout%'
            """
        ).fetchone()[0]
    )
    prelive_ready = storage.get_state("prelive_ready") == "1"
    go_live_ready = storage.get_state("go_live_ready") == "1"
    prelive_summary = storage.get_state("prelive_summary") or ""
    mt5_status = storage.get_state("mt5_connect_status") or "unknown"
    mt5_last_symbol = storage.get_state("mt5_last_symbol") or ""
    mt5_last_connect = storage.get_state("mt5_last_connect_ok_at") or storage.get_state("mt5_last_connect_attempt_at") or ""
    last_processed_raw = storage.get_state("last_processed_timestamp")
    runtime_status, runtime_detail = _runtime_health_status(last_processed_raw)
    dashboard_status, dashboard_detail = _dashboard_health_status(dashboard_target)

    print("Ops health")
    print(f"SQLite: {config.storage.sqlite_path}")
    print(f"Prelive ready: {prelive_ready}")
    print(f"Go-live ready: {go_live_ready}")
    print(f"Prelive summary: {prelive_summary}")
    print(f"MT5 status: {mt5_status}")
    print(f"MT5 last symbol: {mt5_last_symbol}")
    print(f"MT5 last connect: {mt5_last_connect}")
    print(f"Recent IPC timeout events: {recent_ipc_timeouts}")
    print(f"Runtime health: {runtime_status}")
    print(f"Runtime detail: {runtime_detail}")
    print(f"Dashboard health: {dashboard_status}")
    print(f"Dashboard detail: {dashboard_detail}")
    degraded = dashboard_status == "error" or mt5_status in {"mt5_ipc_timeout", "mt5_connect_failed"} or runtime_status == "error"
    if degraded:
        notify_telegram(
            storage,
            config,
            event_key="ops_health_degraded",
            title=f"{config.paper.get('symbol', config.symbol)} Demo Alert",
            lines=[
                "Status: Ops health degraded",
                f"MT5: {mt5_status}",
                f"Runtime: {runtime_status}",
                f"Dashboard: {dashboard_status}",
                f"Time: {datetime.utcnow().isoformat()}",
            ],
            level="warning",
        )
        storage.commit()
    storage.close()


def _runtime_health_status(last_processed_raw: str | None) -> tuple[str, str]:
    if not last_processed_raw:
        return "warning", "No last_processed_timestamp found."
    try:
        last_processed = datetime.fromisoformat(last_processed_raw)
    except ValueError:
        return "warning", f"Invalid last_processed_timestamp={last_processed_raw}"
    now_utc = datetime.utcnow()
    age = now_utc - last_processed
    if age <= timedelta(minutes=15):
        return "ok", f"Fresh runtime state. age_minutes={age.total_seconds() / 60.0:.1f}"
    if age <= timedelta(hours=12):
        return "warning", f"Runtime state is stale. age_minutes={age.total_seconds() / 60.0:.1f}"
    return "warning", f"Runtime state is very stale. age_hours={age.total_seconds() / 3600.0:.1f}"


def _dashboard_health_status(target: str) -> tuple[str, str]:
    try:
        with urllib.request.urlopen(target, timeout=5) as response:
            return "ok", f"url={target} status={response.status}"
    except urllib.error.URLError as exc:
        return "error", f"url={target} error={exc}"
    except Exception as exc:  # pragma: no cover
        return "error", f"url={target} error={exc}"


def run_journal_build(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    count = build_trade_journal(storage)
    print("Journal build complete")
    print(f"Records: {count}")
    print(f"SQLite: {config.storage.sqlite_path}")
    storage.close()


def run_wiki_sync(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    llm_client = LlmClient(load_llm_config(config.llm))
    counts = sync_wiki(storage, llm_client=llm_client)
    print("Wiki sync complete")
    for key, value in counts.items():
        print(f"{key}: {value}")
    print(f"SQLite: {config.storage.sqlite_path}")
    storage.close()


def run_wiki_search(config_path: str, query: str, limit: int) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    results = search_wiki(storage, query, limit=limit)
    print(f"Wiki search: {query}")
    if not results:
        print("No notes matched.")
    for item in results:
        print(f"[{item['note_type']}] {item['title']} score={item['score']}")
        print(item["content"])
    storage.close()


def run_decision_support_preview(config_path: str, query: str, limit: int) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    llm_client = LlmClient(load_llm_config(config.llm))
    context = retrieve_decision_support_context(storage, query, limit=limit, llm_client=llm_client)
    print("Decision support preview")
    print(f"Query: {context['query']}")
    print(f"Warning score: {context['warning_score']}")
    print(f"Summary: {context['summary']}")
    for item in context["matches"]:
        print(f"[{item['note_type']}] {item['title']} score={item['score']}")
    storage.close()


def run_review_backtest(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    findings = review_backtest(storage)
    persisted = persist_analysis_notes(storage, "backtest_review", findings) if findings else 0
    print("Backtest review")
    if not findings:
        print("No backtest findings available.")
    for item in findings:
        print(f"- {item['title']}: {item['summary']}")
    print(f"Notes saved: {persisted}")
    storage.close()


def run_review_runtime(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    findings = review_runtime(storage)
    persisted = persist_analysis_notes(storage, "ops_incident", findings) if findings else 0
    print("Runtime review")
    if not findings:
        print("No runtime findings available.")
    for item in findings:
        print(f"- {item['title']}: {item['summary']}")
    print(f"Notes saved: {persisted}")
    storage.close()


def run_propose_optimization(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    findings = propose_optimization(storage)
    persisted = persist_analysis_notes(storage, "optimization_proposal", findings) if findings else 0
    print("Optimization proposals")
    if not findings:
        print("No proposals available.")
    for item in findings:
        print(f"- {item['title']}: {item['summary']}")
    print(f"Notes saved: {persisted}")
    storage.close()


def run_audit_blocked_decisions(config_path: str, limit: int | None = None) -> None:
    result = audit_blocked_decisions(config_path, max_rows=limit)
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    run_id = str(uuid4())
    storage.save_blocked_decision_audit_run(
        run_id,
        label="blocked_decision_audit",
        config_path=str(Path(config_path).resolve()),
        max_rows=limit,
        source_decision_count=result.source_decision_count,
        audited_count=result.audited_count,
        tp_count=result.tp_count,
        sl_count=result.sl_count,
        open_end_count=result.open_end_count,
        total_pnl=result.total_pnl,
        avg_pnl=result.avg_pnl,
        details=result.details,
    )
    findings = [
        {
            "title": "Blocked decision audit summary",
            "summary": (
                f"audited={result.audited_count}, tp={result.tp_count}, sl={result.sl_count}, "
                f"open_end={result.open_end_count}, total_pnl={result.total_pnl:.4f}, avg_pnl={result.avg_pnl:.4f}."
            ),
            "evidence_score": abs(result.total_pnl),
            "source_refs": [run_id],
        }
    ]
    persisted = persist_analysis_notes(storage, "blocked_decision_audit", findings)
    storage.commit()
    storage.close()
    print("Blocked decision audit complete")
    print(f"Run ID: {run_id}")
    print(f"Source blocked decisions: {result.source_decision_count}")
    print(f"Audited decisions: {result.audited_count}")
    print(f"TP: {result.tp_count}")
    print(f"SL: {result.sl_count}")
    print(f"OPEN_END: {result.open_end_count}")
    print(f"Total PnL: {result.total_pnl:.4f}")
    print(f"Average PnL: {result.avg_pnl:.4f}")
    print(f"Notes saved: {persisted}")


def run_audit_forward_gate(config_path: str, limit: int | None = None) -> None:
    result = audit_forward_gate(config_path, max_rows=limit)
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    run_id = str(uuid4())
    storage.save_forward_gate_audit_run(
        run_id,
        label="forward_gate_audit",
        config_path=str(Path(config_path).resolve()),
        source_decision_count=result.source_decision_count,
        reviewed_count=result.reviewed_count,
        gate_blocked_count=result.gate_blocked_count,
        gate_allowed_count=result.gate_allowed_count,
        risk_blocked_count=result.risk_blocked_count,
        tp_count=result.tp_count,
        sl_count=result.sl_count,
        open_count=result.open_count,
        details=result.details,
    )
    findings = [
        {
            "title": "Forward gate audit summary",
            "summary": (
                f"reviewed={result.reviewed_count}, gate_blocked={result.gate_blocked_count}, "
                f"gate_allowed={result.gate_allowed_count}, risk_blocked={result.risk_blocked_count}, "
                f"tp={result.tp_count}, sl={result.sl_count}, open={result.open_count}."
            ),
            "evidence_score": float(result.reviewed_count),
            "source_refs": [run_id],
        }
    ]
    persisted = persist_analysis_notes(storage, "forward_gate_audit", findings)
    storage.commit()
    storage.close()
    print("Forward gate audit complete")
    print(f"Run ID: {run_id}")
    print(f"Source decisions: {result.source_decision_count}")
    print(f"Reviewed: {result.reviewed_count}")
    print(f"Gate blocked: {result.gate_blocked_count}")
    print(f"Gate allowed: {result.gate_allowed_count}")
    print(f"Risk blocked: {result.risk_blocked_count}")
    print(f"TP: {result.tp_count}")
    print(f"SL: {result.sl_count}")
    print(f"Open/Pending: {result.open_count}")
    print(f"Notes saved: {persisted}")


def run_freeze_profile(config_path: str, output_path: str | None = None) -> None:
    output, digest = freeze_profile(config_path, output_path=output_path)
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    storage.set_state("frozen_config_path", str(output))
    storage.set_state("frozen_config_hash", digest)
    storage.append_event("prelive_check", "info", f"Frozen profile saved to {output}.")
    storage.commit()
    storage.close()
    print("Profile freeze complete")
    print(f"Source: {Path(config_path).resolve()}")
    print(f"Output: {output}")
    print(f"SHA256: {digest}")


def run_prelive_check(config_path: str, freeze_output: str | None = None, skip_mt5: bool = False) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    frozen_config = None
    frozen_hash = None
    if freeze_output is not None:
        frozen_path, frozen_hash = freeze_profile(config_path, freeze_output)
        frozen_config = str(frozen_path)
    report = build_prelive_report(config, storage, mt5_check=not skip_mt5)
    persist_prelive_report(
        storage,
        report,
        config_path=config_path,
        frozen_config=frozen_config,
        frozen_hash=frozen_hash,
    )
    notify_telegram(
        storage,
        config,
        event_key="prelive_check_passed" if report.ready else "prelive_check_failed",
        title=f"{config.paper.get('symbol', config.symbol)} Demo Alert",
        lines=[
            f"Status: Prelive check {'passed' if report.ready else 'failed'}",
            f"Summary: {report.summary}",
            f"Time: {datetime.utcnow().isoformat()}",
        ],
        level="info" if report.ready else "error",
        force=not report.ready,
    )
    storage.commit()
    print("Pre-live check")
    print(f"Config: {Path(config_path).resolve()}")
    if frozen_config:
        print(f"Frozen config: {frozen_config}")
        print(f"Frozen config hash: {frozen_hash}")
    print(report.summary)
    for check in report.checks:
        mark = "OK" if check.ok else ("WARN" if check.severity == "warning" else "FAIL")
        print(f"[{mark}] {check.name}: {check.detail}")
    storage.close()


def run_test_telegram(config_path: str) -> None:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    status = telegram_status(config)
    result = notify_telegram(
        storage,
        config,
        event_key="manual_test",
        title=f"{config.paper.get('symbol', config.symbol)} Demo Alert",
        lines=[
            "Status: Telegram test alert",
            f"Config: {Path(config_path).name}",
            f"Ready: {status.status}",
            f"Time: {datetime.utcnow().isoformat()}",
        ],
        force=True,
    )
    storage.commit()
    storage.close()
    print("Telegram test")
    print(f"Config: {Path(config_path).resolve()}")
    print(f"Enabled: {status.enabled}")
    print(f"Status: {result.status}")
    print(f"Sent: {result.sent}")
    print(f"Detail: {result.detail}")


def run_bootstrap_knowledge(config_path: str, source_db: str, include_decisions: bool = True, decision_limit: int = 50) -> None:
    config = load_config(config_path)
    result = bootstrap_knowledge(
        source_db,
        config.storage.sqlite_path,
        include_decisions=include_decisions,
        decision_limit=decision_limit,
    )
    storage = Storage(config.storage.sqlite_path)
    storage.append_event("prelive_check", "info", f"Bootstrap knowledge complete: {result.summary}")
    storage.commit()
    storage.close()
    print("Bootstrap knowledge complete")
    print(f"Source DB: {result.source_path}")
    print(f"Target DB: {result.target_path}")
    print(f"Journal rows: {result.journal_rows}")
    print(f"Wiki rows: {result.wiki_rows}")
    print(f"Decision rows: {result.decision_rows}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="xauusd_bot")
    parser.add_argument(
        "command",
        choices=[
            "backtest",
            "dashboard",
            "paper",
            "build-dataset",
            "train-meta",
            "walk-forward",
            "backtest-ml",
            "resample",
            "paper-run",
            "paper-status",
            "ops-health",
            "journal-build",
            "wiki-sync",
            "wiki-search",
            "review-backtest",
            "review-runtime",
            "propose-optimization",
            "decision-support-preview",
            "compare-backtest",
            "audit-blocked-decisions",
            "audit-forward-gate",
            "sweep-policy",
            "freeze-profile",
            "prelive-check",
            "bootstrap-knowledge",
            "build-scenarios",
            "backtest-scenarios",
            "compare-scenarios",
            "test-telegram",
        ],
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input")
    parser.add_argument("--output-dir")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--max-loops", type=int)
    parser.add_argument("--query", default="")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--compare-max-bars", type=int)
    parser.add_argument("--train-tail-rows", type=int)
    parser.add_argument("--output")
    parser.add_argument("--skip-mt5", action="store_true")
    parser.add_argument("--source-db")
    parser.add_argument("--no-decisions", action="store_true")
    parser.add_argument("--decision-limit", type=int, default=50)
    parser.add_argument("--scenario-mode")
    parser.add_argument("--dashboard-url")
    args = parser.parse_args(argv)

    if args.command == "backtest":
        run_backtest(args.config)
    elif args.command == "dashboard":
        run_dashboard(args.config)
    elif args.command == "paper":
        raise SystemExit("Paper mode scaffold is present; run backtest first, then enable live candle polling in broker adapter.")
    elif args.command == "build-dataset":
        run_build_dataset(args.config, scenario_mode=args.scenario_mode)
    elif args.command == "train-meta":
        run_train_meta(args.config)
    elif args.command == "walk-forward":
        run_walk_forward_command(args.config)
    elif args.command == "backtest-ml":
        run_backtest_ml(args.config)
    elif args.command == "resample":
        if not args.input:
            raise SystemExit("resample requires --input")
        run_resample(args.input, args.output_dir or "storage/resampled", args.symbol)
    elif args.command == "paper-run":
        run_paper(args.config, once=args.once, max_loops=args.max_loops)
    elif args.command == "paper-status":
        run_paper_status(args.config)
    elif args.command == "ops-health":
        run_ops_health(args.config, dashboard_url=args.dashboard_url)
    elif args.command == "journal-build":
        run_journal_build(args.config)
    elif args.command == "wiki-sync":
        run_wiki_sync(args.config)
    elif args.command == "wiki-search":
        if not args.query:
            raise SystemExit("wiki-search requires --query")
        run_wiki_search(args.config, args.query, args.limit)
    elif args.command == "review-backtest":
        run_review_backtest(args.config)
    elif args.command == "review-runtime":
        run_review_runtime(args.config)
    elif args.command == "propose-optimization":
        run_propose_optimization(args.config)
    elif args.command == "decision-support-preview":
        if not args.query:
            raise SystemExit("decision-support-preview requires --query")
        run_decision_support_preview(args.config, args.query, args.limit)
    elif args.command == "compare-backtest":
        run_compare_backtest(args.config, compare_max_bars=args.compare_max_bars, train_tail_rows=args.train_tail_rows)
    elif args.command == "audit-blocked-decisions":
        run_audit_blocked_decisions(args.config, limit=args.limit)
    elif args.command == "audit-forward-gate":
        run_audit_forward_gate(args.config, limit=args.limit)
    elif args.command == "sweep-policy":
        run_sweep_policy(args.config, compare_max_bars=args.compare_max_bars, train_tail_rows=args.train_tail_rows)
    elif args.command == "freeze-profile":
        run_freeze_profile(args.config, args.output)
    elif args.command == "prelive-check":
        run_prelive_check(args.config, freeze_output=args.output, skip_mt5=args.skip_mt5)
    elif args.command == "bootstrap-knowledge":
        if not args.source_db:
            raise SystemExit("bootstrap-knowledge requires --source-db")
        run_bootstrap_knowledge(
            args.config,
            args.source_db,
            include_decisions=not args.no_decisions,
            decision_limit=args.decision_limit,
        )
    elif args.command == "build-scenarios":
        run_build_scenarios(args.config, args.output_dir)
    elif args.command == "backtest-scenarios":
        run_backtest_scenarios(args.config, scenario_mode=args.scenario_mode)
    elif args.command == "compare-scenarios":
        run_compare_scenarios(args.config, scenario_mode=args.scenario_mode)
    elif args.command == "test-telegram":
        run_test_telegram(args.config)
