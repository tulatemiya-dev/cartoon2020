from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from shutil import copy2
import sqlite3

from .config import BotConfig
from .journal import retrieve_decision_support_context
from .llm import LlmClient, load_llm_config
from .ml_agent import load_model
from .mt5_adapter import Mt5Adapter
from .storage import Storage


@dataclass(frozen=True)
class ReadinessCheck:
    name: str
    ok: bool
    detail: str
    severity: str = "error"


@dataclass(frozen=True)
class PreliveReport:
    ready: bool
    go_live_ready: bool
    checks: list[ReadinessCheck]
    summary: str


@dataclass(frozen=True)
class BootstrapResult:
    source_path: str
    target_path: str
    journal_rows: int
    wiki_rows: int
    decision_rows: int
    summary: str


def freeze_profile(config_path: str | Path, output_path: str | Path | None = None) -> tuple[Path, str]:
    source = Path(config_path)
    if output_path is None:
        frozen_dir = Path.cwd() / "storage" / "frozen_configs"
        frozen_dir.mkdir(parents=True, exist_ok=True)
        output = frozen_dir / f"{source.stem}.tomorrow.yaml"
    else:
        output = Path(output_path)
        if not output.is_absolute():
            output = Path.cwd() / output
        output.parent.mkdir(parents=True, exist_ok=True)
    copy2(source, output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return output, digest


def bootstrap_knowledge(
    source_db: str | Path,
    target_db: str | Path,
    *,
    include_decisions: bool = True,
    decision_limit: int = 50,
) -> BootstrapResult:
    source_path = Path(source_db)
    target_path = Path(target_db)
    source = sqlite3.connect(source_path)
    source.row_factory = sqlite3.Row
    target = sqlite3.connect(target_path)
    target.row_factory = sqlite3.Row
    try:
        source_journal = source.execute("SELECT * FROM trade_journal ORDER BY updated_at DESC").fetchall()
        target.execute("DELETE FROM trade_journal")
        for row in source_journal:
            target.execute(
                """
                INSERT OR REPLACE INTO trade_journal
                (trade_id, symbol, side, entry_time, exit_time, outcome, pnl, confidence, strategy_ids_json,
                 contributors_json, blockers_json, session, holding_minutes, setup_tags_json, market_regime_tags_json,
                 entry_reason, exit_reason, review_summary, evidence_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tuple(row),
            )

        source_wiki = source.execute("SELECT note_type, title, content, tags_json, source_refs_json, evidence_score FROM wiki_notes ORDER BY id").fetchall()
        target.execute("DELETE FROM wiki_notes")
        for row in source_wiki:
            target.execute(
                """
                INSERT INTO wiki_notes
                (note_type, title, content, tags_json, source_refs_json, evidence_score)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                tuple(row),
            )

        decision_rows = 0
        if include_decisions:
            source_decisions = source.execute(
                """
                SELECT timestamp, symbol, side, confidence, entry_price, stop_loss, take_profit, reason, contributors_json, blocked_by_json
                FROM agent_decisions
                WHERE side IN ('buy', 'sell', 'none')
                  AND TRIM(reason) <> ''
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (int(decision_limit),),
            ).fetchall()
            for row in reversed(source_decisions):
                target.execute(
                    """
                    INSERT INTO agent_decisions
                    (timestamp, symbol, side, confidence, entry_price, stop_loss, take_profit, reason, contributors_json, blocked_by_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    tuple(row),
                )
            decision_rows = len(source_decisions)

        target.commit()
    finally:
        source.close()
        target.close()

    summary = (
        f"journal_rows={len(source_journal)} wiki_rows={len(source_wiki)} decision_rows={decision_rows} "
        f"source={source_path} target={target_path}"
    )
    return BootstrapResult(
        source_path=str(source_path),
        target_path=str(target_path),
        journal_rows=len(source_journal),
        wiki_rows=len(source_wiki),
        decision_rows=decision_rows,
        summary=summary,
    )


def build_prelive_report(config: BotConfig, storage: Storage, *, mt5_check: bool = True) -> PreliveReport:
    checks: list[ReadinessCheck] = []
    go_live_cfg = dict(config.paper.get("go_live", {}))
    required_timeframes = list(go_live_cfg.get("require_timeframes", [config.entry_timeframe] + list(config.context_timeframes)))
    required_decisions = int(go_live_cfg.get("require_paper_observation_decisions", 3))
    min_journal_records = int(go_live_cfg.get("require_journal_records_min", 1))
    min_wiki_notes = int(go_live_cfg.get("require_wiki_notes_min", 1))
    fail_on_trading_halted = bool(go_live_cfg.get("fail_on_trading_halted", True))

    symbol = config.paper.get("symbol", config.symbol)
    checks.append(
        ReadinessCheck(
            "paper_enabled",
            bool(config.paper.get("enabled", False)),
            f"paper.enabled={config.paper.get('enabled', False)} symbol={symbol}",
        )
    )
    checks.append(
        ReadinessCheck(
            "symbol_consistency",
            symbol == config.symbol,
            f"config.symbol={config.symbol} paper.symbol={symbol}",
            severity="warning",
        )
    )

    enabled_strategies = [strategy_id for strategy_id, enabled in config.strategies.items() if enabled]
    checks.append(
        ReadinessCheck(
            "strategies_active",
            bool(enabled_strategies),
            f"active={enabled_strategies}",
        )
    )

    model_path = Path(config.ml.get("model_path", ""))
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    model_exists = model_path.exists()
    model_detail = f"model_path={model_path}"
    if model_exists:
        try:
            model = load_model(model_path)
            model_detail += (
                f" threshold={model.probability_threshold:.3f}"
                f" min_expected_r={model.min_expected_r:.3f}"
                f" features={len(model.features)}"
            )
            model_ok = True
        except Exception as exc:
            model_ok = False
            model_detail += f" load_failed={exc}"
    else:
        model_ok = False
        model_detail += " missing"
    checks.append(ReadinessCheck("model_ready", model_ok, model_detail))

    llm_enabled = bool(config.llm.get("enabled", False))
    checks.append(
        ReadinessCheck(
            "decision_support_enabled",
            True,
            f"llm.enabled={llm_enabled} rerank_enabled={config.llm.get('rerank_enabled', False)}",
            severity="info",
        )
    )

    journal_count = int(storage.conn.execute("SELECT COUNT(*) FROM trade_journal").fetchone()[0])
    wiki_count = int(storage.conn.execute("SELECT COUNT(*) FROM wiki_notes").fetchone()[0])
    checks.append(ReadinessCheck("journal_ready", journal_count >= min_journal_records, f"records={journal_count} required>={min_journal_records}"))
    checks.append(ReadinessCheck("wiki_ready", wiki_count >= min_wiki_notes, f"records={wiki_count} required>={min_wiki_notes}"))

    query = f"{symbol} buy london breakout fibonacci"
    try:
        llm_client = LlmClient(load_llm_config(config.llm))
        context = retrieve_decision_support_context(storage, query, limit=int(config.llm.get("retrieval_top_k", 5)), llm_client=llm_client)
        retrieval_ok = isinstance(context, dict) and "summary" in context
        detail = (
            f"warning={float(context.get('warning_score', 0.0)):.2f} "
            f"support={float(context.get('supportive_score', 0.0)):.2f} "
            f"matches={len(context.get('matches', []))}"
        )
    except Exception as exc:
        retrieval_ok = False
        detail = f"retrieval_failed={exc}"
    checks.append(ReadinessCheck("decision_support_retrieval", retrieval_ok, detail, severity="warning"))

    recent_decisions = storage.conn.execute("SELECT COUNT(*) FROM agent_decisions").fetchone()[0]
    malformed_decisions = storage.conn.execute(
        """
        SELECT COUNT(*)
        FROM agent_decisions
        WHERE TRIM(reason) = ''
           OR (side IN ('buy', 'sell') AND (entry_price IS NULL OR stop_loss IS NULL OR take_profit IS NULL))
        """
    ).fetchone()[0]
    checks.append(
        ReadinessCheck(
            "paper_observation_window",
            int(recent_decisions) >= required_decisions,
            f"decisions={recent_decisions} required>={required_decisions}",
            severity="warning",
        )
    )
    checks.append(
        ReadinessCheck(
            "decision_integrity",
            int(malformed_decisions) == 0,
            f"malformed={malformed_decisions}",
        )
    )

    halted = storage.get_state("trading_halted") == "1"
    checks.append(
        ReadinessCheck(
            "risk_halt_state",
            not halted or not fail_on_trading_halted,
            f"trading_halted={halted}",
        )
    )

    if mt5_check:
        mt5_cfg = dict(config.paper.get("mt5", {}))
        login = mt5_cfg.get("login")
        adapter = Mt5Adapter(
            terminal_path=mt5_cfg.get("terminal_path") or None,
            login=int(login) if login else None,
            password=mt5_cfg.get("password") or None,
            server=mt5_cfg.get("server") or None,
        )
        ok, message = adapter.connect()
        checks.append(ReadinessCheck("mt5_connect", ok, message))
        if ok:
            try:
                resolved_symbol = adapter.resolve_symbol(symbol)
                checks.append(ReadinessCheck("mt5_symbol", True, f"resolved={resolved_symbol}"))
                for timeframe in required_timeframes:
                    frame = adapter.fetch_rates(resolved_symbol, timeframe, bars=10)
                    checks.append(
                        ReadinessCheck(
                            f"tf_{timeframe}",
                            not frame.empty and len(frame) >= 2,
                            f"bars={len(frame)} last={frame.iloc[-1]['timestamp'] if not frame.empty else 'none'}",
                        )
                    )
            except Exception as exc:
                checks.append(ReadinessCheck("mt5_data", False, str(exc)))
            finally:
                adapter.shutdown()

    hard_failures = [check for check in checks if check.severity == "error" and not check.ok]
    warnings = [check for check in checks if check.severity == "warning" and not check.ok]
    ready = not hard_failures
    go_live_ready = ready and not warnings
    summary = (
        f"ready={ready} go_live_ready={go_live_ready} "
        f"errors={len(hard_failures)} warnings={len(warnings)}"
    )
    return PreliveReport(ready=ready, go_live_ready=go_live_ready, checks=checks, summary=summary)


def persist_prelive_report(storage: Storage, report: PreliveReport, *, config_path: str, frozen_config: str | None = None, frozen_hash: str | None = None) -> None:
    storage.set_state("prelive_checked_at", datetime.utcnow().isoformat())
    storage.set_state("prelive_config_path", str(Path(config_path).resolve()))
    storage.set_state("prelive_summary", report.summary)
    storage.set_state("prelive_ready", "1" if report.ready else "0")
    storage.set_state("go_live_ready", "1" if report.go_live_ready else "0")
    for check in report.checks:
        if check.name == "mt5_connect":
            status = "mt5_connected" if check.ok else ("mt5_ipc_timeout" if "ipc timeout" in check.detail.lower() else "mt5_connect_failed")
            storage.set_state("mt5_connect_status", status)
            storage.set_state("mt5_last_connect_message", check.detail)
            storage.set_state("mt5_last_connect_attempt_at", datetime.utcnow().isoformat())
            if check.ok:
                storage.set_state("mt5_last_connect_ok_at", datetime.utcnow().isoformat())
        elif check.name == "mt5_symbol" and check.ok and "resolved=" in check.detail:
            resolved_symbol = check.detail.split("resolved=", 1)[1].strip()
            storage.set_state("mt5_last_symbol", resolved_symbol)
            storage.set_state("mt5_last_symbol_resolved_at", datetime.utcnow().isoformat())
    if frozen_config:
        storage.set_state("frozen_config_path", frozen_config)
    if frozen_hash:
        storage.set_state("frozen_config_hash", frozen_hash)
    for check in report.checks:
        level = "info" if check.ok else ("warning" if check.severity == "warning" else "error")
        storage.append_event("prelive_check", level, f"{check.name}: {check.detail}")

