from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .models import AgentDecision, SignalSide, StrategySignal, Trade


class Storage:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS strategy_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                strategy_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                side TEXT NOT NULL,
                confidence REAL NOT NULL,
                entry_price REAL,
                stop_loss REAL,
                take_profit REAL,
                reason TEXT NOT NULL,
                features_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agent_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                confidence REAL NOT NULL,
                entry_price REAL,
                stop_loss REAL,
                take_profit REAL,
                reason TEXT NOT NULL,
                contributors_json TEXT NOT NULL,
                blocked_by_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                size REAL NOT NULL,
                risk_amount REAL NOT NULL,
                confidence REAL NOT NULL,
                strategy_ids_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                exit_time TEXT,
                exit_price REAL,
                outcome TEXT,
                pnl REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS strategy_scores (
                strategy_id TEXT PRIMARY KEY,
                score INTEGER NOT NULL DEFAULT 0,
                tp_count INTEGER NOT NULL DEFAULT 0,
                sl_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS equity_curve (
                timestamp TEXT PRIMARY KEY,
                equity REAL NOT NULL,
                realized_pnl REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runtime_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS daemon_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                component TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS trade_journal (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                outcome TEXT,
                pnl REAL NOT NULL,
                confidence REAL NOT NULL,
                strategy_ids_json TEXT NOT NULL,
                contributors_json TEXT NOT NULL,
                blockers_json TEXT NOT NULL,
                session TEXT NOT NULL,
                holding_minutes REAL,
                setup_tags_json TEXT NOT NULL,
                market_regime_tags_json TEXT NOT NULL,
                entry_reason TEXT NOT NULL,
                exit_reason TEXT NOT NULL,
                review_summary TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS wiki_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                note_type TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                source_refs_json TEXT NOT NULL,
                evidence_score REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS ab_compare_runs (
                run_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                config_path TEXT NOT NULL,
                dataset_path TEXT NOT NULL,
                model_path TEXT NOT NULL,
                test_start TEXT NOT NULL,
                compare_max_bars INTEGER,
                train_tail_rows INTEGER,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS ab_compare_metrics (
                run_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                PRIMARY KEY (run_id, variant, metric_name),
                FOREIGN KEY (run_id) REFERENCES ab_compare_runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS blocked_decision_audit_runs (
                run_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                config_path TEXT NOT NULL,
                max_rows INTEGER,
                source_decision_count INTEGER NOT NULL,
                audited_count INTEGER NOT NULL,
                tp_count INTEGER NOT NULL,
                sl_count INTEGER NOT NULL,
                open_end_count INTEGER NOT NULL,
                total_pnl REAL NOT NULL,
                avg_pnl REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS blocked_decision_audit_details (
                run_id TEXT NOT NULL,
                decision_timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                confidence REAL NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                outcome TEXT NOT NULL,
                exit_time TEXT,
                exit_price REAL,
                pnl REAL NOT NULL,
                warning_score REAL,
                supportive_score REAL,
                strategy_ids_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                PRIMARY KEY (run_id, decision_timestamp, symbol),
                FOREIGN KEY (run_id) REFERENCES blocked_decision_audit_runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS policy_sweep_runs (
                run_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                config_path TEXT NOT NULL,
                compare_max_bars INTEGER,
                train_tail_rows INTEGER,
                candidate_count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS policy_sweep_results (
                run_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                rank_score REAL NOT NULL,
                total_pnl REAL NOT NULL,
                max_drawdown REAL NOT NULL,
                win_rate REAL NOT NULL,
                gate_blocked REAL NOT NULL,
                blocked_tp REAL NOT NULL,
                blocked_sl REAL NOT NULL,
                blocked_open_end REAL NOT NULL,
                blocked_total_pnl REAL NOT NULL,
                policy_json TEXT NOT NULL,
                PRIMARY KEY (run_id, candidate_id),
                FOREIGN KEY (run_id) REFERENCES policy_sweep_runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS scenario_runs (
                run_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                config_path TEXT NOT NULL,
                dataset_path TEXT NOT NULL,
                model_path TEXT NOT NULL,
                scenario_mode TEXT NOT NULL,
                variant TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS scenario_metrics (
                run_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                scenario_family TEXT NOT NULL,
                overlay_type TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                PRIMARY KEY (run_id, variant, scenario_family, overlay_type, data_origin, metric_name),
                FOREIGN KEY (run_id) REFERENCES scenario_runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS training_provenance_runs (
                run_id TEXT PRIMARY KEY,
                config_path TEXT NOT NULL,
                dataset_path TEXT NOT NULL,
                scenario_mode TEXT NOT NULL,
                total_rows REAL NOT NULL,
                real_rows REAL NOT NULL,
                scenario_rows REAL NOT NULL,
                scenario_share REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS forward_gate_audit_runs (
                run_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                config_path TEXT NOT NULL,
                source_decision_count INTEGER NOT NULL,
                reviewed_count INTEGER NOT NULL,
                gate_blocked_count INTEGER NOT NULL,
                gate_allowed_count INTEGER NOT NULL,
                risk_blocked_count INTEGER NOT NULL,
                tp_count INTEGER NOT NULL,
                sl_count INTEGER NOT NULL,
                open_count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS forward_gate_audit_details (
                run_id TEXT NOT NULL,
                decision_timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                side TEXT NOT NULL,
                confidence REAL NOT NULL,
                regime TEXT,
                shock_delta REAL,
                shock_tags TEXT,
                warning_score REAL,
                supportive_score REAL,
                min_conf REAL,
                min_expected_r REAL,
                outcome TEXT,
                pnl REAL,
                reason TEXT NOT NULL,
                PRIMARY KEY (run_id, decision_timestamp, symbol),
                FOREIGN KEY (run_id) REFERENCES forward_gate_audit_runs(run_id)
            );
            """
        )
        self.conn.commit()

    def reset(self, preserve_knowledge: bool = False) -> None:
        script = """
            DELETE FROM strategy_signals;
            DELETE FROM agent_decisions;
            DELETE FROM trades;
            DELETE FROM strategy_scores;
            DELETE FROM equity_curve;
            DELETE FROM runtime_state;
            DELETE FROM daemon_events;
        """
        if not preserve_knowledge:
            script += """
            DELETE FROM trade_journal;
            DELETE FROM wiki_notes;
            DELETE FROM ab_compare_metrics;
            DELETE FROM ab_compare_runs;
            DELETE FROM blocked_decision_audit_details;
            DELETE FROM blocked_decision_audit_runs;
            DELETE FROM policy_sweep_results;
            DELETE FROM policy_sweep_runs;
            DELETE FROM scenario_metrics;
            DELETE FROM scenario_runs;
            DELETE FROM training_provenance_runs;
            DELETE FROM forward_gate_audit_details;
            DELETE FROM forward_gate_audit_runs;
            """
        self.conn.executescript(script)
        self.conn.commit()

    def save_signal(self, signal: StrategySignal) -> None:
        self.conn.execute(
            """
            INSERT INTO strategy_signals
            (timestamp, strategy_id, symbol, timeframe, side, confidence, entry_price, stop_loss, take_profit, reason, features_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                signal.timestamp.isoformat(),
                signal.strategy_id,
                signal.symbol,
                signal.timeframe,
                signal.side.value,
                signal.confidence,
                signal.entry_price,
                signal.stop_loss,
                signal.take_profit,
                signal.reason,
                json.dumps(signal.features, default=str),
            ),
        )

    def save_decision(self, decision: AgentDecision) -> None:
        self.conn.execute(
            """
            INSERT INTO agent_decisions
            (timestamp, symbol, side, confidence, entry_price, stop_loss, take_profit, reason, contributors_json, blocked_by_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.timestamp.isoformat(),
                decision.symbol,
                decision.side.value,
                decision.confidence,
                decision.entry_price,
                decision.stop_loss,
                decision.take_profit,
                decision.reason,
                json.dumps(decision.contributing_strategy_ids),
                json.dumps(decision.blocked_by),
            ),
        )

    def save_trade(self, trade: Trade) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO trades
            (trade_id, symbol, side, entry_time, entry_price, stop_loss, take_profit, size, risk_amount, confidence,
             strategy_ids_json, reason, exit_time, exit_price, outcome, pnl)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.symbol,
                trade.side.value,
                trade.entry_time.isoformat(),
                trade.entry_price,
                trade.stop_loss,
                trade.take_profit,
                trade.size,
                trade.risk_amount,
                trade.confidence,
                json.dumps(trade.strategy_ids),
                trade.reason,
                trade.exit_time.isoformat() if trade.exit_time else None,
                trade.exit_price,
                trade.outcome,
                trade.pnl,
            ),
        )

    def update_scores_for_trade(self, trade: Trade) -> None:
        if trade.outcome not in {"tp", "sl"}:
            return
        delta = 1 if trade.outcome == "tp" else -1
        for strategy_id in trade.strategy_ids:
            if strategy_id == "news_risk_filter":
                continue
            self.conn.execute(
                """
                INSERT INTO strategy_scores (strategy_id, score, tp_count, sl_count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(strategy_id) DO UPDATE SET
                    score = score + excluded.score,
                    tp_count = tp_count + excluded.tp_count,
                    sl_count = sl_count + excluded.sl_count
                """,
                (strategy_id, delta, 1 if delta == 1 else 0, 1 if delta == -1 else 0),
            )

    def save_equity(self, timestamp, equity: float, realized_pnl: float) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO equity_curve (timestamp, equity, realized_pnl) VALUES (?, ?, ?)",
            (timestamp.isoformat(), equity, realized_pnl),
        )

    def get_strategy_scores(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT strategy_id, score FROM strategy_scores").fetchall()
        return {row["strategy_id"]: int(row["score"]) for row in rows}

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def set_state(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO runtime_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def get_state(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM runtime_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def append_event(self, component: str, level: str, message: str) -> None:
        self.conn.execute(
            "INSERT INTO daemon_events (component, level, message) VALUES (?, ?, ?)",
            (component, level, message),
        )

    def save_journal_record(self, record: dict) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO trade_journal
            (trade_id, symbol, side, entry_time, exit_time, outcome, pnl, confidence, strategy_ids_json,
             contributors_json, blockers_json, session, holding_minutes, setup_tags_json, market_regime_tags_json,
             entry_reason, exit_reason, review_summary, evidence_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (
                record["trade_id"],
                record["symbol"],
                record["side"],
                record["entry_time"],
                record.get("exit_time"),
                record.get("outcome"),
                record["pnl"],
                record["confidence"],
                json.dumps(record.get("strategy_ids", [])),
                json.dumps(record.get("contributors", [])),
                json.dumps(record.get("blockers", [])),
                record["session"],
                record.get("holding_minutes"),
                json.dumps(record.get("setup_tags", [])),
                json.dumps(record.get("market_regime_tags", [])),
                record["entry_reason"],
                record["exit_reason"],
                record["review_summary"],
                json.dumps(record.get("evidence", {}), default=str),
            ),
        )

    def replace_wiki_notes(self, note_type: str, notes: list[dict]) -> None:
        self.conn.execute("DELETE FROM wiki_notes WHERE note_type = ?", (note_type,))
        for note in notes:
            self.conn.execute(
                """
                INSERT INTO wiki_notes
                (note_type, title, content, tags_json, source_refs_json, evidence_score)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    note["note_type"],
                    note["title"],
                    note["content"],
                    json.dumps(note.get("tags", [])),
                    json.dumps(note.get("source_refs", [])),
                    float(note.get("evidence_score", 0.0)),
                ),
            )

    def save_ab_compare_run(
        self,
        run_id: str,
        *,
        label: str,
        config_path: str,
        dataset_path: str,
        model_path: str,
        test_start: str,
        compare_max_bars: int | None,
        train_tail_rows: int | None,
        metrics_by_variant: dict[str, dict[str, float]],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO ab_compare_runs
            (run_id, label, config_path, dataset_path, model_path, test_start, compare_max_bars, train_tail_rows)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, label, config_path, dataset_path, model_path, test_start, compare_max_bars, train_tail_rows),
        )
        self.conn.execute("DELETE FROM ab_compare_metrics WHERE run_id = ?", (run_id,))
        for variant, metrics in metrics_by_variant.items():
            for metric_name, metric_value in metrics.items():
                self.conn.execute(
                    """
                    INSERT INTO ab_compare_metrics (run_id, variant, metric_name, metric_value)
                    VALUES (?, ?, ?, ?)
                    """,
                    (run_id, variant, metric_name, float(metric_value)),
                )

    def save_blocked_decision_audit_run(
        self,
        run_id: str,
        *,
        label: str,
        config_path: str,
        max_rows: int | None,
        source_decision_count: int,
        audited_count: int,
        tp_count: int,
        sl_count: int,
        open_end_count: int,
        total_pnl: float,
        avg_pnl: float,
        details: list[dict],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO blocked_decision_audit_runs
            (run_id, label, config_path, max_rows, source_decision_count, audited_count, tp_count, sl_count, open_end_count, total_pnl, avg_pnl)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, label, config_path, max_rows, source_decision_count, audited_count, tp_count, sl_count, open_end_count, total_pnl, avg_pnl),
        )
        self.conn.execute("DELETE FROM blocked_decision_audit_details WHERE run_id = ?", (run_id,))
        for item in details:
            self.conn.execute(
                """
                INSERT INTO blocked_decision_audit_details
                (run_id, decision_timestamp, symbol, side, confidence, entry_price, stop_loss, take_profit, outcome, exit_time, exit_price, pnl, warning_score, supportive_score, strategy_ids_json, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    item["decision_timestamp"],
                    item["symbol"],
                    item["side"],
                    float(item["confidence"]),
                    float(item["entry_price"]),
                    float(item["stop_loss"]),
                    float(item["take_profit"]),
                    item["outcome"],
                    item.get("exit_time"),
                    item.get("exit_price"),
                    float(item["pnl"]),
                    item.get("warning_score"),
                    item.get("supportive_score"),
                    json.dumps(item.get("strategy_ids", [])),
                    item["reason"],
                ),
            )

    def save_policy_sweep_run(
        self,
        run_id: str,
        *,
        label: str,
        config_path: str,
        compare_max_bars: int | None,
        train_tail_rows: int | None,
        candidate_count: int,
        results: list[dict],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO policy_sweep_runs
            (run_id, label, config_path, compare_max_bars, train_tail_rows, candidate_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, label, config_path, compare_max_bars, train_tail_rows, candidate_count),
        )
        self.conn.execute("DELETE FROM policy_sweep_results WHERE run_id = ?", (run_id,))
        for item in results:
            self.conn.execute(
                """
                INSERT INTO policy_sweep_results
                (run_id, candidate_id, rank_score, total_pnl, max_drawdown, win_rate, gate_blocked, blocked_tp, blocked_sl, blocked_open_end, blocked_total_pnl, policy_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    item["candidate_id"],
                    float(item["rank_score"]),
                    float(item["total_pnl"]),
                    float(item["max_drawdown"]),
                    float(item["win_rate"]),
                    float(item["gate_blocked"]),
                    float(item["blocked_tp"]),
                    float(item["blocked_sl"]),
                    float(item["blocked_open_end"]),
                    float(item["blocked_total_pnl"]),
                    json.dumps(item["policy"], default=str),
                ),
            )

    def save_scenario_run(
        self,
        run_id: str,
        *,
        label: str,
        config_path: str,
        dataset_path: str,
        model_path: str,
        scenario_mode: str,
        variant: str,
        total_rows: int,
        metrics: list[dict],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO scenario_runs
            (run_id, label, config_path, dataset_path, model_path, scenario_mode, variant, total_rows)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, label, config_path, dataset_path, model_path, scenario_mode, variant, total_rows),
        )
        self.conn.execute("DELETE FROM scenario_metrics WHERE run_id = ?", (run_id,))
        for item in metrics:
            for metric_name in ["rows", "actionable_rows", "win_rate", "total_r", "expectancy_r", "avg_confidence", "skip_rate"]:
                if metric_name not in item:
                    continue
                self.conn.execute(
                    """
                    INSERT INTO scenario_metrics
                    (run_id, variant, scenario_family, overlay_type, data_origin, metric_name, metric_value)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        item["variant"],
                        item["scenario_family"],
                        item["overlay_type"],
                        item["data_origin"],
                        metric_name,
                        float(item[metric_name]),
                    ),
                )

    def save_training_provenance_run(
        self,
        run_id: str,
        *,
        config_path: str,
        dataset_path: str,
        scenario_mode: str,
        summary: dict[str, float],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO training_provenance_runs
            (run_id, config_path, dataset_path, scenario_mode, total_rows, real_rows, scenario_rows, scenario_share)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                config_path,
                dataset_path,
                scenario_mode,
                float(summary.get("total_rows", 0.0)),
                float(summary.get("real_rows", 0.0)),
                float(summary.get("scenario_rows", 0.0)),
                float(summary.get("scenario_share", 0.0)),
            ),
        )

    def save_forward_gate_audit_run(
        self,
        run_id: str,
        *,
        label: str,
        config_path: str,
        source_decision_count: int,
        reviewed_count: int,
        gate_blocked_count: int,
        gate_allowed_count: int,
        risk_blocked_count: int,
        tp_count: int,
        sl_count: int,
        open_count: int,
        details: list[dict],
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO forward_gate_audit_runs
            (run_id, label, config_path, source_decision_count, reviewed_count, gate_blocked_count, gate_allowed_count, risk_blocked_count, tp_count, sl_count, open_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                label,
                config_path,
                source_decision_count,
                reviewed_count,
                gate_blocked_count,
                gate_allowed_count,
                risk_blocked_count,
                tp_count,
                sl_count,
                open_count,
            ),
        )
        self.conn.execute("DELETE FROM forward_gate_audit_details WHERE run_id = ?", (run_id,))
        seen_keys: dict[tuple[str, str], int] = {}
        for item in details:
            base_timestamp = str(item["decision_timestamp"])
            symbol = str(item["symbol"])
            key = (base_timestamp, symbol)
            seen_keys[key] = seen_keys.get(key, 0) + 1
            decision_timestamp = base_timestamp if seen_keys[key] == 1 else f"{base_timestamp}#{seen_keys[key]}"
            self.conn.execute(
                """
                INSERT INTO forward_gate_audit_details
                (run_id, decision_timestamp, symbol, action, side, confidence, regime, shock_delta, shock_tags, warning_score, supportive_score, min_conf, min_expected_r, outcome, pnl, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    decision_timestamp,
                    symbol,
                    item["action"],
                    item["side"],
                    float(item["confidence"]),
                    item.get("regime"),
                    item.get("shock_delta"),
                    item.get("shock_tags"),
                    item.get("warning_score"),
                    item.get("supportive_score"),
                    item.get("min_conf"),
                    item.get("min_expected_r"),
                    item.get("outcome"),
                    item.get("pnl"),
                    item["reason"],
                ),
            )

    def load_open_trades(self) -> list[Trade]:
        rows = self.conn.execute("SELECT * FROM trades WHERE outcome IS NULL ORDER BY entry_time").fetchall()
        trades: list[Trade] = []
        for row in rows:
            trades.append(
                Trade(
                    trade_id=row["trade_id"],
                    symbol=row["symbol"],
                    side=SignalSide(row["side"]),
                    entry_time=datetime.fromisoformat(row["entry_time"]),
                    entry_price=float(row["entry_price"]),
                    stop_loss=float(row["stop_loss"]),
                    take_profit=float(row["take_profit"]),
                    size=float(row["size"]),
                    risk_amount=float(row["risk_amount"]),
                    confidence=float(row["confidence"]),
                    strategy_ids=json.loads(row["strategy_ids_json"]),
                    reason=row["reason"],
                    exit_time=datetime.fromisoformat(row["exit_time"]) if row["exit_time"] else None,
                    exit_price=float(row["exit_price"]) if row["exit_price"] is not None else None,
                    outcome=row["outcome"],
                    pnl=float(row["pnl"]),
                )
            )
        return trades

