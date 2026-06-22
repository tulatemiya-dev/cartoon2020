from __future__ import annotations

import time
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .config import BotConfig
from .dataset import STRATEGY_IDS, _base_features, _signal_features
from .journal import retrieve_decision_support_context
from .llm import LlmClient, load_llm_config
from .ml_agent import MetaAgentModel, load_model
from .models import AgentDecision, SignalSide, Trade
from .mt5_adapter import Mt5Adapter
from .notifier import notify_telegram
from .risk import RiskManager, RiskState
from .scenario import assess_market_shock, classify_regime
from .storage import Storage
from .strategies import build_strategies


@dataclass
class PaperRunResult:
    processed_candles: int
    opened_trades: int
    closed_trades: int
    status: str


class PaperTrader:
    def __init__(self, config: BotConfig, storage: Storage, model: MetaAgentModel | None = None):
        self.config = config
        self.storage = storage
        self.model = model or load_model(config.ml["model_path"])
        self.risk = RiskManager(config.account, config.execution)
        self.strategies = build_strategies(config.strategies)
        paper_cfg = config.paper
        mt5_cfg = dict(paper_cfg.get("mt5", {}))
        login = mt5_cfg.get("login")
        self.adapter = Mt5Adapter(
            terminal_path=mt5_cfg.get("terminal_path") or None,
            login=int(login) if login else None,
            password=mt5_cfg.get("password") or None,
            server=mt5_cfg.get("server") or None,
        )
        self.symbol = paper_cfg.get("symbol", config.symbol)
        self.resolved_symbol: str | None = None
        self.entry_timeframe = paper_cfg.get("entry_timeframe", config.entry_timeframe)
        self.context_timeframes = list(paper_cfg.get("context_timeframes", config.context_timeframes))
        self.poll_seconds = int(paper_cfg.get("poll_seconds", 10))
        self.warmup_bars = int(paper_cfg.get("warmup_bars", 300))
        self.context_bars = int(paper_cfg.get("context_bars", 500))
        self.llm_client = LlmClient(load_llm_config(config.llm))

    def run(self, once: bool = False, max_loops: int | None = None) -> PaperRunResult:
        ok, message = self.adapter.connect()
        self._record_mt5_connection(ok, message)
        self.storage.append_event("paper_runtime", "info" if ok else "error", message)
        self._notify(
            "mt5_connected" if ok else "mt5_connect_failed",
            "XAUUSD-VIP Demo Alert",
            [f"Status: {message}", f"Time: {datetime.utcnow().isoformat()}"],
            level="info" if ok else "error",
            force=not ok,
        )
        if not ok:
            self.storage.commit()
            return PaperRunResult(0, 0, 0, message)
        self.resolved_symbol = self.adapter.resolve_symbol(self.symbol)
        self._sync_runtime_symbol()
        self.storage.append_event("paper_runtime", "info", f"Using MT5 symbol {self.resolved_symbol}.")
        self._notify(
            "mt5_symbol_resolved",
            "XAUUSD-VIP Demo Alert",
            [f"Status: MT5 symbol resolved", f"Symbol: {self.resolved_symbol}", f"Time: {datetime.utcnow().isoformat()}"],
        )

        try:
            return self._run_loop(once=once, max_loops=max_loops)
        finally:
            self.adapter.shutdown()
            self.storage.close()

    def _run_loop(self, once: bool, max_loops: int | None) -> PaperRunResult:
        processed_candles = 0
        opened_trades = 0
        closed_trades = 0
        state = self._load_risk_state()
        open_trades = self.storage.load_open_trades()
        state.open_trade_count = len(open_trades)
        loops = 0

        while True:
            loops += 1
            market = self.adapter.fetch_market_data(self.resolved_symbol or self.symbol, [self.entry_timeframe] + self.context_timeframes, max(self.warmup_bars, self.context_bars))
            entry_df = market[self.entry_timeframe]
            if len(entry_df) < 2:
                self.storage.append_event("paper_runtime", "warning", "Not enough entry candles from MT5.")
                self.storage.commit()
                if once:
                    return PaperRunResult(processed_candles, opened_trades, closed_trades, "Not enough candles.")
                time.sleep(self.poll_seconds)
                continue

            latest_closed = entry_df.iloc[-2]
            latest_ts = latest_closed["timestamp"].to_pydatetime()
            last_processed_raw = self.storage.get_state("last_processed_timestamp")
            last_processed = pd.to_datetime(last_processed_raw).to_pydatetime() if last_processed_raw else None

            newly_closed = self._close_hit_trades(open_trades, latest_closed)
            for trade in newly_closed:
                state.equity += trade.pnl
                state.realized_pnl_today += trade.pnl
                state.peak_equity = max(state.peak_equity or state.equity, state.equity)
                state.consecutive_losses = state.consecutive_losses + 1 if trade.pnl < 0 else 0
                if self.config.execution.max_drawdown_percent is not None and state.peak_equity:
                    drawdown = (state.equity - state.peak_equity) / state.peak_equity * 100.0
                    if drawdown <= -self.config.execution.max_drawdown_percent:
                        state.trading_halted = True
                        self._notify(
                            "trading_halted",
                            f"{self.symbol} Demo Alert",
                            [f"Status: Trading halted", f"Drawdown: {drawdown:.2f}%", f"Time: {latest_ts.isoformat()}"],
                            level="error",
                            force=True,
                        )
                self.storage.save_trade(trade)
                self.storage.update_scores_for_trade(trade)
                self._notify_trade_closed(trade)
                closed_trades += 1
            open_trades = [t for t in open_trades if t.outcome is None]
            state.open_trade_count = len(open_trades)
            self.storage.save_equity(latest_ts, state.equity, state.equity - self.config.account.starting_balance)

            if last_processed is not None and latest_ts <= last_processed:
                self.storage.commit()
                if once:
                    return PaperRunResult(
                        processed_candles,
                        opened_trades,
                        closed_trades,
                        f"No new candle. latest_closed={latest_ts.isoformat()} last_processed={last_processed.isoformat()}",
                    )
                if max_loops is not None and loops >= max_loops:
                    return PaperRunResult(processed_candles, opened_trades, closed_trades, "Max loops reached.")
                time.sleep(self.poll_seconds)
                continue

            current_day = latest_ts.date()
            if state.current_day != current_day:
                state.current_day = current_day
                state.realized_pnl_today = 0.0
                state.daily_trade_count = 0

            history = entry_df.iloc[:-1].reset_index(drop=True)
            row = history.iloc[-1]
            context = {
                tf: market[tf][market[tf]["timestamp"] <= row["timestamp"]].iloc[-1] if not market[tf][market[tf]["timestamp"] <= row["timestamp"]].empty else None
                for tf in self.context_timeframes
            }
            signals = [s.evaluate(row, history, context, self.symbol, self.entry_timeframe) for s in self.strategies]
            for signal in signals:
                self.storage.save_signal(signal)
            feature_row = _base_features(row, context)
            feature_row.update(_signal_features(signals))
            side_label, confidence, probabilities, reason = self.model.predict_decision(pd.Series(feature_row))
            context_packet = self._decision_support_context(row, signals, side_label)
            side_label, reason = self._apply_dynamic_entry_gate(side_label, confidence, reason, context_packet, row, feature_row)
            side = SignalSide.BUY if side_label == "buy" else SignalSide.SELL if side_label == "sell" else SignalSide.NONE
            stop_atr = float(self.config.ml.get("label_stop_atr", 1.2))
            target_atr = float(self.config.ml.get("label_target_atr", 1.8))
            if side == SignalSide.BUY:
                stop = float(row["close"] - stop_atr * row["atr14"])
                target = float(row["close"] + target_atr * row["atr14"])
            elif side == SignalSide.SELL:
                stop = float(row["close"] + stop_atr * row["atr14"])
                target = float(row["close"] - target_atr * row["atr14"])
            else:
                stop = None
                target = None
            contributors = [s.strategy_id for s in signals if s.side in {SignalSide.BUY, SignalSide.SELL}] or ["ml_meta_agent"]
            blockers = [s.strategy_id for s in signals if s.side == SignalSide.BLOCK]
            decision = AgentDecision(
                row["timestamp"].to_pydatetime(),
                self.symbol,
                side,
                confidence,
                float(row["close"]) if side != SignalSide.NONE else None,
                stop,
                target,
                f"{reason} probabilities={probabilities} decision_support_warning={context_packet['warning_score']:.2f} decision_support={context_packet['summary']}",
                contributors,
                blockers,
            )
            self.storage.save_decision(decision)
            if context_packet["matches"]:
                self.storage.append_event(
                    "decision_support",
                    "info",
                    f"warning_score={context_packet['warning_score']:.2f} supportive_score={context_packet.get('supportive_score', 0.0):.2f} summary={context_packet['summary']}",
                )
            spread_value = int(row["spread"]) if not pd.isna(row["spread"]) else 0
            allowed, size, risk_amount, risk_reason = self.risk.size_trade(
                decision,
                state,
                spread_value,
                warning_score=float(context_packet["warning_score"]),
            )
            if allowed:
                entry_price = self._apply_entry_cost(float(decision.entry_price), decision.side, row)
                trade = Trade(
                    trade_id=str(uuid4()),
                    symbol=self.symbol,
                    side=decision.side,
                    entry_time=row["timestamp"].to_pydatetime(),
                    entry_price=entry_price,
                    stop_loss=float(decision.stop_loss),
                    take_profit=float(decision.take_profit),
                    size=size,
                    risk_amount=risk_amount,
                    confidence=decision.confidence,
                    strategy_ids=decision.contributing_strategy_ids,
                    reason=f"{decision.reason} {risk_reason}",
                )
                open_trades.append(trade)
                state.open_trade_count = len(open_trades)
                state.daily_trade_count += 1
                self.storage.save_trade(trade)
                opened_trades += 1
                self.storage.append_event("paper_runtime", "info", f"Opened {trade.side.value} trade at {trade.entry_price:.2f}.")
                self._notify_trade_opened(trade)
            else:
                self.storage.append_event("paper_runtime", "info", f"Skipped trade: {risk_reason}")
                self._notify_risk_skip(risk_reason)

            self.storage.set_state("last_processed_timestamp", latest_ts.isoformat())
            self._persist_risk_state(state)
            self.storage.commit()
            processed_candles += 1

            if once:
                return PaperRunResult(processed_candles, opened_trades, closed_trades, "Processed one candle.")
            if max_loops is not None and loops >= max_loops:
                return PaperRunResult(processed_candles, opened_trades, closed_trades, "Max loops reached.")
            time.sleep(self.poll_seconds)

    def _decision_support_context(self, row: pd.Series, signals: list, side_label: str) -> dict:
        active_strategies = [signal.strategy_id for signal in signals if signal.side in {SignalSide.BUY, SignalSide.SELL}]
        session = self._session_for_hour(row["timestamp"].to_pydatetime().hour)
        query = " ".join(
            [
                self.symbol,
                side_label,
                session,
                " ".join(active_strategies[:4]),
                " ".join(str(signal.reason) for signal in signals[:3]),
            ]
        ).strip()
        try:
            return retrieve_decision_support_context(
                self.storage,
                query,
                strategy_ids=active_strategies,
                session=session,
                limit=int(self.config.llm.get("retrieval_top_k", 5)),
                llm_client=self.llm_client,
            )
        except Exception as exc:
            self.storage.append_event("decision_support", "warning", f"Context retrieval failed: {exc}")
            return {"query": query, "matches": [], "summary": "Decision support unavailable.", "warning_score": 0.0, "supportive_score": 0.0}

    def _apply_dynamic_entry_gate(self, side_label: str, confidence: float, reason: str, context_packet: dict, row: pd.Series, feature_row: dict | None = None) -> tuple[str, str]:
        if side_label not in {"buy", "sell"}:
            return side_label, reason
        policy = dict(self.config.llm.get("decision_support_policy", {}))
        if not policy.get("enabled", True):
            return side_label, reason
        session = self._session_for_hour(row["timestamp"].to_pydatetime().hour)
        shock = assess_market_shock(feature_row or row)
        regime = shock.regime
        warning_score = float(context_packet.get("warning_score", 0.0)) + shock.warning_delta
        supportive_score = float(context_packet.get("supportive_score", 0.0))
        session_adjustments = dict(policy.get("session_threshold_adjustments", {}))
        session_adjustment = float(session_adjustments.get(session, 0.0))
        regime_adjustments = dict(policy.get("regime_threshold_adjustments", {}))
        regime_adjustment = float(regime_adjustments.get(regime, 0.0))
        regime_expected_r_adjustments = dict(policy.get("regime_expected_r_adjustments", {}))
        regime_expected_r_adjustment = float(regime_expected_r_adjustments.get(regime, 0.0))
        warning_multiplier = float(policy.get("warning_threshold_multiplier", 0.10))
        support_multiplier = float(policy.get("supportive_threshold_credit", 0.05))
        expected_r_penalty = float(policy.get("warning_expected_r_penalty", 0.10))
        min_expected_r_floor = float(policy.get("min_expected_r_floor", self.model.min_expected_r))

        dynamic_threshold = max(
            self.config.execution.min_agent_confidence,
            self.model.probability_threshold + session_adjustment + regime_adjustment + warning_score * warning_multiplier - supportive_score * support_multiplier,
        )
        dynamic_threshold = min(0.95, max(0.0, dynamic_threshold))
        expected_r = confidence * 1.5 - (1.0 - confidence)
        dynamic_expected_r = max(min_expected_r_floor, self.model.min_expected_r + regime_expected_r_adjustment + warning_score * expected_r_penalty)

        gate_reason = (
            f" gate[session={session} regime={regime} shock={shock.warning_delta:.2f} shock_tags={','.join(shock.tags) or 'none'} warning={warning_score:.2f} support={supportive_score:.2f} "
            f"min_conf={dynamic_threshold:.3f} min_expected_r={dynamic_expected_r:.3f}]"
        )
        if confidence < dynamic_threshold or expected_r < dynamic_expected_r:
            return "skip", reason + " Decision-support gate blocked entry." + gate_reason
        return side_label, reason + gate_reason

    def _load_risk_state(self) -> RiskState:
        current_day_raw = self.storage.get_state("current_day")
        state = RiskState(
            equity=float(self.storage.get_state("equity") or self.config.account.starting_balance),
            starting_balance=self.config.account.starting_balance,
            realized_pnl_today=float(self.storage.get_state("realized_pnl_today") or 0.0),
            current_day=datetime.fromisoformat(current_day_raw).date() if current_day_raw else None,
            daily_trade_count=int(self.storage.get_state("daily_trade_count") or 0),
            consecutive_losses=int(self.storage.get_state("consecutive_losses") or 0),
            peak_equity=float(self.storage.get_state("peak_equity") or self.config.account.starting_balance),
            trading_halted=(self.storage.get_state("trading_halted") == "1"),
        )
        return state

    def _sync_runtime_symbol(self) -> None:
        current_symbol = self.storage.get_state("paper_symbol")
        resolved = self.resolved_symbol or self.symbol
        if current_symbol and current_symbol != resolved:
            self.storage.append_event(
                "paper_runtime",
                "info",
                f"Symbol changed from {current_symbol} to {resolved}; resetting last processed state.",
            )
            self.storage.set_state("last_processed_timestamp", "")
            self.storage.set_state("daily_trade_count", "0")
            self.storage.set_state("realized_pnl_today", "0.0")
            self.storage.set_state("consecutive_losses", "0")
        self.storage.set_state("paper_symbol", resolved)
        self.storage.set_state("mt5_last_symbol", resolved)
        self.storage.set_state("mt5_last_symbol_resolved_at", datetime.utcnow().isoformat())

    def _persist_risk_state(self, state: RiskState) -> None:
        self.storage.set_state("equity", f"{state.equity}")
        self.storage.set_state("realized_pnl_today", f"{state.realized_pnl_today}")
        self.storage.set_state("daily_trade_count", f"{state.daily_trade_count}")
        self.storage.set_state("consecutive_losses", f"{state.consecutive_losses}")
        self.storage.set_state("peak_equity", f"{state.peak_equity or state.equity}")
        self.storage.set_state("trading_halted", "1" if state.trading_halted else "0")
        if state.current_day:
            self.storage.set_state("current_day", state.current_day.isoformat())

    def _record_mt5_connection(self, ok: bool, message: str) -> None:
        timestamp = datetime.utcnow().isoformat()
        status = "mt5_connected"
        if not ok and "ipc timeout" in message.lower():
            status = "mt5_ipc_timeout"
        elif not ok:
            status = "mt5_connect_failed"
        elif "after retry" in message.lower():
            status = "mt5_retry_recovered"
        self.storage.set_state("mt5_connect_status", status)
        self.storage.set_state("mt5_last_connect_message", message)
        self.storage.set_state("mt5_last_connect_attempt_at", timestamp)
        if ok:
            self.storage.set_state("mt5_last_connect_ok_at", timestamp)

    def _notify(self, event_key: str, title: str, lines: list[str], level: str = "info", force: bool = False) -> None:
        notify_telegram(
            self.storage,
            self.config,
            event_key=event_key,
            title=title,
            lines=lines,
            level=level,
            force=force,
        )

    def _notify_trade_opened(self, trade: Trade) -> None:
        self._notify(
            f"trade_opened_{trade.trade_id}",
            f"{trade.symbol} Paper Trade Opened",
            [
                f"Side: {trade.side.value.upper()}",
                f"Entry: {trade.entry_price:.2f}",
                f"SL: {trade.stop_loss:.2f}",
                f"TP: {trade.take_profit:.2f}",
                f"Confidence: {trade.confidence:.2f}",
                f"Strategies: {', '.join(trade.strategy_ids)}",
            ],
            force=True,
        )

    def _notify_trade_closed(self, trade: Trade) -> None:
        outcome = str(trade.outcome or "unknown").upper()
        score_delta = "+1" if trade.outcome == "tp" else "-1" if trade.outcome == "sl" else "0"
        self._notify(
            f"trade_closed_{trade.trade_id}_{trade.outcome or 'unknown'}",
            f"{trade.symbol} Paper Trade Closed",
            [
                f"Outcome: {outcome}",
                f"PnL: {trade.pnl:+.2f}",
                f"Score updated: {score_delta}",
            ],
            force=True,
        )

    def _notify_risk_skip(self, risk_reason: str) -> None:
        important = ["spread", "daily", "drawdown", "halt", "confidence", "warning score", "max open", "consecutive"]
        if not any(token in risk_reason.lower() for token in important):
            return
        event_key = "risk_skip_" + re.sub(r"[^a-z0-9]+", "_", risk_reason.lower()).strip("_")[:48]
        self._notify(
            event_key,
            f"{self.symbol} Trade Skipped",
            [f"Reason: {risk_reason}"],
            level="warning",
        )

    @staticmethod
    def _session_for_hour(hour: int) -> str:
        if 0 <= hour < 7:
            return "asia"
        if 7 <= hour < 13:
            return "london"
        if 13 <= hour < 21:
            return "new_york"
        return "after_hours"

    def _slippage_price(self, row: pd.Series) -> float:
        atr = float(row["atr14"]) if not pd.isna(row["atr14"]) else 0.0
        return float(self.config.execution.fixed_slippage) + float(self.config.execution.atr_slippage_multiplier) * atr

    def _spread_price(self, row: pd.Series) -> float:
        spread = float(row["spread"]) if not pd.isna(row["spread"]) else 0.0
        if spread <= 0:
            return float(self.config.execution.default_spread_price)
        return spread / 100.0

    def _transaction_cost(self, trade: Trade, row: pd.Series) -> float:
        spread_cost = self._spread_price(row) * float(self.config.execution.spread_cost_multiplier) * trade.size
        commission = float(self.config.execution.commission_per_unit) * trade.size
        return spread_cost + commission

    def _apply_entry_cost(self, price: float, side: SignalSide, row: pd.Series) -> float:
        slippage = self._slippage_price(row)
        return price + slippage if side == SignalSide.BUY else price - slippage

    def _apply_exit_cost(self, price: float, side: SignalSide, row: pd.Series) -> float:
        slippage = self._slippage_price(row)
        return price - slippage if side == SignalSide.BUY else price + slippage

    def _close_hit_trades(self, open_trades: list[Trade], row: pd.Series) -> list[Trade]:
        closed: list[Trade] = []
        timestamp = row["timestamp"].to_pydatetime()
        high = float(row["high"])
        low = float(row["low"])
        for trade in open_trades:
            if trade.outcome is not None:
                continue
            if trade.side == SignalSide.BUY:
                hit_sl = low <= trade.stop_loss
                hit_tp = high >= trade.take_profit
                if hit_sl:
                    exit_price, outcome = trade.stop_loss, "sl"
                elif hit_tp:
                    exit_price, outcome = trade.take_profit, "tp"
                else:
                    continue
            else:
                hit_sl = high >= trade.stop_loss
                hit_tp = low <= trade.take_profit
                if hit_sl:
                    exit_price, outcome = trade.stop_loss, "sl"
                elif hit_tp:
                    exit_price, outcome = trade.take_profit, "tp"
                else:
                    continue
            trade.exit_time = timestamp
            exit_price = self._apply_exit_cost(float(exit_price), trade.side, row)
            trade.exit_price = float(exit_price)
            trade.outcome = outcome
            trade.pnl = self._pnl(trade, float(exit_price)) - self._transaction_cost(trade, row)
            closed.append(trade)
        return closed

    @staticmethod
    def _pnl(trade: Trade, exit_price: float) -> float:
        if trade.side == SignalSide.BUY:
            return (exit_price - trade.entry_price) * trade.size
        return (trade.entry_price - exit_price) * trade.size
