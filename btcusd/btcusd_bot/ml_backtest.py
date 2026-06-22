from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

import pandas as pd

from .config import BotConfig
from pathlib import Path
from .data import load_market_data

from .dataset import STRATEGY_IDS
from .journal import retrieve_decision_support_context
from .llm import LlmClient, load_llm_config
from .ml_agent import MetaAgentModel
from .models import AgentDecision, SignalSide, Trade
from .risk import RiskManager, RiskState
from .scenario import assess_market_shock, classify_regime
from .storage import Storage


@dataclass(frozen=True)
class MlBacktestResult:
    trades: int
    closed_trades: int
    final_equity: float
    total_pnl: float


class MlBacktester:
    def __init__(self, config: BotConfig, storage: Storage, model: MetaAgentModel):
        self.config = config
        self.storage = storage
        self.model = model
        self.risk = RiskManager(config.account, config.execution)
        self.llm_client = LlmClient(load_llm_config(config.llm))

    def run(self, reset: bool = True) -> MlBacktestResult:
        if reset:
            self.storage.reset(preserve_knowledge=bool(self.config.llm.get("use_existing_wiki_for_backtest", True)))
        market = load_market_data(self.config.data)
        entry = market[self.config.entry_timeframe]
        if self.config.execution.max_bars:
            entry = entry.tail(self.config.execution.max_bars).reset_index(drop=True)
        prediction_cache = self._load_prediction_cache()

        state = RiskState(
            equity=self.config.account.starting_balance,
            starting_balance=self.config.account.starting_balance,
            peak_equity=self.config.account.starting_balance,
        )
        open_trades: list[Trade] = []
        total_trades = 0
        closed_trades = 0
        stop_atr = float(self.config.ml.get("label_stop_atr", 1.2))
        target_atr = float(self.config.ml.get("label_target_atr", 1.8))

        for i, row in entry.iterrows():
            current_day = row["timestamp"].date()
            if state.current_day != current_day:
                state.current_day = current_day
                state.realized_pnl_today = 0.0
                state.daily_trade_count = 0

            closed = self._close_hit_trades(open_trades, row)
            for trade in closed:
                state.equity += trade.pnl
                state.realized_pnl_today += trade.pnl
                state.peak_equity = max(state.peak_equity or state.equity, state.equity)
                state.consecutive_losses = state.consecutive_losses + 1 if trade.pnl < 0 else 0
                if self.config.execution.max_drawdown_percent is not None and state.peak_equity:
                    drawdown = (state.equity - state.peak_equity) / state.peak_equity * 100.0
                    if drawdown <= -self.config.execution.max_drawdown_percent:
                        state.trading_halted = True
                closed_trades += 1
                self.storage.save_trade(trade)
                self.storage.update_scores_for_trade(trade)
            open_trades = [t for t in open_trades if t.outcome is None]
            state.open_trade_count = len(open_trades)
            self.storage.save_equity(row["timestamp"].to_pydatetime(), state.equity, state.equity - self.config.account.starting_balance)

            prediction = prediction_cache.get(row["timestamp"])
            if prediction is None:
                continue
            side_label, confidence, probabilities, reason, contributors, blockers = prediction
            context_packet = self._decision_support_context(row, side_label, contributors)
            side_label, reason = self._apply_dynamic_entry_gate(side_label, confidence, reason, context_packet, row)
            side = SignalSide.BUY if side_label == "buy" else SignalSide.SELL if side_label == "sell" else SignalSide.NONE
            if side == SignalSide.BUY:
                stop = float(row["close"] - stop_atr * row["atr14"])
                target = float(row["close"] + target_atr * row["atr14"])
            elif side == SignalSide.SELL:
                stop = float(row["close"] + stop_atr * row["atr14"])
                target = float(row["close"] - target_atr * row["atr14"])
            else:
                stop = target = None
            decision = AgentDecision(
                row["timestamp"].to_pydatetime(),
                self.config.symbol,
                side,
                confidence,
                float(row["close"]) if side != SignalSide.NONE else None,
                stop,
                target,
                f"{reason} probabilities={probabilities} decision_support_warning={context_packet['warning_score']:.2f} decision_support_supportive={context_packet.get('supportive_score', 0.0):.2f} decision_support={context_packet['summary']}",
                contributors,
                blockers,
            )
            self.storage.save_decision(decision)
            allowed, size, risk_amount, risk_reason = self.risk.size_trade(
                decision,
                state,
                int(row["spread"]),
                warning_score=float(context_packet["warning_score"]),
            )
            if not allowed:
                continue
            entry_price = self._apply_entry_cost(float(decision.entry_price), decision.side, row)
            trade = Trade(
                trade_id=str(uuid4()),
                symbol=self.config.symbol,
                side=decision.side,
                entry_time=row["timestamp"].to_pydatetime(),
                entry_price=entry_price,
                stop_loss=float(decision.stop_loss),
                take_profit=float(decision.take_profit),
                size=size,
                risk_amount=risk_amount,
                confidence=decision.confidence,
                strategy_ids=decision.contributing_strategy_ids or ["ml_meta_agent"],
                reason=f"{decision.reason} {risk_reason}",
            )
            open_trades.append(trade)
            total_trades += 1
            state.daily_trade_count += 1
            state.open_trade_count = len(open_trades)
            self.storage.save_trade(trade)

        last_ts = entry.iloc[-1]["timestamp"].to_pydatetime()
        for trade in open_trades:
            last_close = float(entry.iloc[-1]["close"])
            trade.exit_time = last_ts
            trade.exit_price = last_close
            trade.outcome = "open_end"
            trade.pnl = self._pnl(trade, last_close)
            state.equity += trade.pnl
            self.storage.save_trade(trade)
        self.storage.commit()
        return MlBacktestResult(total_trades, closed_trades, state.equity, state.equity - self.config.account.starting_balance)

    def _decision_support_context(self, row: pd.Series, side_label: str, contributors: list[str]) -> dict:
        session = self._session_for_hour(row["timestamp"].to_pydatetime().hour)
        query = " ".join(
            [
                self.config.symbol,
                side_label,
                session,
                " ".join(contributors[:4]),
            ]
        ).strip()
        try:
            return retrieve_decision_support_context(
                self.storage,
                query,
                strategy_ids=contributors,
                session=session,
                limit=int(self.config.llm.get("retrieval_top_k", 5)),
                llm_client=self.llm_client,
            )
        except Exception:
            return {"query": query, "matches": [], "summary": "Decision support unavailable.", "warning_score": 0.0, "supportive_score": 0.0}

    def _apply_dynamic_entry_gate(self, side_label: str, confidence: float, reason: str, context_packet: dict, row: pd.Series) -> tuple[str, str]:
        if side_label not in {"buy", "sell"}:
            return side_label, reason
        policy = dict(self.config.llm.get("decision_support_policy", {}))
        if not policy.get("enabled", True):
            return side_label, reason
        session = self._session_for_hour(row["timestamp"].to_pydatetime().hour)
        shock = assess_market_shock(row)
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

    def _slippage_price(self, row: pd.Series) -> float:
        atr = float(row["atr14"]) if not pd.isna(row["atr14"]) else 0.0
        return float(self.config.execution.fixed_slippage) + float(self.config.execution.atr_slippage_multiplier) * atr

    def _spread_price(self, row: pd.Series) -> float:
        spread = float(row["spread"]) if "spread" in row and not pd.isna(row["spread"]) else 0.0
        if spread <= 0:
            return float(self.config.execution.default_spread_price)
        # MT5 point value differs by broker; this conservative conversion treats 100 points as 1.00 price unit.
        return spread / 100.0

    def _transaction_cost(self, trade: Trade, row: pd.Series) -> float:
        spread_cost = self._spread_price(row) * float(self.config.execution.spread_cost_multiplier) * trade.size
        commission = float(self.config.execution.commission_per_unit) * trade.size
        return spread_cost + commission

    def _apply_entry_cost(self, price: float, side: SignalSide, row: pd.Series) -> float:
        slippage = self._slippage_price(row)
        return price + slippage if side == SignalSide.BUY else price - slippage

    def _load_prediction_cache(self) -> dict[pd.Timestamp, tuple[str, float, dict[str, float], str, list[str], list[str]]]:
        dataset_path = Path(self.config.ml.get("dataset_path", "storage/ml_dataset_btcusd.csv"))
        if not dataset_path.is_absolute():
            dataset_path = Path.cwd() / dataset_path
        if not dataset_path.exists():
            return {}
        dataset = pd.read_csv(dataset_path)
        dataset["timestamp"] = pd.to_datetime(dataset["timestamp"])
        start_timestamp = self.config.ml.get("_backtest_start_timestamp")
        if start_timestamp:
            dataset = dataset[dataset["timestamp"] >= pd.to_datetime(start_timestamp)].reset_index(drop=True)
        x = dataset.reindex(columns=self.model.features, fill_value=0.0)
        probabilities = self.model.model.predict_proba(x)
        cache: dict[pd.Timestamp, tuple[str, float, dict[str, float], str, list[str], list[str]]] = {}
        for idx, row in dataset.iterrows():
            proba_by_class = {
                label: float(probabilities[idx][i])
                for i, label in enumerate(self.model.model.classes_)
            }
            buy_p = proba_by_class.get("buy", 0.0)
            sell_p = proba_by_class.get("sell", 0.0)
            skip_p = proba_by_class.get("skip", 0.0)
            side = "buy" if buy_p >= sell_p else "sell"
            confidence = max(buy_p, sell_p)
            expected_r = confidence * 1.5 - (1.0 - confidence)
            if skip_p >= confidence or confidence < self.model.probability_threshold or expected_r < self.model.min_expected_r:
                side = "skip"
                reason = f"ML skipped: confidence={confidence:.3f}, skip={skip_p:.3f}, expected_r={expected_r:.3f}."
            else:
                reason = f"ML selected {side}: confidence={confidence:.3f}, skip={skip_p:.3f}, expected_r={expected_r:.3f}."
            contributors = [
                strategy_id
                for strategy_id in STRATEGY_IDS
                if row.get(f"{strategy_id}_side", 0.0) in {1.0, -1.0}
            ]
            blockers = [
                strategy_id
                for strategy_id in STRATEGY_IDS
                if row.get(f"{strategy_id}_side", 0.0) == 2.0
            ]
            cache[row["timestamp"]] = (side, confidence, proba_by_class, reason, contributors, blockers)
        return cache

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

    def _apply_exit_cost(self, price: float, side: SignalSide, row: pd.Series) -> float:
        slippage = self._slippage_price(row)
        return price - slippage if side == SignalSide.BUY else price + slippage

    @staticmethod
    def _session_for_hour(hour: int) -> str:
        if 0 <= hour < 7:
            return "asia"
        if 7 <= hour < 13:
            return "london"
        if 13 <= hour < 21:
            return "new_york"
        return "after_hours"

    @staticmethod
    def _pnl(trade: Trade, exit_price: float) -> float:
        if trade.side == SignalSide.BUY:
            return (exit_price - trade.entry_price) * trade.size
        return (trade.entry_price - exit_price) * trade.size

