from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

import pandas as pd

from .agent import CentralAgent
from .config import BotConfig
from .data import latest_context_row, load_market_data
from .models import SignalSide, Trade
from .risk import RiskManager, RiskState
from .storage import Storage
from .strategies import build_strategies


@dataclass(frozen=True)
class BacktestResult:
    trades: int
    closed_trades: int
    final_equity: float
    total_pnl: float


class Backtester:
    def __init__(self, config: BotConfig, storage: Storage):
        self.config = config
        self.storage = storage
        self.agent = CentralAgent(config.execution.min_agent_confidence)
        self.risk = RiskManager(config.account, config.execution)
        self.strategies = build_strategies(config.strategies)

    def run(self, reset: bool = True) -> BacktestResult:
        if reset:
            self.storage.reset()
        market = load_market_data(self.config.data)
        entry = market[self.config.entry_timeframe]
        if self.config.execution.max_bars:
            entry = entry.tail(self.config.execution.max_bars).reset_index(drop=True)

        state = RiskState(equity=self.config.account.starting_balance)
        open_trades: list[Trade] = []
        total_trades = 0
        closed_trades = 0

        for i, row in entry.iterrows():
            current_day = row["timestamp"].date()
            if state.current_day != current_day:
                state.current_day = current_day
                state.realized_pnl_today = 0.0

            closed = self._close_hit_trades(open_trades, row)
            for trade in closed:
                state.equity += trade.pnl
                state.realized_pnl_today += trade.pnl
                closed_trades += 1
                self.storage.save_trade(trade)
                self.storage.update_scores_for_trade(trade)
            open_trades = [t for t in open_trades if t.outcome is None]
            state.open_trade_count = len(open_trades)
            self.storage.save_equity(row["timestamp"].to_pydatetime(), state.equity, state.equity - self.config.account.starting_balance)

            if i < 220:
                continue

            history = entry.iloc[: i + 1]
            context = {
                tf: latest_context_row(df, row["timestamp"])
                for tf, df in market.items()
                if tf != self.config.entry_timeframe
            }
            signals = [
                strategy.evaluate(row, history, context, self.config.symbol, self.config.entry_timeframe)
                for strategy in self.strategies
            ]
            for signal in signals:
                self.storage.save_signal(signal)

            decision = self.agent.decide(self.config.symbol, signals, self.storage.get_strategy_scores())
            self.storage.save_decision(decision)
            allowed, size, risk_amount, risk_reason = self.risk.size_trade(decision, state, int(row["spread"]))
            if not allowed:
                continue

            trade = Trade(
                trade_id=str(uuid4()),
                symbol=self.config.symbol,
                side=decision.side,
                entry_time=row["timestamp"].to_pydatetime(),
                entry_price=float(decision.entry_price),
                stop_loss=float(decision.stop_loss),
                take_profit=float(decision.take_profit),
                size=size,
                risk_amount=risk_amount,
                confidence=decision.confidence,
                strategy_ids=decision.contributing_strategy_ids,
                reason=f"{decision.reason} {risk_reason}",
            )
            open_trades.append(trade)
            total_trades += 1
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
        return BacktestResult(total_trades, closed_trades, state.equity, state.equity - self.config.account.starting_balance)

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
            trade.exit_price = float(exit_price)
            trade.outcome = outcome
            trade.pnl = self._pnl(trade, float(exit_price))
            closed.append(trade)
        return closed

    @staticmethod
    def _pnl(trade: Trade, exit_price: float) -> float:
        if trade.side == SignalSide.BUY:
            return (exit_price - trade.entry_price) * trade.size
        return (trade.entry_price - exit_price) * trade.size

