from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .config import AccountConfig, ExecutionConfig
from .models import AgentDecision, SignalSide


@dataclass
class RiskState:
    equity: float
    starting_balance: float | None = None
    realized_pnl_today: float = 0.0
    current_day: date | None = None
    open_trade_count: int = 0
    daily_trade_count: int = 0
    consecutive_losses: int = 0
    peak_equity: float | None = None
    trading_halted: bool = False


class RiskManager:
    def __init__(self, account: AccountConfig, execution: ExecutionConfig):
        self.account = account
        self.execution = execution

    def size_trade(self, decision: AgentDecision, state: RiskState, spread: int, warning_score: float = 0.0) -> tuple[bool, float, float, str]:
        if decision.side not in {SignalSide.BUY, SignalSide.SELL}:
            return False, 0.0, 0.0, "No trade decision."
        risk_cfg = getattr(self.execution, "decision_support_risk", None)
        if isinstance(risk_cfg, dict):
            block_threshold = float(risk_cfg.get("block_warning_score", 1.01))
            if warning_score >= block_threshold:
                return False, 0.0, 0.0, f"Decision-support warning score too high ({warning_score:.2f})."
        if state.trading_halted:
            return False, 0.0, 0.0, "Trading halted by risk guard."
        if spread > self.execution.max_spread_points:
            return False, 0.0, 0.0, "Spread exceeds configured limit."
        if state.open_trade_count >= self.account.max_open_trades:
            return False, 0.0, 0.0, "Maximum open trades reached."
        if self.execution.max_daily_trades is not None and state.daily_trade_count >= self.execution.max_daily_trades:
            return False, 0.0, 0.0, "Maximum daily trades reached."
        if self.execution.max_consecutive_losses is not None and state.consecutive_losses >= self.execution.max_consecutive_losses:
            return False, 0.0, 0.0, "Maximum consecutive losses reached."
        if self.execution.max_drawdown_percent is not None and state.peak_equity:
            drawdown = (state.equity - state.peak_equity) / state.peak_equity * 100.0
            if drawdown <= -self.execution.max_drawdown_percent:
                return False, 0.0, 0.0, "Maximum drawdown reached."

        if decision.entry_price is None or decision.stop_loss is None:
            return False, 0.0, 0.0, "Missing entry or stop loss."
        stop_distance = abs(decision.entry_price - decision.stop_loss)
        if stop_distance < self.execution.min_stop_distance:
            return False, 0.0, 0.0, "Stop distance below minimum."

        base_equity = self.execution.fixed_reference_equity or state.equity
        if self.account.max_daily_loss_percent > 0:
            max_daily_loss = base_equity * self.account.max_daily_loss_percent / 100.0
            if state.realized_pnl_today <= -max_daily_loss:
                return False, 0.0, 0.0, "Daily loss limit reached."

        risk_amount = base_equity * self.account.risk_percent / 100.0
        if isinstance(risk_cfg, dict):
            scale_start = float(risk_cfg.get("size_scale_start", 0.5))
            min_scale = float(risk_cfg.get("min_size_scale", 0.4))
            if warning_score > scale_start:
                scale = max(min_scale, 1.0 - warning_score)
                risk_amount *= scale
        size = risk_amount / stop_distance
        if self.execution.max_notional is not None and decision.entry_price:
            size = min(size, self.execution.max_notional / decision.entry_price)
        if self.execution.max_position_size is not None:
            size = min(size, self.execution.max_position_size)
        if size <= 0:
            return False, 0.0, 0.0, "Position size capped to zero."
        risk_amount = size * stop_distance
        return True, size, risk_amount, "Risk checks passed."
