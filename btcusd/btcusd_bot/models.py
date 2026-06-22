from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class SignalSide(str, Enum):
    BUY = "buy"
    SELL = "sell"
    NONE = "none"
    BLOCK = "block"


@dataclass(frozen=True)
class StrategySignal:
    strategy_id: str
    symbol: str
    timeframe: str
    timestamp: datetime
    side: SignalSide
    confidence: float
    entry_price: float | None
    stop_loss: float | None
    take_profit: float | None
    reason: str
    features: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentDecision:
    timestamp: datetime
    symbol: str
    side: SignalSide
    confidence: float
    entry_price: float | None
    stop_loss: float | None
    take_profit: float | None
    reason: str
    contributing_strategy_ids: list[str]
    blocked_by: list[str] = field(default_factory=list)


@dataclass
class Trade:
    trade_id: str
    symbol: str
    side: SignalSide
    entry_time: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    size: float
    risk_amount: float
    confidence: float
    strategy_ids: list[str]
    reason: str
    exit_time: datetime | None = None
    exit_price: float | None = None
    outcome: str | None = None
    pnl: float = 0.0

