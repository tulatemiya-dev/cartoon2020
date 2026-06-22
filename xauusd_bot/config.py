from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AccountConfig:
    starting_balance: float
    risk_percent: float
    max_daily_loss_percent: float
    max_open_trades: int


@dataclass(frozen=True)
class ExecutionConfig:
    min_agent_confidence: float
    min_stop_distance: float
    max_spread_points: int
    max_bars: int | None = None
    commission_per_unit: float = 0.0
    fixed_slippage: float = 0.0
    atr_slippage_multiplier: float = 0.0
    spread_cost_multiplier: float = 0.0
    default_spread_price: float = 0.0
    max_position_size: float | None = None
    max_notional: float | None = None
    max_daily_trades: int | None = None
    max_consecutive_losses: int | None = None
    max_drawdown_percent: float | None = None
    fixed_reference_equity: float | None = None
    decision_support_risk: dict[str, Any] | None = None


@dataclass(frozen=True)
class StorageConfig:
    sqlite_path: Path


@dataclass(frozen=True)
class BotConfig:
    symbol: str
    entry_timeframe: str
    context_timeframes: list[str]
    mode: str
    data: dict[str, Path]
    storage: StorageConfig
    account: AccountConfig
    execution: ExecutionConfig
    strategies: dict[str, bool]
    ml: dict[str, Any]
    paper: dict[str, Any]
    llm: dict[str, Any]
    notifications: dict[str, Any] | None = None


def load_config(path: str | Path) -> BotConfig:
    config_path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base = config_path.parent

    data = {tf: (base / p).resolve() for tf, p in raw.get("data", {}).items()}
    storage = StorageConfig(sqlite_path=(base / raw["storage"]["sqlite_path"]).resolve())
    account = AccountConfig(**raw["account"])
    execution_raw = dict(raw["execution"])
    execution_fields = set(ExecutionConfig.__dataclass_fields__.keys())
    execution = ExecutionConfig(**{k: v for k, v in execution_raw.items() if k in execution_fields})

    return BotConfig(
        symbol=raw.get("symbol", "XAUUSD"),
        entry_timeframe=raw.get("entry_timeframe", "M5"),
        context_timeframes=list(raw.get("context_timeframes", [])),
        mode=raw.get("mode", "backtest"),
        data=data,
        storage=storage,
        account=account,
        execution=execution,
        strategies=dict(raw.get("strategies", {})),
        ml=dict(raw.get("ml", {})),
        paper=dict(raw.get("paper", {})),
        llm=dict(raw.get("llm", {})),
        notifications=dict(raw.get("notifications", {})),
    )
