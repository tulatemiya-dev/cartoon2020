from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .data import add_indicators

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover
    mt5 = None


TIMEFRAME_MAP = {
    "M1": "TIMEFRAME_M1",
    "M5": "TIMEFRAME_M5",
    "M15": "TIMEFRAME_M15",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H4": "TIMEFRAME_H4",
    "D1": "TIMEFRAME_D1",
    "W1": "TIMEFRAME_W1",
    "MN1": "TIMEFRAME_MN1",
}


@dataclass
class Mt5Adapter:
    terminal_path: str | None = None
    login: int | None = None
    password: str | None = None
    server: str | None = None

    def connect(self) -> tuple[bool, str]:
        if mt5 is None:
            return False, "MetaTrader5 package is not installed."
        initialize_kwargs: dict[str, Any] = {}
        if self.terminal_path:
            initialize_kwargs["path"] = self.terminal_path
        retry_delays = [0.0, 2.0, 5.0, 10.0]
        last_message = "MT5 connection failed."
        for attempt, delay in enumerate(retry_delays, start=1):
            if delay > 0:
                time.sleep(delay)
            if not mt5.initialize(**initialize_kwargs):
                error = mt5.last_error()
                last_message = self._format_retry_message("initialize", error, attempt, len(retry_delays))
                if attempt < len(retry_delays):
                    mt5.shutdown()
                continue
            if self.login and self.password and self.server:
                if not mt5.login(self.login, password=self.password, server=self.server):
                    error = mt5.last_error()
                    last_message = self._format_retry_message("login", error, attempt, len(retry_delays))
                    mt5.shutdown()
                    continue
            if attempt == 1:
                return True, "MT5 connected."
            return True, f"MT5 connected after retry {attempt}/{len(retry_delays)}."
        return False, last_message

    def shutdown(self) -> None:
        if mt5 is not None:
            mt5.shutdown()

    def fetch_market_data(self, symbol: str, timeframes: list[str], bars: int) -> dict[str, pd.DataFrame]:
        resolved_symbol = self.resolve_symbol(symbol)
        market: dict[str, pd.DataFrame] = {}
        for timeframe in timeframes:
            market[timeframe] = self.fetch_rates(resolved_symbol, timeframe, bars)
        return market

    def fetch_rates(self, symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
        if mt5 is None:
            raise RuntimeError("MetaTrader5 package is not installed.")
        timeframe_attr = TIMEFRAME_MAP.get(timeframe)
        if timeframe_attr is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        rates = mt5.copy_rates_from_pos(symbol, getattr(mt5, timeframe_attr), 0, bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 returned no rates for {symbol} {timeframe}: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None)
        if "tick_volume" not in df.columns:
            df["tick_volume"] = 0
        if "real_volume" in df.columns and "volume" not in df.columns:
            df["volume"] = df["real_volume"]
        elif "volume" not in df.columns:
            df["volume"] = df["tick_volume"]
        if "spread" not in df.columns:
            df["spread"] = 0
        keep = ["timestamp", "open", "high", "low", "close", "tick_volume", "volume", "spread"]
        df = df[keep].sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        return add_indicators(df)

    def resolve_symbol(self, symbol: str) -> str:
        if mt5 is None:
            raise RuntimeError("MetaTrader5 package is not installed.")
        candidates = [symbol]
        symbols = mt5.symbols_get()
        if not symbols:
            raise RuntimeError(f"MT5 returned no symbols while resolving {symbol}: {mt5.last_error()}")
        names = [s.name for s in symbols]
        if symbol in names:
            info = mt5.symbol_info(symbol)
            if info and not info.visible:
                mt5.symbol_select(symbol, True)
            return symbol
        normalized = symbol.upper()
        derived = [name for name in names if name.upper() == normalized or name.upper().startswith(normalized + ".") or name.upper().startswith(normalized + "-")]
        candidates.extend(derived)
        for candidate in candidates:
            info = mt5.symbol_info(candidate)
            if info is None:
                continue
            if not info.visible:
                mt5.symbol_select(candidate, True)
            rates = mt5.copy_rates_from_pos(candidate, getattr(mt5, TIMEFRAME_MAP["M5"]), 0, 1)
            if rates is not None and len(rates) > 0:
                return candidate
        raise RuntimeError(f"Could not resolve MT5 symbol for {symbol}. Available matches: {derived[:10]}")

    @staticmethod
    def utc_now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _format_retry_message(stage: str, error: Any, attempt: int, max_attempts: int) -> str:
        code = None
        detail = error
        if isinstance(error, tuple) and error:
            code = error[0]
            detail = error
        label = f"MT5 {stage} failed"
        if code == -10005:
            label = f"MT5 {stage} IPC timeout"
        return f"{label}: {detail} (attempt {attempt}/{max_attempts})"

