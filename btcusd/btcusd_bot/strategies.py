from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import time
from typing import Any

import pandas as pd

from .models import SignalSide, StrategySignal


class Strategy(ABC):
    strategy_id: str

    @abstractmethod
    def evaluate(
        self,
        row: pd.Series,
        history: pd.DataFrame,
        context: dict[str, pd.Series],
        symbol: str,
        timeframe: str,
    ) -> StrategySignal:
        raise NotImplementedError

    def none(self, row: pd.Series, symbol: str, timeframe: str, reason: str, features: dict[str, Any] | None = None):
        return StrategySignal(
            self.strategy_id,
            symbol,
            timeframe,
            row["timestamp"].to_pydatetime(),
            SignalSide.NONE,
            0.0,
            None,
            None,
            None,
            reason,
            features or {},
        )

    def signal(self, row, symbol, timeframe, side, confidence, stop, target, reason, features=None):
        return StrategySignal(
            self.strategy_id,
            symbol,
            timeframe,
            row["timestamp"].to_pydatetime(),
            side,
            float(max(0.0, min(confidence, 1.0))),
            float(row["close"]),
            float(stop),
            float(target),
            reason,
            features or {},
        )


class TrendFollowingStrategy(Strategy):
    strategy_id = "trend_following"

    def evaluate(self, row, history, context, symbol, timeframe):
        h1 = context.get("H1")
        h4 = context.get("H4")
        d1 = context.get("D1")
        if h1 is None or pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient trend context.")
        h4_up = h4 is None or h4["ema20"] > h4["ema50"]
        h4_down = h4 is None or h4["ema20"] < h4["ema50"]
        d1_up = d1 is None or d1["ema20"] > d1["ema50"]
        d1_down = d1 is None or d1["ema20"] < d1["ema50"]
        up = row["ema20"] > row["ema50"] and h1["ema20"] > h1["ema50"] and h4_up and d1_up
        down = row["ema20"] < row["ema50"] and h1["ema20"] < h1["ema50"] and h4_down and d1_down
        atr = row["atr14"]
        if up and row["close"] > row["ema20"]:
            return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.66, row["close"] - 1.5 * atr, row["close"] + 2.2 * atr, "M5-H1 trend aligned with higher-timeframe confirmation.", {"ema20": row["ema20"], "ema50": row["ema50"], "h1_ema20": h1["ema20"], "h1_ema50": h1["ema50"], "h4_ema20": h4["ema20"] if h4 is not None else None, "d1_ema20": d1["ema20"] if d1 is not None else None})
        if down and row["close"] < row["ema20"]:
            return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.66, row["close"] + 1.5 * atr, row["close"] - 2.2 * atr, "M5-H1 trend aligned with higher-timeframe confirmation.", {"ema20": row["ema20"], "ema50": row["ema50"], "h1_ema20": h1["ema20"], "h1_ema50": h1["ema50"], "h4_ema20": h4["ema20"] if h4 is not None else None, "d1_ema20": d1["ema20"] if d1 is not None else None})
        return self.none(row, symbol, timeframe, "Trend not aligned.")


class MeanReversionRsiStrategy(Strategy):
    strategy_id = "mean_reversion_rsi"

    def evaluate(self, row, history, context, symbol, timeframe):
        if pd.isna(row["rsi14"]) or pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient RSI data.")
        atr = row["atr14"]
        if row["rsi14"] < 30 and row["close"] < row["ema20"] - 0.4 * atr:
            return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.58, row["close"] - 1.2 * atr, row["ema20"], "RSI oversold below EMA mean.", {"rsi14": row["rsi14"], "ema20": row["ema20"]})
        if row["rsi14"] > 70 and row["close"] > row["ema20"] + 0.4 * atr:
            return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.58, row["close"] + 1.2 * atr, row["ema20"], "RSI overbought above EMA mean.", {"rsi14": row["rsi14"], "ema20": row["ema20"]})
        return self.none(row, symbol, timeframe, "RSI not at reversal extreme.")


class BreakoutStrategy(Strategy):
    strategy_id = "breakout"

    def evaluate(self, row, history, context, symbol, timeframe):
        if pd.isna(row["range_high20"]) or pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient breakout range.")
        atr = row["atr14"]
        vol_ok = row["tick_volume"] >= row["volume_ma20"] * 0.9 if not pd.isna(row["volume_ma20"]) else True
        if row["close"] > row["range_high20"] and vol_ok:
            return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.61, row["close"] - 1.4 * atr, row["close"] + 2.0 * atr, "Closed above 20-bar range high with volume support.", {"range_high20": row["range_high20"], "tick_volume": row["tick_volume"]})
        if row["close"] < row["range_low20"] and vol_ok:
            return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.61, row["close"] + 1.4 * atr, row["close"] - 2.0 * atr, "Closed below 20-bar range low with volume support.", {"range_low20": row["range_low20"], "tick_volume": row["tick_volume"]})
        return self.none(row, symbol, timeframe, "No confirmed range breakout.")


class MomentumImpulseStrategy(Strategy):
    strategy_id = "momentum_impulse"

    def evaluate(self, row, history, context, symbol, timeframe):
        m15 = context.get("M15")
        h4 = context.get("H4")
        if m15 is None or pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient momentum context.")
        body_ratio = row["body"] / row["atr14"] if row["atr14"] else 0
        h4_bull = h4 is None or h4["close"] > h4["ema20"]
        h4_bear = h4 is None or h4["close"] < h4["ema20"]
        bullish = row["close"] > row["open"] and body_ratio > 0.65 and m15["close"] > m15["ema20"] and h4_bull
        bearish = row["close"] < row["open"] and body_ratio > 0.65 and m15["close"] < m15["ema20"] and h4_bear
        if bullish:
            return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.61, row["close"] - 1.1 * row["atr14"], row["close"] + 1.7 * row["atr14"], "Bullish impulse candle with M15 and H4 confirmation.", {"body_ratio": body_ratio, "m15_close": m15["close"], "h4_close": h4["close"] if h4 is not None else None})
        if bearish:
            return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.61, row["close"] + 1.1 * row["atr14"], row["close"] - 1.7 * row["atr14"], "Bearish impulse candle with M15 and H4 confirmation.", {"body_ratio": body_ratio, "m15_close": m15["close"], "h4_close": h4["close"] if h4 is not None else None})
        return self.none(row, symbol, timeframe, "No strong impulse confirmation.")


class LiquiditySweepStrategy(Strategy):
    strategy_id = "liquidity_sweep"

    def evaluate(self, row, history, context, symbol, timeframe):
        if len(history) < 15 or pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient swing history.")
        recent = history.iloc[-15:-1]
        prev_high = recent["high"].max()
        prev_low = recent["low"].min()
        atr = row["atr14"]
        if row["high"] > prev_high and row["close"] < prev_high and row["close"] < row["open"]:
            return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.63, row["high"] + 0.35 * atr, row["close"] - 1.8 * atr, "Swept prior swing high and rejected back below it.", {"swept_high": prev_high})
        if row["low"] < prev_low and row["close"] > prev_low and row["close"] > row["open"]:
            return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.63, row["low"] - 0.35 * atr, row["close"] + 1.8 * atr, "Swept prior swing low and rejected back above it.", {"swept_low": prev_low})
        return self.none(row, symbol, timeframe, "No liquidity sweep rejection.")


class SessionStrategy(Strategy):
    strategy_id = "session_strategy"

    def evaluate(self, row, history, context, symbol, timeframe):
        if pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient session data.")
        t = row["timestamp"].time()
        in_london = time(7, 0) <= t <= time(11, 0)
        in_new_york = time(13, 0) <= t <= time(17, 0)
        if not (in_london or in_new_york):
            return self.none(row, symbol, timeframe, "Outside London/New York decision window.", {"session": "asia_or_off_hours"})
        if row["close"] > row["range_high20"]:
            session = "london" if in_london else "new_york"
            return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.56, row["close"] - 1.2 * row["atr14"], row["close"] + 1.8 * row["atr14"], f"{session} session upside range expansion.", {"session": session})
        if row["close"] < row["range_low20"]:
            session = "london" if in_london else "new_york"
            return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.56, row["close"] + 1.2 * row["atr14"], row["close"] - 1.8 * row["atr14"], f"{session} session downside range expansion.", {"session": session})
        return self.none(row, symbol, timeframe, "No session range expansion.")


class NewsRiskFilterStrategy(Strategy):
    strategy_id = "news_risk_filter"

    def evaluate(self, row, history, context, symbol, timeframe):
        if pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient risk data.")
        wide_spread = row["spread"] > 80
        abnormal_range = (row["high"] - row["low"]) > 2.8 * row["atr14"]
        if wide_spread or abnormal_range:
            return StrategySignal(
                self.strategy_id,
                symbol,
                timeframe,
                row["timestamp"].to_pydatetime(),
                SignalSide.BLOCK,
                1.0,
                None,
                None,
                None,
                "Blocked trade due to wide spread or abnormal volatility.",
                {"spread": row["spread"], "range": row["high"] - row["low"], "atr14": row["atr14"]},
            )
        return self.none(row, symbol, timeframe, "No news or abnormal-risk block detected.")


class FibonacciRetracementStrategy(Strategy):
    strategy_id = "fibonacci_retracement"

    def evaluate(self, row, history, context, symbol, timeframe):
        h1 = context.get("H1")
        d1 = context.get("D1")
        if h1 is None or pd.isna(row["swing_high50"]) or pd.isna(row["atr14"]):
            return self.none(row, symbol, timeframe, "Insufficient Fibonacci swing data.")
        swing_high = row["swing_high50"]
        swing_low = row["swing_low50"]
        span = swing_high - swing_low
        if span <= 0:
            return self.none(row, symbol, timeframe, "Invalid Fibonacci swing span.")
        levels = {
            "38.2": swing_high - 0.382 * span,
            "50.0": swing_high - 0.5 * span,
            "61.8": swing_high - 0.618 * span,
        }
        atr = row["atr14"]
        tolerance = 0.25 * atr
        d1_up = d1 is None or d1["ema20"] > d1["ema50"]
        d1_down = d1 is None or d1["ema20"] < d1["ema50"]
        trend_up = h1["ema20"] > h1["ema50"] and d1_up
        trend_down = h1["ema20"] < h1["ema50"] and d1_down
        for name, level in levels.items():
            touched = row["low"] <= level + tolerance and row["high"] >= level - tolerance
            if touched and trend_up and row["close"] > row["open"]:
                return self.signal(row, symbol, timeframe, SignalSide.BUY, 0.6, row["close"] - 1.25 * atr, row["close"] + 1.9 * atr, f"Bullish reaction at Fibonacci {name}% retracement with D1 trend support.", {"fib_level": name, "price_level": level, "d1_trend": "up" if d1 is not None else "n/a"})
            if touched and trend_down and row["close"] < row["open"]:
                return self.signal(row, symbol, timeframe, SignalSide.SELL, 0.6, row["close"] + 1.25 * atr, row["close"] - 1.9 * atr, f"Bearish reaction at Fibonacci {name}% retracement with D1 trend support.", {"fib_level": name, "price_level": level, "d1_trend": "down" if d1 is not None else "n/a"})
        return self.none(row, symbol, timeframe, "No confirmed Fibonacci retracement reaction.")


def build_strategies(enabled: dict[str, bool]) -> list[Strategy]:
    registry: dict[str, type[Strategy]] = {
        "trend_following": TrendFollowingStrategy,
        "mean_reversion_rsi": MeanReversionRsiStrategy,
        "breakout": BreakoutStrategy,
        "momentum_impulse": MomentumImpulseStrategy,
        "liquidity_sweep": LiquiditySweepStrategy,
        "session_strategy": SessionStrategy,
        "news_risk_filter": NewsRiskFilterStrategy,
        "fibonacci_retracement": FibonacciRetracementStrategy,
    }
    return [cls() for key, cls in registry.items() if enabled.get(key, True)]

