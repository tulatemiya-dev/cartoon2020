from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import BotConfig
from .data import latest_context_row, load_market_data
from .models import SignalSide
from .strategies import build_strategies


STRATEGY_IDS = [
    "trend_following",
    "mean_reversion_rsi",
    "breakout",
    "momentum_impulse",
    "liquidity_sweep",
    "session_strategy",
    "news_risk_filter",
    "fibonacci_retracement",
]


def build_dataset(config: BotConfig) -> pd.DataFrame:
    market = load_market_data(config.data)
    entry = market[config.entry_timeframe]
    if config.execution.max_bars:
        entry = entry.tail(config.execution.max_bars).reset_index(drop=True)

    strategies = build_strategies(config.strategies)
    default_horizon = int(config.ml.get("label_horizon_bars", 48))
    default_stop_atr = float(config.ml.get("label_stop_atr", 1.2))
    default_target_atr = float(config.ml.get("label_target_atr", 1.8))
    rows: list[dict[str, Any]] = []

    for i, row in entry.iterrows():
        if i < 220 or pd.isna(row["atr14"]):
            continue
        history = entry.iloc[: i + 1]
        context = {
            tf: latest_context_row(df, row["timestamp"])
            for tf, df in market.items()
            if tf != config.entry_timeframe
        }
        signals = [s.evaluate(row, history, context, config.symbol, config.entry_timeframe) for s in strategies]
        features = _base_features(row, context)
        features.update(_signal_features(signals))
        horizon, stop_atr, target_atr = _adaptive_label_params(
            features,
            default_horizon=default_horizon,
            default_stop_atr=default_stop_atr,
            default_target_atr=default_target_atr,
        )
        if i + horizon >= len(entry):
            continue
        label, buy_r, sell_r = _label_future(
            entry.iloc[i + 1 : i + 1 + horizon],
            float(row["close"]),
            float(row["atr14"]),
            stop_atr,
            target_atr,
        )
        features.update(
            {
                "timestamp": row["timestamp"],
                "label": label,
                "buy_r": buy_r,
                "sell_r": sell_r,
                "label_horizon_used": float(horizon),
                "label_stop_atr_used": float(stop_atr),
                "label_target_atr_used": float(target_atr),
                "raw_signals_json": json.dumps([s.__dict__ | {"side": s.side.value} for s in signals], default=str),
            }
        )
        rows.append(features)
    return pd.DataFrame(rows)


def save_dataset(config: BotConfig) -> Path:
    base_dataset = build_dataset(config)
    from .scenario import augment_dataset_with_scenarios

    dataset, _ = augment_dataset_with_scenarios(config, base_dataset)
    path = Path(config.ml.get("dataset_path", "storage/ml_dataset_btcusd.csv"))
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(path, index=False)
    return path


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    excluded = {
        "timestamp",
        "label",
        "buy_r",
        "sell_r",
        "raw_signals_json",
        "data_origin",
        "scenario_id",
        "scenario_family",
        "base_regime",
        "overlay_type",
        "overlay_strength",
        "source_window_start",
        "source_window_end",
    }
    return [c for c in dataset.columns if c not in excluded]


def _base_features(row: pd.Series, context: dict[str, pd.Series]) -> dict[str, float]:
    hour = row["timestamp"].hour
    features: dict[str, float] = {
        "open": float(row["open"]),
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "spread": float(row["spread"]),
        "atr14": float(row["atr14"]),
        "rsi14": float(row["rsi14"]) if not pd.isna(row["rsi14"]) else 50.0,
        "ema20_gap_atr": float((row["close"] - row["ema20"]) / row["atr14"]) if row["atr14"] else 0.0,
        "ema50_gap_atr": float((row["close"] - row["ema50"]) / row["atr14"]) if row["atr14"] else 0.0,
        "body_atr": float(row["body"] / row["atr14"]) if row["atr14"] else 0.0,
        "range_atr": float((row["high"] - row["low"]) / row["atr14"]) if row["atr14"] else 0.0,
        "volume_ratio": float(row["tick_volume"] / row["volume_ma20"]) if row["volume_ma20"] else 1.0,
        "swing_position_50": _safe_ratio(float(row["close"] - row["swing_low50"]), float(row["swing_high50"] - row["swing_low50"])),
        "compression_20_50": _safe_ratio(abs(float(row["ema20"] - row["ema50"])), float(row["atr14"])),
        "ema_stack_score": _ema_stack_score(row),
        "hour": float(hour),
        "is_london": 1.0 if 7 <= hour <= 11 else 0.0,
        "is_new_york": 1.0 if 13 <= hour <= 17 else 0.0,
    }
    trend_alignments: list[float] = []
    for tf, ctx in context.items():
        if ctx is None:
            continue
        atr = float(ctx["atr14"]) if not pd.isna(ctx["atr14"]) and ctx["atr14"] else 1.0
        ema_trend = 1.0 if ctx["ema20"] > ctx["ema50"] else -1.0
        features[f"{tf}_ema_trend"] = ema_trend
        features[f"{tf}_close_ema20_gap_atr"] = float((ctx["close"] - ctx["ema20"]) / atr)
        features[f"{tf}_rsi14"] = float(ctx["rsi14"]) if not pd.isna(ctx["rsi14"]) else 50.0
        features[f"{tf}_ema_gap_atr"] = _safe_ratio(abs(float(ctx["ema20"] - ctx["ema50"])), atr)
        features[f"{tf}_ema_stack_score"] = _context_ema_stack_score(ctx)
        features[f"{tf}_swing_position_50"] = _safe_ratio(float(ctx["close"] - ctx["swing_low50"]), float(ctx["swing_high50"] - ctx["swing_low50"]))
        features[f"{tf}_trend_persistence"] = _trend_persistence(ctx)
        features[f"{tf}_atr_compression"] = _safe_ratio(abs(float(ctx["ema20"] - ctx["ema50"])), max(atr, 1e-9))
        features[f"{tf}_range_position"] = _safe_ratio(float(ctx["close"] - ctx["low"]), float(ctx["high"] - ctx["low"]))
        trend_alignments.append(ema_trend)
    if trend_alignments:
        features["context_trend_consensus"] = float(sum(trend_alignments) / len(trend_alignments))
        features["context_trend_dispersion"] = float(max(trend_alignments) - min(trend_alignments))
    else:
        features["context_trend_consensus"] = 0.0
        features["context_trend_dispersion"] = 0.0
    return features


def _signal_features(signals) -> dict[str, float]:
    features: dict[str, float] = {
        "buy_signal_count": 0.0,
        "sell_signal_count": 0.0,
        "block_signal_count": 0.0,
        "avg_buy_confidence": 0.0,
        "avg_sell_confidence": 0.0,
    }
    buy_conf: list[float] = []
    sell_conf: list[float] = []
    for signal in signals:
        sid = signal.strategy_id
        side_value = 1.0 if signal.side == SignalSide.BUY else -1.0 if signal.side == SignalSide.SELL else 2.0 if signal.side == SignalSide.BLOCK else 0.0
        features[f"{sid}_side"] = side_value
        features[f"{sid}_confidence"] = float(signal.confidence)
        if signal.side == SignalSide.BUY:
            features["buy_signal_count"] += 1
            buy_conf.append(signal.confidence)
        elif signal.side == SignalSide.SELL:
            features["sell_signal_count"] += 1
            sell_conf.append(signal.confidence)
        elif signal.side == SignalSide.BLOCK:
            features["block_signal_count"] += 1
    features["avg_buy_confidence"] = float(sum(buy_conf) / len(buy_conf)) if buy_conf else 0.0
    features["avg_sell_confidence"] = float(sum(sell_conf) / len(sell_conf)) if sell_conf else 0.0
    features["signal_agreement"] = abs(features["buy_signal_count"] - features["sell_signal_count"])
    return features


def _label_future(future: pd.DataFrame, entry: float, atr: float, stop_atr: float, target_atr: float) -> tuple[str, float, float]:
    buy_stop = entry - stop_atr * atr
    buy_target = entry + target_atr * atr
    sell_stop = entry + stop_atr * atr
    sell_target = entry - target_atr * atr
    buy_result = _first_hit(future, SignalSide.BUY, buy_stop, buy_target)
    sell_result = _first_hit(future, SignalSide.SELL, sell_stop, sell_target)
    buy_r = target_atr / stop_atr if buy_result == "tp" else -1.0 if buy_result == "sl" else 0.0
    sell_r = target_atr / stop_atr if sell_result == "tp" else -1.0 if sell_result == "sl" else 0.0
    if buy_r > sell_r and buy_r > 0:
        return "buy", buy_r, sell_r
    if sell_r > buy_r and sell_r > 0:
        return "sell", buy_r, sell_r
    return "skip", buy_r, sell_r


def _first_hit(future: pd.DataFrame, side: SignalSide, stop: float, target: float) -> str:
    for _, row in future.iterrows():
        if side == SignalSide.BUY:
            if row["low"] <= stop:
                return "sl"
            if row["high"] >= target:
                return "tp"
        else:
            if row["high"] >= stop:
                return "sl"
            if row["low"] <= target:
                return "tp"
    return "none"


def _adaptive_label_params(
    features: dict[str, float],
    default_horizon: int,
    default_stop_atr: float,
    default_target_atr: float,
) -> tuple[int, float, float]:
    volatility = float(features.get("range_atr", 1.0))
    compression = float(features.get("compression_20_50", 1.0))
    trend_consensus = abs(float(features.get("context_trend_consensus", 0.0)))
    signal_agreement = float(features.get("signal_agreement", 0.0))
    london_or_ny = float(features.get("is_london", 0.0) or features.get("is_new_york", 0.0))

    horizon = default_horizon
    stop_atr = default_stop_atr
    target_atr = default_target_atr

    if volatility >= 1.4:
        horizon = max(24, int(default_horizon * 0.75))
        stop_atr += 0.15
        target_atr += 0.10
    elif volatility <= 0.8:
        horizon = min(72, int(default_horizon * 1.25))
        stop_atr -= 0.10
        target_atr -= 0.10

    if compression <= 0.35:
        horizon = min(84, horizon + 12)
        target_atr += 0.15

    if trend_consensus >= 0.75:
        target_atr += 0.20
        horizon = min(84, horizon + 6)
    elif trend_consensus <= 0.25:
        target_atr -= 0.15
        stop_atr += 0.10

    if signal_agreement >= 3:
        target_atr += 0.10
    elif signal_agreement == 0:
        target_atr -= 0.10

    if london_or_ny:
        horizon = max(18, horizon - 6)

    stop_atr = max(0.8, min(stop_atr, 2.0))
    target_atr = max(stop_atr + 0.2, min(target_atr, 3.0))
    horizon = max(18, min(horizon, 96))
    return horizon, stop_atr, target_atr


def _safe_ratio(numerator: float, denominator: float) -> float:
    if pd.isna(numerator) or pd.isna(denominator) or denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _ema_stack_score(row: pd.Series) -> float:
    score = 0.0
    if float(row["ema20"]) > float(row["ema50"]):
        score += 1.0
    else:
        score -= 1.0
    if float(row["ema50"]) > float(row["ema200"]):
        score += 1.0
    else:
        score -= 1.0
    return score


def _context_ema_stack_score(ctx: pd.Series) -> float:
    ema20 = float(ctx["ema20"])
    ema50 = float(ctx["ema50"])
    ema200 = float(ctx["ema200"])
    score = 0.0
    score += 1.0 if ema20 > ema50 else -1.0
    score += 1.0 if ema50 > ema200 else -1.0
    return score


def _trend_persistence(ctx: pd.Series) -> float:
    ema20 = float(ctx["ema20"])
    ema50 = float(ctx["ema50"])
    ema200 = float(ctx["ema200"])
    close = float(ctx["close"])
    score = 0.0
    score += 1.0 if close > ema20 else -1.0
    score += 1.0 if ema20 > ema50 else -1.0
    score += 1.0 if ema50 > ema200 else -1.0
    return score / 3.0

