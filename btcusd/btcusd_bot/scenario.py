from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .config import BotConfig
from .data import add_indicators, latest_context_row, load_market_data
from .dataset import _adaptive_label_params, _base_features, _label_future, _signal_features
from .models import SignalSide
from .walk_forward import _baseline_prediction
from .ml_agent import MetaAgentModel, train_meta_agent
from .llm import LlmClient, load_llm_config
from .journal import retrieve_decision_support_context
from .storage import Storage
from .strategies import build_strategies


BASE_REGIMES = [
    "trend_up",
    "trend_down",
    "range_chop",
    "breakout_expansion",
    "reversal_sweep",
    "quiet_session",
]

OVERLAY_TYPES = [
    "spread_shock",
    "volatility_shock",
    "wick_spike",
    "false_breakout",
    "low_liquidity_drift",
]


@dataclass(frozen=True)
class ScenarioBuildResult:
    catalog_path: Path
    window_dir: Path
    catalog_rows: int


@dataclass(frozen=True)
class ShockAssessment:
    regime: str
    warning_delta: float
    tags: list[str]


def classify_regime(features: dict[str, float]) -> str:
    trend = float(features.get("context_trend_consensus", 0.0))
    range_atr = float(features.get("range_atr", 1.0))
    compression = float(features.get("compression_20_50", 1.0))
    volume_ratio = float(features.get("volume_ratio", 1.0))
    body_atr = float(features.get("body_atr", 0.0))
    swing_pos = float(features.get("swing_position_50", 0.5))
    rsi = float(features.get("rsi14", 50.0))
    is_london = float(features.get("is_london", 0.0))
    is_new_york = float(features.get("is_new_york", 0.0))

    if trend >= 0.60 and float(features.get("ema20_gap_atr", 0.0)) > 0.20:
        return "trend_up"
    if trend <= -0.60 and float(features.get("ema20_gap_atr", 0.0)) < -0.20:
        return "trend_down"
    if range_atr >= 1.40 and compression <= 0.45 and volume_ratio >= 1.15:
        return "breakout_expansion"
    if range_atr >= 1.10 and body_atr <= 0.45 and (swing_pos <= 0.18 or swing_pos >= 0.82) and (rsi <= 35 or rsi >= 65):
        return "reversal_sweep"
    if not is_london and not is_new_york and range_atr <= 0.90 and volume_ratio <= 0.95:
        return "quiet_session"
    return "range_chop"


def assess_market_shock(features: dict[str, float] | pd.Series) -> ShockAssessment:
    feature_map = _row_feature_map(features if isinstance(features, pd.Series) else pd.Series(features))
    regime = classify_regime(feature_map)
    warning = 0.0
    tags: list[str] = []

    range_atr = float(feature_map.get("range_atr", 1.0))
    body_atr = float(feature_map.get("body_atr", 0.0))
    compression = float(feature_map.get("compression_20_50", 1.0))
    volume_ratio = float(feature_map.get("volume_ratio", 1.0))
    swing_pos = float(feature_map.get("swing_position_50", 0.5))
    trend = abs(float(feature_map.get("context_trend_consensus", 0.0)))
    dispersion = float(feature_map.get("context_trend_dispersion", 0.0))
    spread = float(feature_map.get("spread", 0.0))

    if range_atr >= 1.65 and body_atr <= 0.40:
        warning += 0.18
        tags.append("wick_spike")
    elif range_atr >= 1.45 and body_atr <= 0.55:
        warning += 0.10
        tags.append("wick_noise")

    if regime == "range_chop" and compression <= 0.45 and range_atr >= 1.15:
        warning += 0.14
        tags.append("false_breakout_risk")

    if regime == "quiet_session" and volume_ratio <= 0.90 and spread >= 20:
        warning += 0.12
        tags.append("quiet_spread_stress")

    if regime in {"quiet_session", "range_chop"} and dispersion >= 2.0:
        warning += 0.08
        tags.append("mtf_disagreement")

    if swing_pos <= 0.10 or swing_pos >= 0.90:
        if range_atr >= 1.10 and trend <= 0.35:
            warning += 0.07
            tags.append("edge_reversal_noise")

    if volume_ratio <= 0.75:
        warning += 0.08
        tags.append("low_liquidity")

    warning = min(0.45, max(0.0, warning))
    return ShockAssessment(regime=regime, warning_delta=warning, tags=tags)


def apply_overlay(window: pd.DataFrame, overlay_type: str, strength: float) -> pd.DataFrame:
    stressed = window.copy().reset_index(drop=True)
    strength = float(max(0.05, min(strength, 1.0)))

    if overlay_type == "spread_shock":
        multiplier = 1.0 + strength * 3.0
        stressed["spread"] = (stressed["spread"].fillna(0) * multiplier).clip(lower=0)
    elif overlay_type == "volatility_shock":
        scale = 1.0 + strength * 0.9
        midpoint = (stressed["open"] + stressed["close"]) / 2.0
        upper = stressed["high"] - midpoint
        lower = midpoint - stressed["low"]
        stressed["high"] = midpoint + upper * scale
        stressed["low"] = midpoint - lower * scale
        stressed["close"] = midpoint + (stressed["close"] - midpoint) * (1.0 + strength * 0.35)
    elif overlay_type == "wick_spike":
        step = max(3, int(round(8 - strength * 4)))
        spike = ((stressed["high"] - stressed["low"]).abs().replace(0, pd.NA).fillna(0.2) * (0.8 + strength * 1.4))
        for idx in range(2, len(stressed), step):
            if idx % 2 == 0:
                stressed.loc[idx, "high"] = stressed.loc[idx, "high"] + spike.loc[idx]
            else:
                stressed.loc[idx, "low"] = stressed.loc[idx, "low"] - spike.loc[idx]
    elif overlay_type == "false_breakout":
        burst = max(4, int(len(stressed) * 0.12))
        pivot = max(20, len(stressed) - burst - 2)
        breakout_size = stressed["atr14"].ffill().fillna(0.4).iloc[pivot] * (0.6 + strength * 1.0) if "atr14" in stressed.columns else 0.5 + strength
        stressed.loc[pivot : pivot + burst, "high"] = stressed.loc[pivot : pivot + burst, "high"] + breakout_size
        stressed.loc[pivot : pivot + burst, "close"] = stressed.loc[pivot : pivot + burst, "close"] + breakout_size * 0.35
        stressed.loc[pivot + burst :, "close"] = stressed.loc[pivot + burst :, "close"] - breakout_size * 0.45
        stressed.loc[pivot + burst :, "low"] = stressed.loc[pivot + burst :, "low"] - breakout_size * 0.20
    elif overlay_type == "low_liquidity_drift":
        drift = strength * 0.12
        tick_scale = max(0.1, 1.0 - strength * 0.75)
        stressed["tick_volume"] = (stressed["tick_volume"].fillna(0) * tick_scale).clip(lower=0)
        stressed["volume"] = (stressed["volume"].fillna(0) * tick_scale).clip(lower=0)
        noise = ((stressed.index.to_series() % 7) - 3) * drift
        stressed["close"] = stressed["close"] * (1.0 + noise / 100.0)
        stressed["spread"] = stressed["spread"].fillna(0) * (1.0 + strength * 1.8) + strength * 5.0
    else:
        raise ValueError(f"Unsupported overlay_type: {overlay_type}")

    return _ensure_ohlc_integrity(stressed)


def build_scenario_catalog(config: BotConfig, output_dir: str | Path | None = None) -> ScenarioBuildResult:
    market = load_market_data(config.data)
    entry = market[config.entry_timeframe].reset_index(drop=True)
    settings = _scenario_settings(config)
    pre_bars = settings["window_pre_bars"]
    post_bars = settings["window_post_bars"]
    stride = settings["stride_bars"]
    overlays = settings["overlays"]
    strengths = settings["overlay_strengths"]
    max_per_regime = settings["max_per_regime"]

    out_dir = _scenario_output_dir(config, output_dir)
    window_dir = out_dir / "windows"
    window_dir.mkdir(parents=True, exist_ok=True)
    counts = {regime: 0 for regime in BASE_REGIMES}
    rows: list[dict] = []

    for anchor_idx in range(pre_bars, len(entry) - post_bars, stride):
        if min(counts.values()) >= max_per_regime:
            break
        row = entry.iloc[anchor_idx]
        if pd.isna(row["atr14"]):
            continue
        context = {
            tf: latest_context_row(df, row["timestamp"])
            for tf, df in market.items()
            if tf != config.entry_timeframe
        }
        features = _base_features(row, context)
        regime = classify_regime(features)
        if counts[regime] >= max_per_regime:
            continue
        start_idx = anchor_idx - pre_bars
        end_idx = anchor_idx + post_bars
        base_window = entry.iloc[start_idx : end_idx + 1].copy().reset_index(drop=True)
        source_start = entry.iloc[start_idx]["timestamp"]
        source_end = entry.iloc[end_idx]["timestamp"]
        counts[regime] += 1

        for overlay_idx, overlay_type in enumerate(overlays):
            strength = float(strengths[(counts[regime] + overlay_idx - 1) % len(strengths)])
            scenario_id = str(uuid4())
            stressed_window = apply_overlay(base_window, overlay_type, strength)
            stressed_window.to_csv(window_dir / f"{scenario_id}.csv", index=False)
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "scenario_family": regime,
                    "base_regime": regime,
                    "overlay_type": overlay_type,
                    "overlay_strength": strength,
                    "anchor_index": anchor_idx,
                    "source_window_start": source_start,
                    "source_window_end": source_end,
                    "source_start_index": start_idx,
                    "source_end_index": end_idx,
                    "window_path": str((window_dir / f"{scenario_id}.csv").resolve()),
                }
            )

    catalog = pd.DataFrame(rows)
    catalog_path = out_dir / "scenario_catalog.csv"
    catalog.to_csv(catalog_path, index=False)
    return ScenarioBuildResult(catalog_path=catalog_path, window_dir=window_dir, catalog_rows=len(catalog))


def build_scenario_dataset(config: BotConfig, catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    market = load_market_data(config.data)
    entry = market[config.entry_timeframe].reset_index(drop=True)
    settings = _scenario_settings(config)
    strategies = build_strategies(config.strategies)
    default_horizon = int(config.ml.get("label_horizon_bars", 48))
    default_stop_atr = float(config.ml.get("label_stop_atr", 1.2))
    default_target_atr = float(config.ml.get("label_target_atr", 1.8))

    if catalog is None:
        build_result = build_scenario_catalog(config)
        catalog = pd.read_csv(build_result.catalog_path)
    elif catalog.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for _, item in catalog.iterrows():
        start_idx = int(item["source_start_index"])
        end_idx = int(item["source_end_index"])
        anchor_idx = int(item["anchor_index"])
        if start_idx < 0 or end_idx >= len(entry):
            continue
        local_anchor = anchor_idx - start_idx
        base_window = entry.iloc[start_idx : end_idx + 1].copy().reset_index(drop=True)
        stressed_window = add_indicators(apply_overlay(base_window, str(item["overlay_type"]), float(item["overlay_strength"])))
        if local_anchor < 220 or local_anchor >= len(stressed_window):
            continue
        row = stressed_window.iloc[local_anchor]
        if pd.isna(row["atr14"]):
            continue
        context = {
            tf: latest_context_row(df, row["timestamp"])
            for tf, df in market.items()
            if tf != config.entry_timeframe
        }
        history = stressed_window.iloc[: local_anchor + 1]
        signals = [s.evaluate(row, history, context, config.symbol, config.entry_timeframe) for s in strategies]
        features = _base_features(row, context)
        features.update(_signal_features(signals))
        horizon, stop_atr, target_atr = _adaptive_label_params(
            features,
            default_horizon=default_horizon,
            default_stop_atr=default_stop_atr,
            default_target_atr=default_target_atr,
        )
        if local_anchor + horizon >= len(stressed_window):
            continue
        label, buy_r, sell_r = _label_future(
            stressed_window.iloc[local_anchor + 1 : local_anchor + 1 + horizon],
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
                "data_origin": "scenario",
                "scenario_id": str(item["scenario_id"]),
                "scenario_family": str(item["scenario_family"]),
                "base_regime": str(item["base_regime"]),
                "overlay_type": str(item["overlay_type"]),
                "overlay_strength": float(item["overlay_strength"]),
                "source_window_start": str(item["source_window_start"]),
                "source_window_end": str(item["source_window_end"]),
            }
        )
        rows.append(features)
    return pd.DataFrame(rows)


def augment_dataset_with_scenarios(config: BotConfig, real_dataset: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    mode = str(config.ml.get("scenario_mode", "real_plus_scenario"))
    scenario_share_cap = float(config.ml.get("scenario_max_share", 0.35))
    real = real_dataset.copy()
    if not real.empty:
        real["data_origin"] = "real"
        real["scenario_id"] = "real_market"
        real["scenario_family"] = real.apply(lambda row: classify_regime(_row_feature_map(row)), axis=1)
        real["base_regime"] = real["scenario_family"]
        real["overlay_type"] = "none"
        real["overlay_strength"] = 0.0
        real["source_window_start"] = real["timestamp"].astype(str)
        real["source_window_end"] = real["timestamp"].astype(str)

    if mode == "real_only":
        return real, _provenance_summary(real)

    scenario = build_scenario_dataset(config)
    if scenario.empty:
        return real, _provenance_summary(real)

    scenario = _apply_family_boosts(config, scenario)

    if mode == "scenario_only":
        return scenario, _provenance_summary(scenario)

    max_scenario_rows = int(len(real) * scenario_share_cap / max(1e-9, 1.0 - scenario_share_cap)) if len(real) else len(scenario)
    if max_scenario_rows > 0 and len(scenario) > max_scenario_rows:
        scenario = scenario.head(max_scenario_rows).reset_index(drop=True)

    combined = pd.concat([real, scenario], ignore_index=True, sort=False)
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    return combined, _provenance_summary(combined)


def evaluate_scenarios(config: BotConfig, storage: Storage, model: MetaAgentModel, dataset: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    dataset = dataset.dropna(subset=["timestamp"]).copy()
    if dataset.empty or "data_origin" not in dataset.columns:
        return pd.DataFrame(), {}
    dataset["timestamp"] = pd.to_datetime(dataset["timestamp"])
    scenario_rows = dataset[dataset["data_origin"] == "scenario"].copy()
    if scenario_rows.empty:
        return pd.DataFrame(), {}

    split_idx = max(1, min(len(dataset) - 1, int(len(dataset) * float(config.ml.get("backtest_train_ratio", 0.70)))))
    split_ts = pd.to_datetime(dataset.iloc[split_idx]["timestamp"])
    scenario_rows = scenario_rows[scenario_rows["timestamp"] >= split_ts].reset_index(drop=True)
    if scenario_rows.empty:
        scenario_rows = dataset[dataset["data_origin"] == "scenario"].copy().reset_index(drop=True)

    predictions_baseline: list[str] = []
    predictions_ml: list[str] = []
    predictions_adaptive: list[str] = []
    confidences: list[float] = []

    llm_client = LlmClient(load_llm_config(config.llm))
    for _, row in scenario_rows.iterrows():
        predictions_baseline.append(_baseline_prediction(row))
        side, confidence, _, _ = model.predict_decision(row.reindex(model.features, fill_value=0.0))
        predictions_ml.append(side)
        confidences.append(confidence)
        adaptive_side = _scenario_adaptive_decision(config, storage, llm_client, row, side, confidence)
        predictions_adaptive.append(adaptive_side)

    variants = []
    for variant, preds in [
        ("baseline", predictions_baseline),
        ("model", predictions_ml),
        ("adaptive", predictions_adaptive),
    ]:
        scored = scenario_rows.copy()
        scored["prediction"] = preds
        scored["confidence"] = confidences if variant != "baseline" else 0.0
        scored["realized_r"] = scored.apply(_realized_r_from_prediction, axis=1)
        scored["is_actionable"] = scored["prediction"].isin(["buy", "sell"])
        grouped = (
            scored.groupby(["scenario_family", "overlay_type", "data_origin"], dropna=False)
            .apply(
                lambda g: pd.Series(
                    {
                        "rows": float(len(g)),
                        "actionable_rows": float(g["is_actionable"].sum()),
                        "win_rate": float((g.loc[g["is_actionable"], "realized_r"] > 0).mean()) if g["is_actionable"].any() else 0.0,
                        "total_r": float(g.loc[g["is_actionable"], "realized_r"].sum()) if g["is_actionable"].any() else 0.0,
                        "expectancy_r": float(g.loc[g["is_actionable"], "realized_r"].mean()) if g["is_actionable"].any() else 0.0,
                        "avg_confidence": float(g["confidence"].mean()) if "confidence" in g else 0.0,
                        "skip_rate": float((~g["is_actionable"]).mean()),
                    }
                )
            )
            .reset_index()
        )
        grouped["variant"] = variant
        variants.append(grouped)
    report = pd.concat(variants, ignore_index=True, sort=False) if variants else pd.DataFrame()
    overall = {
        "scenario_rows": float(len(scenario_rows)),
        "scenario_families": float(scenario_rows["scenario_family"].nunique()),
        "overlays": float(scenario_rows["overlay_type"].nunique()),
    }
    return report, overall


def save_scenario_report(config: BotConfig, report: pd.DataFrame, suffix: str = "scenario_metrics_report.csv") -> Path:
    output_dir = _scenario_output_dir(config, None)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / suffix
    report.to_csv(path, index=False)
    return path


def train_model_for_scenarios(config: BotConfig, dataset: pd.DataFrame) -> tuple[MetaAgentModel, str]:
    dataset = dataset.dropna().sort_values("timestamp").reset_index(drop=True)
    split_idx = max(1, min(len(dataset) - 1, int(len(dataset) * float(config.ml.get("backtest_train_ratio", 0.70)))))
    train = dataset.iloc[:split_idx].copy()
    model, report = train_meta_agent(train, config.ml)
    return model, report


def _scenario_adaptive_decision(config: BotConfig, storage: Storage, llm_client: LlmClient, row: pd.Series, side: str, confidence: float) -> str:
    if side not in {"buy", "sell"}:
        return side
    session = "london" if float(row.get("is_london", 0.0)) else "new_york" if float(row.get("is_new_york", 0.0)) else "asia"
    query = f"{config.symbol} {side} {session} {row.get('scenario_family', '')} {row.get('overlay_type', '')}"
    try:
        context = retrieve_decision_support_context(
            storage,
            query,
            session=session,
            limit=int(config.llm.get("retrieval_top_k", 5)),
            llm_client=llm_client,
        )
        warning = float(context.get("warning_score", 0.0))
        supportive = float(context.get("supportive_score", 0.0))
    except Exception:
        warning = 0.0
        supportive = 0.0

    shock = assess_market_shock(row)
    overlay = str(row.get("overlay_type", "none"))
    strength = float(row.get("overlay_strength", 0.0))
    warning += shock.warning_delta
    if overlay in {"spread_shock", "volatility_shock"}:
        warning += 0.25 * strength
    elif overlay in {"wick_spike", "false_breakout"}:
        warning += 0.18 * strength
    elif overlay == "low_liquidity_drift":
        warning += 0.22 * strength
    if str(row.get("scenario_family")) in {"trend_up", "trend_down"} and overlay == "none":
        supportive += 0.10

    policy = dict(config.llm.get("decision_support_policy", {}))
    threshold = float(config.ml.get("probability_threshold", 0.58))
    regime_adjustments = dict(policy.get("regime_threshold_adjustments", {}))
    threshold += float(regime_adjustments.get(str(row.get("scenario_family", "")), 0.0))
    threshold += float(policy.get("warning_threshold_multiplier", 0.06)) * warning
    threshold -= float(policy.get("supportive_threshold_credit", 0.08)) * supportive
    threshold = min(0.95, max(float(config.execution.min_agent_confidence), threshold))
    expected_r = confidence * 1.5 - (1.0 - confidence)
    min_expected_r = float(config.ml.get("min_expected_r", 0.10))
    min_expected_r = max(min_expected_r, float(policy.get("min_expected_r_floor", min_expected_r)))
    regime_expected_r_adjustments = dict(policy.get("regime_expected_r_adjustments", {}))
    min_expected_r += float(regime_expected_r_adjustments.get(str(row.get("scenario_family", "")), 0.0))
    min_expected_r += float(policy.get("warning_expected_r_penalty", 0.06)) * warning
    return side if confidence >= threshold and expected_r >= min_expected_r else "skip"


def _realized_r_from_prediction(row: pd.Series) -> float:
    prediction = str(row.get("prediction", "skip"))
    if prediction == "buy":
        return float(row.get("buy_r", 0.0))
    if prediction == "sell":
        return float(row.get("sell_r", 0.0))
    return 0.0


def _provenance_summary(dataset: pd.DataFrame) -> dict[str, float]:
    total_rows = float(len(dataset))
    real_rows = float((dataset["data_origin"] == "real").sum()) if "data_origin" in dataset.columns else total_rows
    scenario_rows = float((dataset["data_origin"] == "scenario").sum()) if "data_origin" in dataset.columns else 0.0
    return {
        "total_rows": total_rows,
        "real_rows": real_rows,
        "scenario_rows": scenario_rows,
        "scenario_share": float(scenario_rows / total_rows) if total_rows else 0.0,
    }


def _row_feature_map(row: pd.Series) -> dict[str, float]:
    return {
        "context_trend_consensus": float(row.get("context_trend_consensus", 0.0)),
        "range_atr": float(row.get("range_atr", 1.0)),
        "compression_20_50": float(row.get("compression_20_50", 1.0)),
        "volume_ratio": float(row.get("volume_ratio", 1.0)),
        "body_atr": float(row.get("body_atr", 0.0)),
        "swing_position_50": float(row.get("swing_position_50", 0.5)),
        "rsi14": float(row.get("rsi14", 50.0)),
        "is_london": float(row.get("is_london", 0.0)),
        "is_new_york": float(row.get("is_new_york", 0.0)),
        "ema20_gap_atr": float(row.get("ema20_gap_atr", 0.0)),
    }


def _scenario_output_dir(config: BotConfig, output_dir: str | Path | None) -> Path:
    if output_dir is None:
        output = Path(config.ml.get("scenario_output_dir", "storage/scenarios"))
    else:
        output = Path(output_dir)
    if not output.is_absolute():
        output = Path.cwd() / output
    return output


def _scenario_settings(config: BotConfig) -> dict[str, int | list[str] | list[float]]:
    return {
        "window_pre_bars": int(config.ml.get("scenario_window_pre_bars", 260)),
        "window_post_bars": int(config.ml.get("scenario_window_post_bars", 120)),
        "stride_bars": int(config.ml.get("scenario_stride_bars", 240)),
        "max_per_regime": int(config.ml.get("scenario_max_per_regime", 8)),
        "overlays": list(config.ml.get("scenario_overlays", OVERLAY_TYPES)),
        "overlay_strengths": [float(v) for v in config.ml.get("scenario_overlay_strengths", [0.25, 0.45, 0.65])],
    }


def _apply_family_boosts(config: BotConfig, scenario: pd.DataFrame) -> pd.DataFrame:
    boosts = dict(config.ml.get("scenario_family_boosts", {}))
    if scenario.empty or not boosts:
        return scenario
    boosted_parts = [scenario]
    for family, raw_multiplier in boosts.items():
        subset = scenario[scenario["scenario_family"].astype(str) == str(family)].copy()
        if subset.empty:
            continue
        multiplier = max(1, int(raw_multiplier))
        for _ in range(multiplier - 1):
            boosted_parts.append(subset.copy())
    boosted = pd.concat(boosted_parts, ignore_index=True, sort=False)
    return boosted


def _ensure_ohlc_integrity(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["open"] = pd.to_numeric(out["open"], errors="coerce")
    out["high"] = pd.to_numeric(out["high"], errors="coerce")
    out["low"] = pd.to_numeric(out["low"], errors="coerce")
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)
    return out

