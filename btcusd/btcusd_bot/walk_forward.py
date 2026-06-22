from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import BotConfig
from .dataset import feature_columns
from .ml_agent import train_meta_agent


def run_walk_forward(config: BotConfig, dataset: pd.DataFrame) -> pd.DataFrame:
    dataset = dataset.dropna().sort_values("timestamp").reset_index(drop=True)
    train_window = int(config.ml.get("train_window_bars", 12000))
    test_window = int(config.ml.get("test_window_bars", 3000))
    min_train_rows = int(config.ml.get("min_train_rows", 1500))
    thresholds = config.ml.get("threshold_sweep") or [config.ml.get("probability_threshold", 0.58)]
    thresholds = [float(t) for t in thresholds]
    rows = []
    start = 0
    fold = 1
    while start + train_window + test_window <= len(dataset):
        train = dataset.iloc[start : start + train_window]
        test = dataset.iloc[start + train_window : start + train_window + test_window]
        if len(train) < min_train_rows:
            start += test_window
            continue
        fold_config = dict(config.ml)
        fold_config["_suppress_report"] = True
        fold_config["max_iter"] = int(fold_config.get("walk_forward_max_iter", 70))
        model, _ = train_meta_agent(train, fold_config)
        features = feature_columns(test)
        original_threshold = model.probability_threshold
        for threshold in thresholds:
            model.probability_threshold = threshold
            predictions = []
            confidences = []
            for _, row in test.iterrows():
                label, confidence, _, _ = model.predict_decision(row[features])
                predictions.append(label)
                confidences.append(confidence)
            scored = test.copy()
            scored["prediction"] = predictions
            scored["confidence"] = confidences
            taken = scored[scored["prediction"].isin(["buy", "sell"])].copy()
            if taken.empty:
                total_r = 0.0
                win_rate = 0.0
                expectancy_r = 0.0
                profit_factor_r = 0.0
            else:
                taken["r"] = taken.apply(lambda r: r["buy_r"] if r["prediction"] == "buy" else r["sell_r"], axis=1)
                total_r = float(taken["r"].sum())
                win_rate = float((taken["r"] > 0).mean())
                expectancy_r = float(taken["r"].mean())
                gross_win = float(taken.loc[taken["r"] > 0, "r"].sum())
                gross_loss = abs(float(taken.loc[taken["r"] < 0, "r"].sum()))
                profit_factor_r = gross_win / gross_loss if gross_loss else 0.0
            baseline = _score_weighted_vote_baseline(test)
            rows.append(
                {
                    "fold": fold,
                    "threshold": threshold,
                    "train_start": train.iloc[0]["timestamp"],
                    "train_end": train.iloc[-1]["timestamp"],
                    "test_start": test.iloc[0]["timestamp"],
                    "test_end": test.iloc[-1]["timestamp"],
                    "test_year": pd.to_datetime(test.iloc[0]["timestamp"]).year,
                    "test_rows": len(test),
                    "trades": len(taken),
                    "win_rate": win_rate,
                    "total_r": total_r,
                    "expectancy_r": expectancy_r,
                    "profit_factor_r": profit_factor_r,
                    "avg_confidence": float(pd.Series(confidences).mean()) if confidences else 0.0,
                    "baseline_trades": baseline["trades"],
                    "baseline_win_rate": baseline["win_rate"],
                    "baseline_total_r": baseline["total_r"],
                    "baseline_expectancy_r": baseline["expectancy_r"],
                    "beats_baseline_total_r": total_r > baseline["total_r"],
                }
            )
        model.probability_threshold = original_threshold
        fold += 1
        start += test_window
    return pd.DataFrame(rows)


def _score_weighted_vote_baseline(test: pd.DataFrame) -> dict[str, float]:
    scored = test.copy()
    scored["prediction"] = scored.apply(_baseline_prediction, axis=1)
    taken = scored[scored["prediction"].isin(["buy", "sell"])].copy()
    if taken.empty:
        return {"trades": 0.0, "win_rate": 0.0, "total_r": 0.0, "expectancy_r": 0.0}
    taken["r"] = taken.apply(lambda r: r["buy_r"] if r["prediction"] == "buy" else r["sell_r"], axis=1)
    return {
        "trades": float(len(taken)),
        "win_rate": float((taken["r"] > 0).mean()),
        "total_r": float(taken["r"].sum()),
        "expectancy_r": float(taken["r"].mean()),
    }


def _baseline_prediction(row: pd.Series) -> str:
    buy_count = float(row.get("buy_signal_count", 0.0))
    sell_count = float(row.get("sell_signal_count", 0.0))
    if float(row.get("block_signal_count", 0.0)) > 0:
        return "skip"
    if buy_count == sell_count:
        buy_conf = float(row.get("avg_buy_confidence", 0.0))
        sell_conf = float(row.get("avg_sell_confidence", 0.0))
        if buy_conf == sell_conf:
            return "skip"
        return "buy" if buy_conf > sell_conf else "sell"
    return "buy" if buy_count > sell_count else "sell"


def save_walk_forward_report(config: BotConfig, report: pd.DataFrame) -> Path:
    output = Path(config.ml.get("walk_forward_report_path", "storage/walk_forward_report.csv"))
    if not output.is_absolute():
        output = Path.cwd() / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)
    return output

