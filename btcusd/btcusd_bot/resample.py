from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import load_mt5_csv


def resample_ohlc(input_path: str | Path, output_dir: str | Path, symbol: str = "BTCUSD") -> dict[str, Path]:
    raw = load_mt5_csv(input_path)
    raw = raw.drop_duplicates("timestamp").sort_values("timestamp")
    df = raw.set_index("timestamp")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = {"M5": "5min", "M15": "15min", "H1": "1h"}
    outputs: dict[str, Path] = {}
    report_rows = []
    for timeframe, rule in mapping.items():
        agg = pd.DataFrame(
            {
                "open": df["open"].resample(rule).first(),
                "high": df["high"].resample(rule).max(),
                "low": df["low"].resample(rule).min(),
                "close": df["close"].resample(rule).last(),
                "tick_volume": df["tick_volume"].resample(rule).sum(),
                "volume": df["volume"].resample(rule).sum(),
                "spread": df["spread"].resample(rule).max(),
            }
        ).dropna(subset=["open", "high", "low", "close"])
        output = out_dir / f"{symbol}_{timeframe}_resampled.csv"
        agg.reset_index().to_csv(output, index=False)
        outputs[timeframe] = output
        expected = pd.date_range(agg.index.min(), agg.index.max(), freq=rule)
        missing_count = int(len(expected.difference(agg.index)))
        duplicate_count = int(agg.index.duplicated().sum())
        report_rows.append(
            {
                "timeframe": timeframe,
                "rows": len(agg),
                "start": agg.index.min(),
                "end": agg.index.max(),
                "missing_candles": missing_count,
                "duplicate_timestamps": duplicate_count,
            }
        )
    pd.DataFrame(report_rows).to_csv(out_dir / f"{symbol}_resample_report.csv", index=False)
    return outputs

