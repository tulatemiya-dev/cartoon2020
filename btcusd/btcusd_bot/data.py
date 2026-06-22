from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_mt5_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    first_line = csv_path.open("r", encoding="utf-8-sig").readline()
    sep = ";" if ";" in first_line else None
    df = pd.read_csv(csv_path, sep=sep, engine="python")
    df = df.rename(
        columns={
            "<DATE>": "date",
            "<TIME>": "time",
            "<OPEN>": "open",
            "<HIGH>": "high",
            "<LOW>": "low",
            "<CLOSE>": "close",
            "<TICKVOL>": "tick_volume",
            "<VOL>": "volume",
            "<SPREAD>": "spread",
            "Date": "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "tick_volume",
        }
    )
    if {"date", "time"}.issubset(df.columns):
        df["timestamp"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str),
            format="%Y.%m.%d %H:%M:%S",
        )
    elif "timestamp" in df.columns:
        timestamp_series = df["timestamp"].astype(str).str.strip()
        parsed = pd.to_datetime(timestamp_series, format="%Y.%m.%d %H:%M:%S", errors="coerce")
        if parsed.isna().all():
            parsed = pd.to_datetime(timestamp_series, format="%Y.%m.%d %H:%M", errors="coerce")
        if parsed.isna().all():
            parsed = pd.to_datetime(timestamp_series, errors="coerce")
        df["timestamp"] = parsed
    else:
        raise ValueError(f"Unsupported CSV schema for {path}")
    if "volume" not in df.columns:
        df["volume"] = df["tick_volume"]
    if "spread" not in df.columns:
        df["spread"] = 0
    keep = ["timestamp", "open", "high", "low", "close", "tick_volume", "volume", "spread"]
    df = df[keep].sort_values("timestamp").drop_duplicates("timestamp")
    numeric = ["open", "high", "low", "close", "tick_volume", "volume", "spread"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=["timestamp", "open", "high", "low", "close"]).reset_index(drop=True)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["ema50"] = out["close"].ewm(span=50, adjust=False).mean()
    out["ema200"] = out["close"].ewm(span=200, adjust=False).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, pd.NA)
    out["rsi14"] = 100 - (100 / (1 + rs))

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.rolling(14).mean()
    out["range_high20"] = out["high"].shift(1).rolling(20).max()
    out["range_low20"] = out["low"].shift(1).rolling(20).min()
    out["swing_high50"] = out["high"].shift(1).rolling(50).max()
    out["swing_low50"] = out["low"].shift(1).rolling(50).min()
    out["volume_ma20"] = out["tick_volume"].rolling(20).mean()
    out["body"] = (out["close"] - out["open"]).abs()
    return out


def load_market_data(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    return {tf: add_indicators(load_mt5_csv(path)) for tf, path in paths.items()}


def latest_context_row(context_df: pd.DataFrame, timestamp) -> pd.Series | None:
    pos = context_df["timestamp"].searchsorted(timestamp, side="right") - 1
    if pos < 0:
        return None
    return context_df.iloc[int(pos)]

