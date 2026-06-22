from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config
from .data import load_market_data
from .models import SignalSide, Trade
from .storage import Storage


WARNING_RE = re.compile(r"decision_support_warning=([0-9.]+)")
SUPPORT_RE = re.compile(r"decision_support_supportive=([0-9.]+)")
REGIME_RE = re.compile(r"regime=([a-z_]+)")
SHOCK_RE = re.compile(r"shock=([0-9.]+)")
SHOCK_TAGS_RE = re.compile(r"shock_tags=([^ ]+)")
MIN_CONF_RE = re.compile(r"min_conf=([0-9.]+)")
MIN_EXP_R_RE = re.compile(r"min_expected_r=([0-9.]+)")


@dataclass(frozen=True)
class BlockedAuditResult:
    source_decision_count: int
    audited_count: int
    tp_count: int
    sl_count: int
    open_end_count: int
    total_pnl: float
    avg_pnl: float
    details: list[dict[str, Any]]


@dataclass(frozen=True)
class ForwardGateAuditResult:
    source_decision_count: int
    reviewed_count: int
    gate_blocked_count: int
    gate_allowed_count: int
    risk_blocked_count: int
    tp_count: int
    sl_count: int
    open_count: int
    details: list[dict[str, Any]]


def audit_blocked_decisions(config_path: str, max_rows: int | None = None) -> BlockedAuditResult:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    decisions = pd.read_sql_query(
        "SELECT * FROM agent_decisions WHERE reason LIKE '%Decision-support gate blocked entry%' ORDER BY timestamp",
        storage.conn,
    )
    source_count = len(decisions)
    if decisions.empty:
        storage.close()
        return BlockedAuditResult(0, 0, 0, 0, 0, 0.0, 0.0, [])
    if max_rows is not None and max_rows > 0:
        decisions = decisions.tail(max_rows).reset_index(drop=True)

    market = load_market_data(config.data)
    entry = market[config.entry_timeframe].copy().reset_index(drop=True)
    if config.execution.max_bars:
        entry = entry.tail(config.execution.max_bars).reset_index(drop=True)

    details: list[dict[str, Any]] = []
    tp_count = sl_count = open_end_count = 0
    total_pnl = 0.0

    for _, row in decisions.iterrows():
        detail = _simulate_blocked_decision(row, entry, config)
        if detail is None:
            continue
        details.append(detail)
        total_pnl += float(detail["pnl"])
        if detail["outcome"] == "tp":
            tp_count += 1
        elif detail["outcome"] == "sl":
            sl_count += 1
        else:
            open_end_count += 1

    audited_count = len(details)
    avg_pnl = total_pnl / audited_count if audited_count else 0.0
    storage.close()
    return BlockedAuditResult(source_count, audited_count, tp_count, sl_count, open_end_count, total_pnl, avg_pnl, details)


def audit_forward_gate(config_path: str, max_rows: int | None = None) -> ForwardGateAuditResult:
    config = load_config(config_path)
    storage = Storage(config.storage.sqlite_path)
    decisions = pd.read_sql_query("SELECT * FROM agent_decisions ORDER BY timestamp", storage.conn)
    source_count = len(decisions)
    if decisions.empty:
        storage.close()
        return ForwardGateAuditResult(0, 0, 0, 0, 0, 0, 0, 0, [])
    if max_rows is not None and max_rows > 0:
        decisions = decisions.tail(max_rows).reset_index(drop=True)
    trades = pd.read_sql_query("SELECT * FROM trades ORDER BY entry_time", storage.conn)
    details: list[dict[str, Any]] = []
    gate_blocked = gate_allowed = risk_blocked = tp_count = sl_count = open_count = 0

    for _, decision in decisions.iterrows():
        detail = _forward_gate_detail(decision, trades)
        if detail is None:
            continue
        details.append(detail)
        action = detail["action"]
        if action == "gate_blocked":
            gate_blocked += 1
        elif action == "gate_allowed":
            gate_allowed += 1
        elif action == "risk_blocked":
            risk_blocked += 1
        outcome = detail.get("outcome")
        if outcome == "tp":
            tp_count += 1
        elif outcome == "sl":
            sl_count += 1
        elif outcome in {"open_end", "open", "pending"}:
            open_count += 1
    storage.close()
    return ForwardGateAuditResult(
        source_decision_count=source_count,
        reviewed_count=len(details),
        gate_blocked_count=gate_blocked,
        gate_allowed_count=gate_allowed,
        risk_blocked_count=risk_blocked,
        tp_count=tp_count,
        sl_count=sl_count,
        open_count=open_count,
        details=details,
    )


def _simulate_blocked_decision(decision: pd.Series, entry: pd.DataFrame, config) -> dict[str, Any] | None:
    timestamp = pd.to_datetime(decision["timestamp"])
    matches = entry[entry["timestamp"] == timestamp]
    if matches.empty:
        return None
    idx = int(matches.index[-1])
    entry_row = entry.iloc[idx]
    side = SignalSide(decision["side"])
    if side not in {SignalSide.BUY, SignalSide.SELL}:
        reason = str(decision["reason"])
        if "selected buy" in reason.lower():
            side = SignalSide.BUY
        elif "selected sell" in reason.lower():
            side = SignalSide.SELL
        else:
            return None
    stop_atr = float(config.ml.get("label_stop_atr", 1.2))
    target_atr = float(config.ml.get("label_target_atr", 1.8))
    entry_price = float(decision["entry_price"]) if pd.notna(decision["entry_price"]) else float(entry_row["close"])
    if pd.notna(decision["stop_loss"]) and pd.notna(decision["take_profit"]):
        stop_loss = float(decision["stop_loss"])
        take_profit = float(decision["take_profit"])
    else:
        atr = float(entry_row["atr14"]) if not pd.isna(entry_row["atr14"]) else 0.0
        if atr <= 0:
            return None
        if side == SignalSide.BUY:
            stop_loss = entry_price - stop_atr * atr
            take_profit = entry_price + target_atr * atr
        else:
            stop_loss = entry_price + stop_atr * atr
            take_profit = entry_price - target_atr * atr

    trade = Trade(
        trade_id="audit",
        symbol=decision["symbol"],
        side=side,
        entry_time=timestamp.to_pydatetime(),
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        size=1.0,
        risk_amount=0.0,
        confidence=float(decision["confidence"]),
        strategy_ids=json.loads(decision["contributors_json"]),
        reason=str(decision["reason"]),
    )
    future = entry.iloc[idx:]
    for _, candle in future.iterrows():
        outcome = _hit_outcome(trade, candle)
        if outcome is None:
            continue
        exit_price, outcome_label = outcome
        pnl = _pnl(trade, exit_price)
        return {
            "decision_timestamp": decision["timestamp"],
            "symbol": decision["symbol"],
            "side": trade.side.value,
            "confidence": float(decision["confidence"]),
            "entry_price": float(entry_price),
            "stop_loss": float(stop_loss),
            "take_profit": float(take_profit),
            "outcome": outcome_label,
            "exit_time": candle["timestamp"].isoformat(),
            "exit_price": float(exit_price),
            "pnl": float(pnl),
            "warning_score": _extract_metric(str(decision["reason"]), WARNING_RE),
            "supportive_score": _extract_metric(str(decision["reason"]), SUPPORT_RE),
            "strategy_ids": json.loads(decision["contributors_json"]),
            "reason": str(decision["reason"]),
        }
    last_row = future.iloc[-1]
    last_close = float(last_row["close"])
    return {
        "decision_timestamp": decision["timestamp"],
        "symbol": decision["symbol"],
        "side": trade.side.value,
        "confidence": float(decision["confidence"]),
        "entry_price": float(entry_price),
        "stop_loss": float(stop_loss),
        "take_profit": float(take_profit),
        "outcome": "open_end",
        "exit_time": last_row["timestamp"].isoformat(),
        "exit_price": float(last_close),
        "pnl": float(_pnl(trade, last_close)),
        "warning_score": _extract_metric(str(decision["reason"]), WARNING_RE),
        "supportive_score": _extract_metric(str(decision["reason"]), SUPPORT_RE),
        "strategy_ids": json.loads(decision["contributors_json"]),
        "reason": str(decision["reason"]),
    }


def _forward_gate_detail(decision: pd.Series, trades: pd.DataFrame) -> dict[str, Any] | None:
    reason = str(decision["reason"])
    timestamp = str(decision["timestamp"])
    symbol = str(decision["symbol"])
    matched_trade = _match_trade_for_decision(decision, trades)
    if "Decision-support gate blocked entry" in reason:
        action = "gate_blocked"
    elif matched_trade is not None:
        action = "gate_allowed"
    elif str(decision["side"]) in {"buy", "sell"}:
        action = "risk_blocked"
    else:
        action = "model_skip"
    outcome = matched_trade["outcome"] if matched_trade is not None and pd.notna(matched_trade["outcome"]) else ("pending" if action == "gate_allowed" else None)
    pnl = float(matched_trade["pnl"]) if matched_trade is not None and pd.notna(matched_trade["pnl"]) else None
    return {
        "decision_timestamp": timestamp,
        "symbol": symbol,
        "action": action,
        "side": str(decision["side"]),
        "confidence": float(decision["confidence"]),
        "regime": _extract_text_metric(reason, REGIME_RE),
        "shock_delta": _extract_metric(reason, SHOCK_RE),
        "shock_tags": _extract_text_metric(reason, SHOCK_TAGS_RE),
        "warning_score": _extract_metric(reason, WARNING_RE),
        "supportive_score": _extract_metric(reason, SUPPORT_RE),
        "min_conf": _extract_metric(reason, MIN_CONF_RE),
        "min_expected_r": _extract_metric(reason, MIN_EXP_R_RE),
        "outcome": outcome,
        "pnl": pnl,
        "reason": reason,
    }


def _match_trade_for_decision(decision: pd.Series, trades: pd.DataFrame) -> pd.Series | None:
    if trades.empty:
        return None
    matches = trades[
        (trades["symbol"] == decision["symbol"])
        & (trades["entry_time"] == decision["timestamp"])
    ]
    if matches.empty:
        return None
    return matches.iloc[-1]


def _hit_outcome(trade: Trade, candle: pd.Series) -> tuple[float, str] | None:
    high = float(candle["high"])
    low = float(candle["low"])
    if trade.side == SignalSide.BUY:
        if low <= trade.stop_loss:
            return trade.stop_loss, "sl"
        if high >= trade.take_profit:
            return trade.take_profit, "tp"
        return None
    if high >= trade.stop_loss:
        return trade.stop_loss, "sl"
    if low <= trade.take_profit:
        return trade.take_profit, "tp"
    return None


def _pnl(trade: Trade, exit_price: float) -> float:
    if trade.side == SignalSide.BUY:
        return exit_price - trade.entry_price
    return trade.entry_price - exit_price


def _extract_metric(text: str, pattern: re.Pattern[str]) -> float | None:
    match = pattern.search(text)
    return float(match.group(1)) if match else None


def _extract_text_metric(text: str, pattern: re.Pattern[str]) -> str | None:
    match = pattern.search(text)
    return str(match.group(1)) if match else None

