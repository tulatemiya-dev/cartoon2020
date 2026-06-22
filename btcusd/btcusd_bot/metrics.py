from __future__ import annotations

import pandas as pd


def summarize_trades(trades: pd.DataFrame, starting_balance: float = 10000.0) -> dict[str, float]:
    if trades.empty:
        return {
            "trades": 0,
            "total_pnl": 0.0,
            "final_equity": starting_balance,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "max_drawdown": 0.0,
        }
    pnl = trades["pnl"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    equity = starting_balance + pnl.cumsum()
    peak = equity.cummax()
    drawdown = equity - peak
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    return {
        "trades": float(len(trades)),
        "total_pnl": float(pnl.sum()),
        "final_equity": float(starting_balance + pnl.sum()),
        "win_rate": float((pnl > 0).mean()),
        "profit_factor": gross_profit / gross_loss if gross_loss else 0.0,
        "expectancy": float(pnl.mean()),
        "max_drawdown": float(drawdown.min()),
    }

