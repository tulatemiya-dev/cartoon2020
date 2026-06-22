from __future__ import annotations

from collections import defaultdict

from .models import AgentDecision, SignalSide, StrategySignal


class CentralAgent:
    def __init__(self, min_confidence: float = 0.58):
        self.min_confidence = min_confidence

    def decide(self, symbol: str, signals: list[StrategySignal], strategy_scores: dict[str, int]) -> AgentDecision:
        if not signals:
            raise ValueError("CentralAgent.decide requires at least one signal.")

        timestamp = signals[0].timestamp
        blocks = [s for s in signals if s.side == SignalSide.BLOCK]
        if blocks:
            return AgentDecision(
                timestamp,
                symbol,
                SignalSide.NONE,
                0.0,
                None,
                None,
                None,
                "Trade blocked by risk filter.",
                [],
                [b.strategy_id for b in blocks],
            )

        directional = [s for s in signals if s.side in {SignalSide.BUY, SignalSide.SELL}]
        if not directional:
            return AgentDecision(timestamp, symbol, SignalSide.NONE, 0.0, None, None, None, "No directional strategy signals.", [])

        score_by_side: dict[SignalSide, float] = defaultdict(float)
        weighted_signals: list[tuple[StrategySignal, float]] = []
        for signal in directional:
            score = strategy_scores.get(signal.strategy_id, 0)
            weight = max(0.25, 1.0 + score * 0.1)
            weighted = signal.confidence * weight
            score_by_side[signal.side] += weighted
            weighted_signals.append((signal, weighted))

        buy_score = score_by_side[SignalSide.BUY]
        sell_score = score_by_side[SignalSide.SELL]
        side = SignalSide.BUY if buy_score >= sell_score else SignalSide.SELL
        winning_total = max(buy_score, sell_score)
        all_total = buy_score + sell_score
        confidence = winning_total / all_total if all_total else 0.0

        contributors = [(s, w) for s, w in weighted_signals if s.side == side]
        weighted_sum = sum(w for _, w in contributors)
        if confidence < self.min_confidence or weighted_sum <= 0:
            return AgentDecision(timestamp, symbol, SignalSide.NONE, confidence, None, None, None, "Weighted confidence below threshold.", [s.strategy_id for s, _ in contributors])

        entry = sum((s.entry_price or 0.0) * w for s, w in contributors) / weighted_sum
        stop = sum((s.stop_loss or 0.0) * w for s, w in contributors) / weighted_sum
        target = sum((s.take_profit or 0.0) * w for s, w in contributors) / weighted_sum
        reason = f"Weighted vote selected {side.value}: buy={buy_score:.3f}, sell={sell_score:.3f}."
        return AgentDecision(timestamp, symbol, side, confidence, entry, stop, target, reason, [s.strategy_id for s, _ in contributors])

