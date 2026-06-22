from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

import pandas as pd

from .llm import LlmClient
from .storage import Storage


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def build_trade_journal(storage: Storage) -> int:
    trades = pd.read_sql_query("SELECT * FROM trades ORDER BY entry_time", storage.conn)
    if trades.empty:
        return 0
    decisions = pd.read_sql_query("SELECT * FROM agent_decisions ORDER BY timestamp", storage.conn)
    signals = pd.read_sql_query("SELECT * FROM strategy_signals ORDER BY timestamp", storage.conn)

    built = 0
    for _, trade in trades.iterrows():
        decision = _find_matching_decision(decisions, trade)
        trade_signals = _find_matching_signals(signals, trade)
        record = _journal_record_from_trade(trade, decision, trade_signals)
        storage.save_journal_record(record)
        built += 1
    storage.commit()
    return built


def sync_wiki(storage: Storage, llm_client: LlmClient | None = None) -> dict[str, int]:
    journal = pd.read_sql_query("SELECT * FROM trade_journal ORDER BY entry_time", storage.conn)
    if journal.empty:
        storage.replace_wiki_notes("trade_summary", [])
        storage.replace_wiki_notes("daily_summary", [])
        storage.replace_wiki_notes("strategy_memo", [])
        storage.replace_wiki_notes("pattern_note", [])
        storage.commit()
        return {"trade_summary": 0, "daily_summary": 0, "strategy_memo": 0, "pattern_note": 0}

    trade_notes = [_trade_summary_note(row) for _, row in journal.iterrows()]
    daily_notes = _daily_summary_notes(journal, llm_client=llm_client)
    strategy_notes = _strategy_memo_notes(journal, llm_client=llm_client)
    pattern_notes = _pattern_notes(journal, llm_client=llm_client)
    storage.replace_wiki_notes("trade_summary", trade_notes)
    storage.replace_wiki_notes("daily_summary", daily_notes)
    storage.replace_wiki_notes("strategy_memo", strategy_notes)
    storage.replace_wiki_notes("pattern_note", pattern_notes)
    storage.commit()
    return {
        "trade_summary": len(trade_notes),
        "daily_summary": len(daily_notes),
        "strategy_memo": len(strategy_notes),
        "pattern_note": len(pattern_notes),
    }


def search_wiki(storage: Storage, query: str, limit: int = 10) -> list[dict[str, Any]]:
    notes = pd.read_sql_query("SELECT * FROM wiki_notes ORDER BY created_at DESC", storage.conn)
    if notes.empty:
        return []
    query_tokens = _tokens(query)
    results: list[dict[str, Any]] = []
    for _, row in notes.iterrows():
        haystack = " ".join(
            [
                str(row["title"]),
                str(row["content"]),
                " ".join(json.loads(row["tags_json"])),
                " ".join(json.loads(row["source_refs_json"])),
            ]
        )
        score = _search_score(query_tokens, _tokens(haystack)) + float(row["evidence_score"]) * 0.05
        if score <= 0:
            continue
        results.append(
            {
                "id": int(row["id"]),
                "note_type": row["note_type"],
                "title": row["title"],
                "content": row["content"],
                "score": round(score, 3),
                "tags": json.loads(row["tags_json"]),
            }
        )
    return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


def retrieve_decision_support_context(
    storage: Storage,
    query: str,
    *,
    strategy_ids: list[str] | None = None,
    session: str | None = None,
    limit: int = 5,
    llm_client: LlmClient | None = None,
) -> dict[str, Any]:
    notes = pd.read_sql_query("SELECT * FROM wiki_notes ORDER BY created_at DESC", storage.conn)
    if notes.empty:
        return {"query": query, "matches": [], "summary": "No wiki notes available.", "warning_score": 0.0}
    candidates = _rank_candidates(notes, query, strategy_ids=strategy_ids or [], session=session)
    top_n = candidates[: max(limit, getattr(getattr(llm_client, "config", None), "rerank_top_n", limit))]
    if llm_client and llm_client.is_available and top_n and llm_client.config.rerank_enabled:
        top_n = _llm_rerank(llm_client, query, top_n, strategy_ids or [], session, limit)
    matches = top_n[:limit]
    summary = _build_support_summary(query, matches, llm_client=llm_client, strategy_ids=strategy_ids or [], session=session)
    warning_score = _warning_score(matches)
    supportive_score = _supportive_score(matches)
    return {
        "query": query,
        "matches": matches,
        "summary": summary,
        "warning_score": warning_score,
        "supportive_score": supportive_score,
    }


def persist_analysis_notes(storage: Storage, note_type: str, findings: list[dict[str, Any]]) -> int:
    notes = [
        {
            "note_type": note_type,
            "title": item["title"],
            "content": item.get("summary", item.get("content", "")),
            "tags": [note_type],
            "source_refs": item.get("source_refs", []),
            "evidence_score": item.get("evidence_score", 0.0),
        }
        for item in findings
    ]
    storage.replace_wiki_notes(note_type, notes)
    storage.commit()
    return len(notes)


def review_backtest(storage: Storage) -> list[dict[str, Any]]:
    trades = pd.read_sql_query("SELECT * FROM trades ORDER BY entry_time", storage.conn)
    if trades.empty:
        return []
    closed = trades[trades["outcome"].isin(["tp", "sl", "open_end"])].copy()
    if closed.empty:
        return []
    pnl = closed["pnl"].astype(float)
    tp_count = int((closed["outcome"] == "tp").sum())
    sl_count = int((closed["outcome"] == "sl").sum())
    open_end_count = int((closed["outcome"] == "open_end").sum())
    win_rate = tp_count / max(1, tp_count + sl_count)
    expectancy = float(pnl.mean())
    max_dd = _max_drawdown(pnl.cumsum())
    findings = [
        {
            "title": "Backtest overview",
            "summary": f"Closed trades={len(closed)}, tp={tp_count}, sl={sl_count}, open_end={open_end_count}, expectancy={expectancy:.2f}, max_drawdown={max_dd:.2f}.",
            "evidence_score": round(abs(expectancy) + win_rate, 3),
        }
    ]
    if win_rate < 0.5:
        findings.append(
            {
                "title": "Win rate below 50%",
                "summary": "Signal quality or thresholding is weak enough that the system loses more often than it wins.",
                "evidence_score": round(0.5 - win_rate, 3),
            }
        )
    if max_dd < -500:
        findings.append(
            {
                "title": "Drawdown pressure",
                "summary": "Peak-to-trough drawdown is large enough that risk caps or session filters should be reviewed.",
                "evidence_score": round(abs(max_dd) / 1000.0, 3),
            }
        )
    return findings


def review_runtime(storage: Storage) -> list[dict[str, Any]]:
    runtime = pd.read_sql_query("SELECT * FROM runtime_state", storage.conn)
    events = pd.read_sql_query("SELECT * FROM daemon_events ORDER BY id DESC", storage.conn)
    findings: list[dict[str, Any]] = []
    if not runtime.empty:
        state = {row["key"]: row["value"] for _, row in runtime.iterrows()}
        findings.append(
            {
                "title": "Runtime snapshot",
                "summary": f"paper_symbol={state.get('paper_symbol')}, last_processed={state.get('last_processed_timestamp')}, equity={state.get('equity')}, halted={state.get('trading_halted') == '1'}.",
                "evidence_score": 0.5,
            }
        )
    if not events.empty:
        messages = events["message"].astype(str).tolist()
        spread_skips = sum("Spread exceeds configured limit" in message for message in messages)
        if spread_skips:
            findings.append(
                {
                    "title": "Spread guard activity",
                    "summary": f"Recent runtime events show {spread_skips} spread-guard rejections. This setup may be too sensitive to live broker conditions.",
                    "evidence_score": float(spread_skips),
                }
            )
        if any("Symbol changed" in message for message in messages):
            findings.append(
                {
                    "title": "Symbol transition detected",
                    "summary": "Paper runtime reset state after broker symbol mapping changed. Verify continuity before comparing forward results.",
                    "evidence_score": 1.0,
                }
            )
    return findings


def propose_optimization(storage: Storage) -> list[dict[str, Any]]:
    journal = pd.read_sql_query("SELECT * FROM trade_journal ORDER BY entry_time", storage.conn)
    proposals: list[dict[str, Any]] = []
    if journal.empty:
        return proposals
    losses = journal[journal["outcome"] == "sl"].copy()
    wins = journal[journal["outcome"] == "tp"].copy()
    spread_tags = journal["setup_tags_json"].astype(str).str.contains("spread_guarded", regex=False).sum()
    if len(losses) > len(wins):
        proposals.append(
            {
                "title": "Tighten decision threshold",
                "summary": "Loss count exceeds win count. Raise the meta-agent probability threshold or minimum expected R before allowing new entries.",
                "evidence_score": round((len(losses) - len(wins)) / max(1, len(journal)), 3),
            }
        )
    if spread_tags:
        proposals.append(
            {
                "title": "Review live spread rules",
                "summary": "Spread-related friction appears in journal tags or runtime notes. Revisit spread conversion, allowed sessions, or max spread points for paper mode.",
                "evidence_score": round(spread_tags / max(1, len(journal)), 3),
            }
        )
    session_losses = _session_loss_bias(journal)
    for session, ratio in session_losses.items():
        if ratio > 0.6:
            proposals.append(
                {
                    "title": f"Reduce exposure during {session}",
                    "summary": f"{session} trades are skewed toward SL outcomes. Consider a session filter or separate threshold profile.",
                    "evidence_score": round(ratio, 3),
                }
            )
    if not proposals:
        proposals.append(
            {
                "title": "Preserve current threshold profile",
                "summary": "Journal outcomes are currently favorable. Keep the present threshold/risk profile and focus on collecting more forward-paper evidence before retuning.",
                "evidence_score": 0.5,
            }
        )
    return proposals


def _find_matching_decision(decisions: pd.DataFrame, trade: pd.Series) -> pd.Series | None:
    if decisions.empty:
        return None
    matches = decisions[
        (decisions["symbol"] == trade["symbol"])
        & (decisions["timestamp"] == trade["entry_time"])
    ]
    if matches.empty:
        return None
    return matches.iloc[-1]


def _find_matching_signals(signals: pd.DataFrame, trade: pd.Series) -> pd.DataFrame:
    if signals.empty:
        return signals.iloc[0:0]
    return signals[(signals["symbol"] == trade["symbol"]) & (signals["timestamp"] == trade["entry_time"])].copy()


def _journal_record_from_trade(trade: pd.Series, decision: pd.Series | None, signals: pd.DataFrame) -> dict[str, Any]:
    strategy_ids = json.loads(trade["strategy_ids_json"])
    contributors = json.loads(decision["contributors_json"]) if decision is not None else strategy_ids
    blockers = json.loads(decision["blocked_by_json"]) if decision is not None else []
    entry_time = datetime.fromisoformat(trade["entry_time"])
    exit_time = datetime.fromisoformat(trade["exit_time"]) if pd.notna(trade["exit_time"]) and trade["exit_time"] else None
    holding_minutes = round((exit_time - entry_time).total_seconds() / 60.0, 2) if exit_time else None
    signal_reasons = signals["reason"].astype(str).tolist() if not signals.empty else []
    entry_reason = str(trade["reason"])
    exit_reason = _exit_reason(str(trade.get("outcome") or "pending"))
    session = _session_for_hour(entry_time.hour)
    setup_tags = _setup_tags(trade, decision, signals)
    market_tags = _market_regime_tags(signals)
    review_summary = _trade_summary_text(
        trade["symbol"],
        trade["side"],
        session,
        strategy_ids,
        trade.get("outcome"),
        float(trade["pnl"]),
        entry_reason,
    )
    return {
        "trade_id": trade["trade_id"],
        "symbol": trade["symbol"],
        "side": trade["side"],
        "entry_time": trade["entry_time"],
        "exit_time": trade["exit_time"] if pd.notna(trade["exit_time"]) else None,
        "outcome": trade["outcome"] if pd.notna(trade["outcome"]) else None,
        "pnl": float(trade["pnl"]),
        "confidence": float(trade["confidence"]),
        "strategy_ids": strategy_ids,
        "contributors": contributors,
        "blockers": blockers,
        "session": session,
        "holding_minutes": holding_minutes,
        "setup_tags": setup_tags,
        "market_regime_tags": market_tags,
        "entry_reason": entry_reason,
        "exit_reason": exit_reason,
        "review_summary": review_summary,
        "evidence": {
            "signal_reasons": signal_reasons,
            "decision_reason": str(decision["reason"]) if decision is not None else "",
            "strategy_count": len(strategy_ids),
        },
    }


def _trade_summary_note(row: pd.Series) -> dict[str, Any]:
    return {
        "note_type": "trade_summary",
        "title": f"Trade {row['trade_id']} {row['outcome'] or 'open'}",
        "content": row["review_summary"],
        "tags": json.loads(row["setup_tags_json"]) + json.loads(row["market_regime_tags_json"]),
        "source_refs": [row["trade_id"], str(row["entry_time"])],
        "evidence_score": abs(float(row["pnl"])) + float(row["confidence"]),
    }


def _daily_summary_notes(journal: pd.DataFrame, llm_client: LlmClient | None = None) -> list[dict[str, Any]]:
    work = journal.copy()
    work["trade_date"] = pd.to_datetime(work["entry_time"]).dt.date.astype(str)
    notes: list[dict[str, Any]] = []
    for day, day_df in work.groupby("trade_date"):
        outcomes = Counter(day_df["outcome"].fillna("pending").tolist())
        total_pnl = float(day_df["pnl"].astype(float).sum())
        top_strategies = _top_terms(day_df["strategy_ids_json"])
        deterministic = f"{day}: trades={len(day_df)}, pnl={total_pnl:.2f}, tp={outcomes.get('tp', 0)}, sl={outcomes.get('sl', 0)}, open_end={outcomes.get('open_end', 0)}, top_strategies={', '.join(top_strategies[:3]) or 'n/a'}."
        content = deterministic
        if llm_client and llm_client.is_available:
            content = _llm_json_summary(
                llm_client,
                "Summarize one trading day into a concise operational review with strengths, weaknesses, and context. Stay factual and grounded in provided metrics.",
                f"Day: {day}\nSummary metrics: {deterministic}\nTrade excerpts:\n" + "\n".join(day_df["review_summary"].astype(str).head(8).tolist()),
                fallback=deterministic,
            )
        notes.append(
            {
                "note_type": "daily_summary",
                "title": f"Daily summary {day}",
                "content": content,
                "tags": ["daily_summary", day],
                "source_refs": day_df["trade_id"].astype(str).tolist(),
                "evidence_score": abs(total_pnl),
            }
        )
    return notes


def _strategy_memo_notes(journal: pd.DataFrame, llm_client: LlmClient | None = None) -> list[dict[str, Any]]:
    by_strategy: dict[str, list[pd.Series]] = defaultdict(list)
    for _, row in journal.iterrows():
        for strategy in json.loads(row["strategy_ids_json"]):
            by_strategy[strategy].append(row)
    notes: list[dict[str, Any]] = []
    for strategy, rows in by_strategy.items():
        outcomes = Counter((row["outcome"] or "pending") for row in rows)
        pnl = sum(float(row["pnl"]) for row in rows)
        win_rate = outcomes.get("tp", 0) / max(1, outcomes.get("tp", 0) + outcomes.get("sl", 0))
        deterministic = f"{strategy}: trades={len(rows)}, pnl={pnl:.2f}, tp={outcomes.get('tp', 0)}, sl={outcomes.get('sl', 0)}, win_rate={win_rate:.2%}."
        content = deterministic
        if llm_client and llm_client.is_available:
            trade_excerpts = "\n".join(str(row["review_summary"]) for row in rows[:8])
            content = _llm_json_summary(
                llm_client,
                "Write a short strategy memo from trading journal evidence. Highlight where the strategy works, where it struggles, and one caution. Stay concise.",
                f"Strategy: {strategy}\nMetrics: {deterministic}\nTrade excerpts:\n{trade_excerpts}",
                fallback=deterministic,
            )
        notes.append(
            {
                "note_type": "strategy_memo",
                "title": f"Strategy memo {strategy}",
                "content": content,
                "tags": ["strategy_memo", strategy],
                "source_refs": [str(row["trade_id"]) for row in rows],
                "evidence_score": len(rows) * max(0.1, win_rate),
            }
        )
    return notes


def _pattern_notes(journal: pd.DataFrame, llm_client: LlmClient | None = None) -> list[dict[str, Any]]:
    tags_to_rows: dict[str, list[pd.Series]] = defaultdict(list)
    for _, row in journal.iterrows():
        for tag in json.loads(row["setup_tags_json"]) + json.loads(row["market_regime_tags_json"]):
            tags_to_rows[tag].append(row)
    notes: list[dict[str, Any]] = []
    for tag, rows in tags_to_rows.items():
        if len(rows) < 2:
            continue
        outcomes = Counter((row["outcome"] or "pending") for row in rows)
        pnl = sum(float(row["pnl"]) for row in rows)
        direction = "works" if pnl > 0 else "struggles"
        deterministic = f"Pattern `{tag}` appears in {len(rows)} trades and currently {direction}: pnl={pnl:.2f}, tp={outcomes.get('tp', 0)}, sl={outcomes.get('sl', 0)}."
        content = deterministic
        if llm_client and llm_client.is_available:
            trade_excerpts = "\n".join(str(row["review_summary"]) for row in rows[:8])
            content = _llm_json_summary(
                llm_client,
                "Write a short pattern note from trading evidence. State whether the pattern is favorable, unfavorable, or mixed, and why.",
                f"Pattern tag: {tag}\nMetrics: {deterministic}\nTrade excerpts:\n{trade_excerpts}",
                fallback=deterministic,
            )
        notes.append(
            {
                "note_type": "pattern_note",
                "title": f"Pattern {tag}",
                "content": content,
                "tags": ["pattern_note", tag],
                "source_refs": [str(row["trade_id"]) for row in rows],
                "evidence_score": len(rows) + abs(pnl) * 0.1,
            }
        )
    return notes


def _session_for_hour(hour: int) -> str:
    if 0 <= hour < 7:
        return "asia"
    if 7 <= hour < 13:
        return "london"
    if 13 <= hour < 21:
        return "new_york"
    return "after_hours"


def _setup_tags(trade: pd.Series, decision: pd.Series | None, signals: pd.DataFrame) -> list[str]:
    tags = {trade["side"], trade.get("outcome") or "pending", _session_for_hour(datetime.fromisoformat(trade["entry_time"]).hour)}
    if float(trade["confidence"]) >= 0.7:
        tags.add("high_confidence")
    else:
        tags.add("low_confidence")
    reason = str(trade["reason"]).lower()
    if "spread exceeds configured limit" in reason:
        tags.add("spread_guarded")
    for strategy in json.loads(trade["strategy_ids_json"]):
        tags.add(f"strategy:{strategy}")
    if decision is not None and decision["side"] == "none":
        tags.add("decision_skip")
    if not signals.empty and any("breakout" in str(item).lower() for item in signals["reason"].tolist()):
        tags.add("breakout_context")
    if not signals.empty and any("fibonacci" in str(item).lower() for item in signals["reason"].tolist()):
        tags.add("fib_context")
    return sorted(tags)


def _market_regime_tags(signals: pd.DataFrame) -> list[str]:
    tags: set[str] = set()
    if signals.empty:
        return []
    reasons = " ".join(signals["reason"].astype(str).tolist()).lower()
    if "trend" in reasons:
        tags.add("trend")
    if "mean reversion" in reasons or "reversion" in reasons:
        tags.add("mean_reversion")
    if "breakout" in reasons:
        tags.add("breakout")
    if "session" in reasons:
        tags.add("session_sensitive")
    return sorted(tags)


def _trade_summary_text(symbol: str, side: str, session: str, strategies: list[str], outcome: str | None, pnl: float, entry_reason: str) -> str:
    status = outcome or "open"
    return f"{symbol} {side} during {session} with strategies={', '.join(strategies)} ended as {status} with pnl={pnl:.2f}. Entry reason: {entry_reason}"


def _exit_reason(outcome: str) -> str:
    return {
        "tp": "Take profit reached.",
        "sl": "Stop loss reached.",
        "open_end": "Trade remained open until evaluation ended.",
    }.get(outcome, "Trade is still open.")


def _search_score(query_tokens: set[str], hay_tokens: set[str]) -> float:
    if not query_tokens or not hay_tokens:
        return 0.0
    overlap = len(query_tokens & hay_tokens)
    return overlap / math.sqrt(len(query_tokens) * len(hay_tokens))


def _rank_candidates(notes: pd.DataFrame, query: str, *, strategy_ids: list[str], session: str | None) -> list[dict[str, Any]]:
    query_tokens = _tokens(query)
    ranked: list[dict[str, Any]] = []
    for _, row in notes.iterrows():
        tags = json.loads(row["tags_json"])
        source_refs = json.loads(row["source_refs_json"])
        haystack = " ".join([str(row["title"]), str(row["content"]), " ".join(tags), " ".join(source_refs)])
        token_score = _search_score(query_tokens, _tokens(haystack))
        tag_bonus = 0.0
        if strategy_ids:
            tag_bonus += sum(0.25 for sid in strategy_ids if sid in tags or f"strategy:{sid}" in tags)
        if session and session in tags:
            tag_bonus += 0.2
        recency_bonus = min(0.2, int(row["id"]) / max(1.0, float(notes["id"].max())) * 0.2)
        evidence_bonus = min(0.6, float(row["evidence_score"]) * 0.01)
        total = token_score + tag_bonus + recency_bonus + evidence_bonus
        if total <= 0:
            continue
        ranked.append(
            {
                "id": int(row["id"]),
                "note_type": row["note_type"],
                "title": row["title"],
                "content": row["content"],
                "tags": tags,
                "source_refs": source_refs,
                "score": round(total, 3),
            }
        )
    return sorted(ranked, key=lambda item: item["score"], reverse=True)


def _llm_rerank(llm_client: LlmClient, query: str, candidates: list[dict[str, Any]], strategy_ids: list[str], session: str | None, limit: int) -> list[dict[str, Any]]:
    payload = []
    for item in candidates:
        payload.append(
            {
                "id": item["id"],
                "title": item["title"],
                "note_type": item["note_type"],
                "tags": item["tags"],
                "content": item["content"][:800],
            }
        )
    prompt = (
        f"Query: {query}\n"
        f"Strategies: {strategy_ids}\n"
        f"Session: {session}\n"
        "Rank the candidate notes by relevance for trading decision support. "
        "Return only a JSON array of note ids ordered best to worst.\n"
        f"Candidates:\n{json.dumps(payload, ensure_ascii=True)}"
    )
    try:
        response = llm_client.generate_json(
            "You are a retrieval reranker. Return JSON only in the shape {\"ranked_ids\":[1,2,3]}.",
            prompt,
            temperature=0.0,
        )
        if isinstance(response, dict):
            ordered_ids = response.get("ranked_ids", [])
        elif isinstance(response, list):
            ordered_ids = response
        else:
            ordered_ids = []
    except Exception:
        return candidates[:limit]
    by_id = {item["id"]: item for item in candidates}
    reranked = [by_id[item_id] for item_id in ordered_ids if item_id in by_id]
    leftovers = [item for item in candidates if item["id"] not in ordered_ids]
    return reranked + leftovers


def _build_support_summary(query: str, matches: list[dict[str, Any]], *, llm_client: LlmClient | None, strategy_ids: list[str], session: str | None) -> str:
    if not matches:
        return "No related journal evidence found."
    deterministic = " | ".join(f"{item['title']}: {item['content']}" for item in matches[:3])
    if llm_client and llm_client.is_available:
        return _llm_json_summary(
            llm_client,
            "Create a concise trading decision support brief from retrieved notes. Mention one supportive pattern and one caution if present.",
            f"Query: {query}\nStrategies: {strategy_ids}\nSession: {session}\nRetrieved notes:\n" + "\n".join(
                f"- {item['title']} [{item['note_type']}] {item['content']}" for item in matches[:5]
            ),
            fallback=deterministic,
        )
    return deterministic


def _warning_score(matches: list[dict[str, Any]]) -> float:
    warnings = 0.0
    for item in matches:
        text = f"{item['title']} {item['content']}".lower()
        if any(word in text for word in ["struggle", "caution", "loss", "sl", "unfavorable", "reject", "drawdown"]):
            warnings += 1.0
    return round(min(1.0, warnings / max(1, len(matches))), 3)


def _supportive_score(matches: list[dict[str, Any]]) -> float:
    supports = 0.0
    for item in matches:
        text = f"{item['title']} {item['content']}".lower()
        if any(word in text for word in ["works", "favorable", "support", "tp", "strength", "positive"]):
            supports += 1.0
    return round(min(1.0, supports / max(1, len(matches))), 3)


def _llm_summarize(llm_client: LlmClient, system_prompt: str, user_prompt: str, *, fallback: str, temperature: float = 0.2) -> str:
    try:
        text = llm_client.generate_text(system_prompt, user_prompt, temperature=temperature)
        return text or fallback
    except Exception:
        return fallback


def _llm_json_summary(llm_client: LlmClient, system_prompt: str, user_prompt: str, *, fallback: str) -> str:
    try:
        response = llm_client.generate_json(
            system_prompt + " Return JSON only in the shape {\"summary\":\"...\"}.",
            user_prompt,
            temperature=0.1,
        )
        if isinstance(response, dict) and isinstance(response.get("summary"), str) and response["summary"].strip():
            return response["summary"].strip()
        return fallback
    except Exception:
        return fallback


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text)}


def _top_terms(series: pd.Series) -> list[str]:
    counter: Counter[str] = Counter()
    for raw in series:
        for item in json.loads(raw):
            counter[str(item)] += 1
    return [term for term, _ in counter.most_common()]


def _max_drawdown(cumulative: pd.Series) -> float:
    peak = cumulative.cummax()
    drawdown = cumulative - peak
    return float(drawdown.min()) if not drawdown.empty else 0.0


def _session_loss_bias(journal: pd.DataFrame) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for session, rows in journal.groupby("session"):
        outcomes = rows["outcome"].fillna("pending")
        closed = outcomes.isin(["tp", "sl"])
        if not closed.any():
            continue
        ratios[session] = float((outcomes[closed] == "sl").mean())
    return ratios

