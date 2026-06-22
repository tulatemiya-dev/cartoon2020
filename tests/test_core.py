from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from xauusd_bot.agent import CentralAgent
from xauusd_bot.models import SignalSide, StrategySignal, Trade
from xauusd_bot.storage import Storage
from xauusd_bot.ml_agent import train_meta_agent
from xauusd_bot.paper_runtime import PaperTrader
from xauusd_bot.config import AccountConfig, ExecutionConfig
from xauusd_bot.risk import RiskManager, RiskState
from xauusd_bot.models import AgentDecision
from xauusd_bot.data import load_mt5_csv
from xauusd_bot.dataset import _adaptive_label_params, feature_columns
from xauusd_bot.journal import build_trade_journal, propose_optimization, review_backtest, review_runtime, search_wiki, sync_wiki
from xauusd_bot.journal import retrieve_decision_support_context
from xauusd_bot.llm import LlmClient, load_dotenv, load_llm_config
from xauusd_bot.mt5_adapter import Mt5Adapter
from xauusd_bot.cli import _runtime_health_status
from xauusd_bot.ops import bootstrap_knowledge, build_prelive_report, freeze_profile
from xauusd_bot.scenario import apply_overlay, assess_market_shock, build_scenario_catalog, classify_regime
from xauusd_bot.audit import audit_forward_gate
from xauusd_bot.notifier import format_message, notify_telegram, telegram_status


def make_signal(strategy_id: str, side: SignalSide, confidence: float) -> StrategySignal:
    return StrategySignal(
        strategy_id=strategy_id,
        symbol="XAUUSD",
        timeframe="M5",
        timestamp=datetime(2026, 1, 1),
        side=side,
        confidence=confidence,
        entry_price=2000.0,
        stop_loss=1998.0 if side == SignalSide.BUY else 2002.0,
        take_profit=2004.0 if side == SignalSide.BUY else 1996.0,
        reason="test",
        features={},
    )


def test_weighted_vote_selects_stronger_side():
    agent = CentralAgent(min_confidence=0.55)
    decision = agent.decide(
        "XAUUSD",
        [
            make_signal("trend_following", SignalSide.BUY, 0.7),
            make_signal("breakout", SignalSide.BUY, 0.6),
            make_signal("mean_reversion_rsi", SignalSide.SELL, 0.4),
        ],
        {"trend_following": 3},
    )
    assert decision.side == SignalSide.BUY
    assert decision.contributing_strategy_ids == ["trend_following", "breakout"]


def test_block_signal_vetoes_trade():
    agent = CentralAgent(min_confidence=0.55)
    block = make_signal("news_risk_filter", SignalSide.BLOCK, 1.0)
    decision = agent.decide("XAUUSD", [make_signal("trend_following", SignalSide.BUY, 0.8), block], {})
    assert decision.side == SignalSide.NONE
    assert decision.blocked_by == ["news_risk_filter"]


def test_storage_scores_tp_and_sl(tmp_path):
    storage = Storage(tmp_path / "bot.sqlite")
    trade = Trade(
        trade_id="t1",
        symbol="XAUUSD",
        side=SignalSide.BUY,
        entry_time=datetime(2026, 1, 1),
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        size=1.0,
        risk_amount=100.0,
        confidence=0.7,
        strategy_ids=["trend_following", "breakout"],
        reason="test",
        exit_time=datetime(2026, 1, 1, 1),
        exit_price=2004.0,
        outcome="tp",
        pnl=4.0,
    )
    storage.update_scores_for_trade(trade)
    storage.commit()
    assert storage.get_strategy_scores() == {"trend_following": 1, "breakout": 1}
    storage.close()


def test_train_meta_agent_small_dataset():
    import pandas as pd

    dataset = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=9, freq="5min"),
            "feature_a": [0, 1, 2, 0, 1, 2, 0, 1, 2],
            "feature_b": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "label": ["skip", "buy", "sell", "skip", "buy", "sell", "skip", "buy", "sell"],
            "buy_r": [0, 1.5, -1, 0, 1.5, -1, 0, 1.5, -1],
            "sell_r": [0, -1, 1.5, 0, -1, 1.5, 0, -1, 1.5],
        }
    )
    model, _ = train_meta_agent(dataset, {"_suppress_report": True, "max_iter": 5})
    side, confidence, probabilities, _ = model.predict_decision(dataset.iloc[0])
    assert side in {"buy", "sell", "skip"}
    assert 0.0 <= confidence <= 1.0
    assert probabilities


def test_risk_manager_caps_position_and_daily_trades():
    risk = RiskManager(
        AccountConfig(10000.0, 1.0, 3.0, 1),
        ExecutionConfig(
            min_agent_confidence=0.6,
            min_stop_distance=0.5,
            max_spread_points=80,
            max_position_size=10.0,
            max_daily_trades=1,
            fixed_reference_equity=10000.0,
        ),
    )
    decision = AgentDecision(
        timestamp=datetime(2026, 1, 1),
        symbol="XAUUSD",
        side=SignalSide.BUY,
        confidence=0.8,
        entry_price=2000.0,
        stop_loss=1999.0,
        take_profit=2002.0,
        reason="test",
        contributing_strategy_ids=["ml_meta_agent"],
    )
    allowed, size, risk_amount, _ = risk.size_trade(decision, RiskState(equity=10000.0), spread=20)
    assert allowed
    assert size == 10.0
    assert risk_amount == 10.0
    blocked, *_ = risk.size_trade(decision, RiskState(equity=10000.0, daily_trade_count=1), spread=20)
    assert not blocked


def test_risk_manager_allows_disabling_daily_loss_limit():
    risk = RiskManager(
        AccountConfig(10000.0, 1.0, 0.0, 1),
        ExecutionConfig(
            min_agent_confidence=0.6,
            min_stop_distance=0.5,
            max_spread_points=80,
            fixed_reference_equity=10000.0,
        ),
    )
    decision = AgentDecision(
        timestamp=datetime(2026, 1, 1),
        symbol="XAUUSD",
        side=SignalSide.BUY,
        confidence=0.8,
        entry_price=2000.0,
        stop_loss=1999.0,
        take_profit=2002.0,
        reason="test",
        contributing_strategy_ids=["ml_meta_agent"],
    )
    allowed, *_ = risk.size_trade(
        decision,
        RiskState(equity=10000.0, realized_pnl_today=-500.0),
        spread=20,
    )
    assert allowed


def test_load_mt5_csv_supports_semicolon_native_schema(tmp_path):
    csv_path = tmp_path / "native.csv"
    csv_path.write_text(
        "Date;Open;High;Low;Close;Volume\n"
        "2004.06.11 07:15;384;384.1;384;384;3\n"
        "2004.06.11 07:20;384.1;384.1;383.8;383.8;3\n",
        encoding="utf-8",
    )
    df = load_mt5_csv(csv_path)
    assert len(df) == 2
    assert str(df.loc[0, "timestamp"]) == "2004-06-11 07:15:00"
    assert df.loc[1, "close"] == 383.8
    assert df.loc[0, "spread"] == 0


def test_feature_columns_keep_new_context_features():
    import pandas as pd

    df = pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00"],
            "label": ["buy"],
            "buy_r": [1.5],
            "sell_r": [-1.0],
            "raw_signals_json": ["[]"],
            "H4_trend_persistence": [1.0],
            "D1_swing_position_50": [0.5],
            "context_trend_consensus": [1.0],
        }
    )
    cols = feature_columns(df)
    assert "H4_trend_persistence" in cols
    assert "D1_swing_position_50" in cols
    assert "context_trend_consensus" in cols


def test_adaptive_label_params_changes_with_regime():
    horizon, stop_atr, target_atr = _adaptive_label_params(
        {
            "range_atr": 1.6,
            "compression_20_50": 0.25,
            "context_trend_consensus": 1.0,
            "signal_agreement": 4.0,
            "is_london": 1.0,
            "is_new_york": 0.0,
        },
        default_horizon=48,
        default_stop_atr=1.2,
        default_target_atr=1.8,
    )
    assert horizon >= 18
    assert stop_atr >= 1.2
    assert target_atr > 1.8
    assert (horizon, stop_atr, target_atr) != (48, 1.2, 1.8)


def test_storage_runtime_state_and_events(tmp_path):
    storage = Storage(tmp_path / "paper.sqlite")
    storage.set_state("last_processed_timestamp", "2026-01-01T00:00:00")
    storage.append_event("paper_runtime", "info", "Started.")
    storage.commit()
    assert storage.get_state("last_processed_timestamp") == "2026-01-01T00:00:00"
    events = storage.conn.execute("SELECT COUNT(*) FROM daemon_events").fetchone()[0]
    assert events == 1
    storage.close()


def test_paper_status_runtime_keys_are_persisted(tmp_path):
    storage = Storage(tmp_path / "paper.sqlite")
    storage.set_state("mt5_connect_status", "mt5_retry_recovered")
    storage.set_state("mt5_last_connect_attempt_at", "2026-01-01T00:00:00")
    storage.set_state("mt5_last_connect_ok_at", "2026-01-01T00:00:05")
    storage.set_state("mt5_last_symbol", "XAUUSD-VIP")
    storage.set_state("mt5_last_symbol_resolved_at", "2026-01-01T00:00:06")
    storage.set_state("mt5_last_connect_message", "MT5 connected after retry 2/4.")
    storage.append_event("paper_runtime", "error", "MT5 initialize IPC timeout: (-10005, 'IPC timeout') (attempt 4/4)")
    storage.commit()
    assert storage.get_state("mt5_connect_status") == "mt5_retry_recovered"
    assert storage.get_state("mt5_last_symbol") == "XAUUSD-VIP"
    events = storage.conn.execute(
        "SELECT COUNT(*) FROM daemon_events WHERE LOWER(message) LIKE '%ipc timeout%'"
    ).fetchone()[0]
    assert events == 1
    storage.close()


def test_runtime_health_status_handles_recent_and_stale_timestamps():
    recent = (datetime.utcnow()).replace(microsecond=0).isoformat()
    status, detail = _runtime_health_status(recent)
    assert status == "ok"
    assert "Fresh runtime state" in detail

    stale = (datetime.utcnow()).replace(microsecond=0) - timedelta(hours=2)
    status, detail = _runtime_health_status(stale.isoformat())
    assert status == "warning"
    assert "stale" in detail.lower()


def test_mt5_adapter_resolve_symbol_prefers_exact_or_suffix_match():
    class DummySymbol:
        def __init__(self, name, visible=True):
            self.name = name
            self.visible = visible

    class DummyMt5:
        TIMEFRAME_M5 = object()

        def symbols_get(self):
            return [DummySymbol("EURUSD"), DummySymbol("XAUUSD-VIP"), DummySymbol("XAUUSD.crp", visible=False)]

        def symbol_info(self, symbol):
            for item in self.symbols_get():
                if item.name == symbol:
                    return item
            return None

        def symbol_select(self, symbol, visible):
            return True

        def copy_rates_from_pos(self, symbol, timeframe, start_pos, count):
            return [1] if symbol in {"XAUUSD-VIP", "XAUUSD.crp"} else None

        def last_error(self):
            return (1, "Success")

    import xauusd_bot.mt5_adapter as adapter_module

    original_mt5 = adapter_module.mt5
    try:
        adapter_module.mt5 = DummyMt5()
        adapter = Mt5Adapter()
        assert adapter.resolve_symbol("XAUUSD") == "XAUUSD-VIP"
    finally:
        adapter_module.mt5 = original_mt5


def test_mt5_adapter_connect_retries_and_recovers(monkeypatch):
    class DummyMt5:
        def __init__(self):
            self.initialize_calls = 0

        def initialize(self, **kwargs):
            self.initialize_calls += 1
            return self.initialize_calls >= 3

        def login(self, login, password=None, server=None):
            return True

        def shutdown(self):
            return True

        def last_error(self):
            return (-10005, "IPC timeout")

    import xauusd_bot.mt5_adapter as adapter_module

    original_mt5 = adapter_module.mt5
    monkeypatch.setattr(adapter_module.time, "sleep", lambda seconds: None)
    try:
        adapter_module.mt5 = DummyMt5()
        adapter = Mt5Adapter()
        ok, message = adapter.connect()
        assert ok is True
        assert "after retry 3/4" in message
    finally:
        adapter_module.mt5 = original_mt5


def test_journal_build_and_wiki_search(tmp_path):
    storage = Storage(tmp_path / "journal.sqlite")
    signal = make_signal("fibonacci_retracement", SignalSide.BUY, 0.72)
    storage.save_signal(signal)
    decision = AgentDecision(
        timestamp=signal.timestamp,
        symbol="XAUUSD",
        side=SignalSide.BUY,
        confidence=0.72,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        reason="ML selected buy with fibonacci confluence.",
        contributing_strategy_ids=["fibonacci_retracement"],
        blocked_by=[],
    )
    storage.save_decision(decision)
    trade = Trade(
        trade_id="journal-1",
        symbol="XAUUSD",
        side=SignalSide.BUY,
        entry_time=signal.timestamp,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        size=1.0,
        risk_amount=50.0,
        confidence=0.72,
        strategy_ids=["fibonacci_retracement"],
        reason="ML selected buy with fibonacci confluence. Risk accepted.",
        exit_time=datetime(2026, 1, 1, 1),
        exit_price=2004.0,
        outcome="tp",
        pnl=4.0,
    )
    storage.save_trade(trade)
    storage.commit()
    assert build_trade_journal(storage) == 1
    counts = sync_wiki(storage)
    assert counts["trade_summary"] >= 1
    results = search_wiki(storage, "fibonacci buy confluence", limit=5)
    assert results
    assert any("fibonacci" in item["content"].lower() or "fib_context" in item["tags"] for item in results)
    storage.close()


def test_review_and_optimization_generate_findings(tmp_path):
    storage = Storage(tmp_path / "review.sqlite")
    trade1 = Trade(
        trade_id="r1",
        symbol="XAUUSD",
        side=SignalSide.BUY,
        entry_time=datetime(2026, 1, 1, 8),
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        size=1.0,
        risk_amount=50.0,
        confidence=0.55,
        strategy_ids=["trend_following"],
        reason="Spread exceeds configured limit after decision.",
        exit_time=datetime(2026, 1, 1, 9),
        exit_price=1998.0,
        outcome="sl",
        pnl=-2.0,
    )
    trade2 = Trade(
        trade_id="r2",
        symbol="XAUUSD",
        side=SignalSide.SELL,
        entry_time=datetime(2026, 1, 1, 14),
        entry_price=1995.0,
        stop_loss=1997.0,
        take_profit=1991.0,
        size=1.0,
        risk_amount=50.0,
        confidence=0.8,
        strategy_ids=["breakout"],
        reason="Breakout continuation.",
        exit_time=datetime(2026, 1, 1, 15),
        exit_price=1991.0,
        outcome="tp",
        pnl=4.0,
    )
    storage.save_trade(trade1)
    storage.save_trade(trade2)
    storage.append_event("paper_runtime", "info", "Skipped trade: Spread exceeds configured limit.")
    storage.commit()
    build_trade_journal(storage)
    backtest_findings = review_backtest(storage)
    runtime_findings = review_runtime(storage)
    proposals = propose_optimization(storage)
    assert backtest_findings
    assert runtime_findings
    assert proposals
    storage.close()


def test_llm_client_parses_output_text():
    captured = {}

    def fake_request(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return {"output_text": "LLM summary text"}

    import os

    os.environ["OPENAI_API_KEY"] = "test-key"
    client = LlmClient(load_llm_config({"enabled": True}), request_fn=fake_request)
    text = client.generate_text("system", "user")
    assert text == "LLM summary text"
    assert captured["url"] == "https://api.openai.com/v1/responses"


def test_retrieve_decision_support_context_uses_ranked_notes(tmp_path):
    storage = Storage(tmp_path / "support.sqlite")
    signal = make_signal("fibonacci_retracement", SignalSide.BUY, 0.8)
    storage.save_signal(signal)
    decision = AgentDecision(
        timestamp=signal.timestamp,
        symbol="XAUUSD",
        side=SignalSide.BUY,
        confidence=0.8,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        reason="Breakout with fibonacci confluence.",
        contributing_strategy_ids=["fibonacci_retracement", "breakout"],
        blocked_by=[],
    )
    storage.save_decision(decision)
    trade = Trade(
        trade_id="support-1",
        symbol="XAUUSD",
        side=SignalSide.BUY,
        entry_time=signal.timestamp,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        size=1.0,
        risk_amount=50.0,
        confidence=0.8,
        strategy_ids=["fibonacci_retracement", "breakout"],
        reason="Breakout with fibonacci confluence.",
        exit_time=datetime(2026, 1, 1, 1),
        exit_price=2004.0,
        outcome="tp",
        pnl=4.0,
    )
    storage.save_trade(trade)
    storage.commit()
    build_trade_journal(storage)
    sync_wiki(storage)
    context = retrieve_decision_support_context(
        storage,
        "XAUUSD buy breakout fibonacci",
        strategy_ids=["fibonacci_retracement", "breakout"],
        session="asia",
        limit=3,
    )
    assert context["matches"]
    assert "support" in context["summary"].lower() or "trade" in context["summary"].lower() or "pattern" in context["summary"].lower()
    storage.close()


def test_load_dotenv_sets_missing_env_only(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=abc123\nTEST_FLAG=on\n", encoding="utf-8")
    import os

    os.environ.pop("TEST_FLAG", None)
    os.environ["OPENAI_API_KEY"] = "keep-existing"
    load_dotenv(env_path)
    assert os.environ["OPENAI_API_KEY"] == "keep-existing"
    assert os.environ["TEST_FLAG"] == "on"


def test_risk_manager_blocks_on_high_warning_score():
    risk = RiskManager(
        AccountConfig(10000.0, 1.0, 3.0, 1),
        ExecutionConfig(
            min_agent_confidence=0.6,
            min_stop_distance=0.5,
            max_spread_points=80,
            decision_support_risk={
                "block_warning_score": 0.8,
                "size_scale_start": 0.5,
                "min_size_scale": 0.4,
            },
        ),
    )
    decision = AgentDecision(
        timestamp=datetime(2026, 1, 1),
        symbol="XAUUSD",
        side=SignalSide.BUY,
        confidence=0.8,
        entry_price=2000.0,
        stop_loss=1999.0,
        take_profit=2002.0,
        reason="test",
        contributing_strategy_ids=["ml_meta_agent"],
    )
    allowed, size, risk_amount, reason = risk.size_trade(decision, RiskState(equity=10000.0), spread=20, warning_score=0.9)
    assert not allowed
    assert size == 0.0
    assert risk_amount == 0.0
    assert "warning score" in reason.lower()


def test_paper_dynamic_entry_gate_blocks_low_quality_warning_signal(tmp_path):
    import types
    from xauusd_bot.config import BotConfig, StorageConfig
    from xauusd_bot.ml_agent import MetaAgentModel

    class DummyModel:
        classes_ = ["buy", "sell", "skip"]

        def predict_proba(self, x):
            return [[0.7, 0.2, 0.1]]

    config = BotConfig(
        symbol="XAUUSD",
        entry_timeframe="M5",
        context_timeframes=["M15"],
        mode="paper",
        data={},
        storage=StorageConfig(sqlite_path=tmp_path / "paper.sqlite"),
        account=AccountConfig(10000.0, 0.5, 2.0, 1),
        execution=ExecutionConfig(min_agent_confidence=0.62, min_stop_distance=0.5, max_spread_points=120),
        strategies={"breakout": True},
        ml={"model_path": "unused"},
        paper={"symbol": "XAUUSD"},
        llm={
            "enabled": False,
            "decision_support_policy": {
                "enabled": True,
                "warning_threshold_multiplier": 0.15,
                "supportive_threshold_credit": 0.0,
                "warning_expected_r_penalty": 0.10,
                "min_expected_r_floor": 0.15,
                "session_threshold_adjustments": {"london": 0.02},
            },
        },
    )
    model = MetaAgentModel(DummyModel(), ["feature_a"], ["buy", "sell", "skip"], 0.62, 0.15)
    trader = PaperTrader(config, Storage(tmp_path / "paper.sqlite"), model=model)
    row = types.SimpleNamespace()
    timestamp = __import__("pandas").Timestamp(datetime(2026, 1, 1, 8, 0))
    pd_row = __import__("pandas").Series({"timestamp": timestamp})
    side, reason = trader._apply_dynamic_entry_gate(
        "buy",
        0.70,
        "ML selected buy.",
        {"warning_score": 0.9, "supportive_score": 0.0, "summary": "caution"},
        pd_row,
    )
    assert side == "skip"
    assert "gate blocked" in reason.lower()
    trader.storage.close()


def test_paper_dynamic_entry_gate_keeps_supported_signal(tmp_path):
    import types
    from xauusd_bot.config import BotConfig, StorageConfig
    from xauusd_bot.ml_agent import MetaAgentModel

    class DummyModel:
        classes_ = ["buy", "sell", "skip"]

        def predict_proba(self, x):
            return [[0.74, 0.16, 0.10]]

    config = BotConfig(
        symbol="XAUUSD",
        entry_timeframe="M5",
        context_timeframes=["M15"],
        mode="paper",
        data={},
        storage=StorageConfig(sqlite_path=tmp_path / "paper2.sqlite"),
        account=AccountConfig(10000.0, 0.5, 2.0, 1),
        execution=ExecutionConfig(min_agent_confidence=0.62, min_stop_distance=0.5, max_spread_points=120),
        strategies={"breakout": True},
        ml={"model_path": "unused"},
        paper={"symbol": "XAUUSD"},
        llm={
            "enabled": False,
            "decision_support_policy": {
                "enabled": True,
                "warning_threshold_multiplier": 0.10,
                "supportive_threshold_credit": 0.06,
                "warning_expected_r_penalty": 0.05,
                "min_expected_r_floor": 0.15,
                "session_threshold_adjustments": {"asia": 0.00},
            },
        },
    )
    model = MetaAgentModel(DummyModel(), ["feature_a"], ["buy", "sell", "skip"], 0.62, 0.15)
    trader = PaperTrader(config, Storage(tmp_path / "paper2.sqlite"), model=model)
    timestamp = __import__("pandas").Timestamp(datetime(2026, 1, 1, 2, 0))
    pd_row = __import__("pandas").Series({"timestamp": timestamp})
    side, reason = trader._apply_dynamic_entry_gate(
        "buy",
        0.74,
        "ML selected buy.",
        {"warning_score": 0.2, "supportive_score": 0.8, "summary": "supportive"},
        pd_row,
    )
    assert side == "buy"
    assert "min_conf" in reason
    trader.storage.close()


def test_storage_reset_preserves_knowledge_when_requested(tmp_path):
    storage = Storage(tmp_path / "knowledge.sqlite")
    storage.save_journal_record(
        {
            "trade_id": "k1",
            "symbol": "XAUUSD",
            "side": "buy",
            "entry_time": "2026-01-01T00:00:00",
            "exit_time": "2026-01-01T01:00:00",
            "outcome": "tp",
            "pnl": 1.0,
            "confidence": 0.7,
            "strategy_ids": ["breakout"],
            "contributors": ["breakout"],
            "blockers": [],
            "session": "asia",
            "holding_minutes": 60.0,
            "setup_tags": ["tp"],
            "market_regime_tags": ["trend"],
            "entry_reason": "test",
            "exit_reason": "tp",
            "review_summary": "test summary",
            "evidence": {},
        }
    )
    storage.replace_wiki_notes(
        "trade_summary",
        [{"note_type": "trade_summary", "title": "t", "content": "c", "tags": [], "source_refs": [], "evidence_score": 0.1}],
    )
    storage.commit()
    storage.reset(preserve_knowledge=True)
    journal_count = storage.conn.execute("SELECT COUNT(*) FROM trade_journal").fetchone()[0]
    wiki_count = storage.conn.execute("SELECT COUNT(*) FROM wiki_notes").fetchone()[0]
    assert journal_count == 1
    assert wiki_count == 1
    storage.close()


def test_freeze_profile_copies_config_and_returns_hash(tmp_path):
    source = tmp_path / "config.paper.yaml"
    source.write_text("symbol: XAUUSD-VIP\nmode: paper\n", encoding="utf-8")
    output = tmp_path / "frozen" / "config.tomorrow.yaml"
    frozen_path, digest = freeze_profile(source, output)
    assert frozen_path == output
    assert output.exists()
    assert output.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    assert len(digest) == 64


def test_build_prelive_report_uses_local_checks_without_mt5(tmp_path):
    import pandas as pd
    from xauusd_bot.config import BotConfig, StorageConfig
    from xauusd_bot.ml_agent import save_model

    dataset = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=9, freq="5min"),
            "feature_a": [0, 1, 2, 0, 1, 2, 0, 1, 2],
            "feature_b": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "label": ["skip", "buy", "sell", "skip", "buy", "sell", "skip", "buy", "sell"],
            "buy_r": [0, 1.5, -1, 0, 1.5, -1, 0, 1.5, -1],
            "sell_r": [0, -1, 1.5, 0, -1, 1.5, 0, -1, 1.5],
        }
    )
    model, _ = train_meta_agent(dataset, {"_suppress_report": True, "max_iter": 5})
    model_path = tmp_path / "meta.joblib"
    save_model(model, model_path)

    config = BotConfig(
        symbol="XAUUSD-VIP",
        entry_timeframe="M5",
        context_timeframes=["M15", "H1"],
        mode="paper",
        data={},
        storage=StorageConfig(sqlite_path=tmp_path / "paper.sqlite"),
        account=AccountConfig(10000.0, 0.5, 2.0, 1),
        execution=ExecutionConfig(min_agent_confidence=0.62, min_stop_distance=0.5, max_spread_points=120),
        strategies={"breakout": True, "fibonacci_retracement": True},
        ml={"model_path": str(model_path)},
        paper={
            "enabled": True,
            "symbol": "XAUUSD-VIP",
            "go_live": {
                "require_paper_observation_decisions": 1,
                "require_journal_records_min": 1,
                "require_wiki_notes_min": 1,
            },
        },
        llm={"enabled": False, "retrieval_top_k": 3},
    )
    storage = Storage(tmp_path / "paper.sqlite")
    signal = make_signal("fibonacci_retracement", SignalSide.BUY, 0.8)
    storage.save_signal(signal)
    decision = AgentDecision(
        timestamp=signal.timestamp,
        symbol="XAUUSD-VIP",
        side=SignalSide.BUY,
        confidence=0.8,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        reason="Breakout with fibonacci confluence.",
        contributing_strategy_ids=["fibonacci_retracement", "breakout"],
        blocked_by=[],
    )
    storage.save_decision(decision)
    trade = Trade(
        trade_id="prelive-1",
        symbol="XAUUSD-VIP",
        side=SignalSide.BUY,
        entry_time=signal.timestamp,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        size=1.0,
        risk_amount=50.0,
        confidence=0.8,
        strategy_ids=["fibonacci_retracement", "breakout"],
        reason="Breakout with fibonacci confluence.",
        exit_time=datetime(2026, 1, 1, 1),
        exit_price=2004.0,
        outcome="tp",
        pnl=4.0,
    )
    storage.save_trade(trade)
    storage.commit()
    build_trade_journal(storage)
    sync_wiki(storage)
    report = build_prelive_report(config, storage, mt5_check=False)
    assert report.ready
    assert report.go_live_ready
    assert any(check.name == "model_ready" and check.ok for check in report.checks)
    storage.close()


def test_bootstrap_knowledge_copies_journal_wiki_and_decisions(tmp_path):
    source = Storage(tmp_path / "source.sqlite")
    target = Storage(tmp_path / "target.sqlite")
    source.save_journal_record(
        {
            "trade_id": "b1",
            "symbol": "XAUUSD",
            "side": "buy",
            "entry_time": "2026-01-01T00:00:00",
            "exit_time": "2026-01-01T01:00:00",
            "outcome": "tp",
            "pnl": 2.0,
            "confidence": 0.8,
            "strategy_ids": ["breakout"],
            "contributors": ["breakout"],
            "blockers": [],
            "session": "asia",
            "holding_minutes": 60.0,
            "setup_tags": ["trend"],
            "market_regime_tags": ["trend"],
            "entry_reason": "test",
            "exit_reason": "tp",
            "review_summary": "good trade",
            "evidence": {},
        }
    )
    source.replace_wiki_notes(
        "trade_summary",
        [{"note_type": "trade_summary", "title": "seed", "content": "content", "tags": [], "source_refs": [], "evidence_score": 0.5}],
    )
    source.save_decision(
        AgentDecision(
            timestamp=datetime(2026, 1, 1),
            symbol="XAUUSD",
            side=SignalSide.BUY,
            confidence=0.75,
            entry_price=2000.0,
            stop_loss=1998.0,
            take_profit=2004.0,
            reason="seed decision",
            contributing_strategy_ids=["breakout"],
            blocked_by=[],
        )
    )
    source.commit()
    source.close()
    target.close()

    result = bootstrap_knowledge(tmp_path / "source.sqlite", tmp_path / "target.sqlite", decision_limit=10)
    copied = Storage(tmp_path / "target.sqlite")
    assert result.journal_rows == 1
    assert result.wiki_rows == 1
    assert result.decision_rows == 1
    assert copied.conn.execute("SELECT COUNT(*) FROM trade_journal").fetchone()[0] == 1
    assert copied.conn.execute("SELECT COUNT(*) FROM wiki_notes").fetchone()[0] == 1
    assert copied.conn.execute("SELECT COUNT(*) FROM agent_decisions").fetchone()[0] == 1
    copied.close()


def test_classify_regime_detects_trend_and_quiet_session():
    assert classify_regime(
        {
            "context_trend_consensus": 0.8,
            "ema20_gap_atr": 0.4,
            "range_atr": 1.0,
            "compression_20_50": 0.6,
            "volume_ratio": 1.0,
            "body_atr": 0.4,
            "swing_position_50": 0.7,
            "rsi14": 60.0,
            "is_london": 1.0,
            "is_new_york": 0.0,
        }
    ) == "trend_up"
    assert classify_regime(
        {
            "context_trend_consensus": 0.1,
            "ema20_gap_atr": 0.05,
            "range_atr": 0.7,
            "compression_20_50": 0.5,
            "volume_ratio": 0.8,
            "body_atr": 0.2,
            "swing_position_50": 0.45,
            "rsi14": 50.0,
            "is_london": 0.0,
            "is_new_york": 0.0,
        }
    ) == "quiet_session"


def test_apply_overlay_preserves_ohlc_integrity():
    import pandas as pd

    window = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=12, freq="5min"),
            "open": [2000 + i * 0.1 for i in range(12)],
            "high": [2000.3 + i * 0.1 for i in range(12)],
            "low": [1999.7 + i * 0.1 for i in range(12)],
            "close": [2000.1 + i * 0.1 for i in range(12)],
            "tick_volume": [100] * 12,
            "volume": [100] * 12,
            "spread": [20] * 12,
            "atr14": [0.5] * 12,
        }
    )
    stressed = apply_overlay(window, "volatility_shock", 0.6)
    assert len(stressed) == len(window)
    assert (stressed["high"] >= stressed[["open", "close", "low"]].max(axis=1)).all()
    assert (stressed["low"] <= stressed[["open", "close", "high"]].min(axis=1)).all()


def test_feature_columns_exclude_scenario_provenance_fields():
    import pandas as pd

    df = pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00"],
            "feature_a": [1.0],
            "label": ["buy"],
            "buy_r": [1.5],
            "sell_r": [-1.0],
            "raw_signals_json": ["[]"],
            "data_origin": ["scenario"],
            "scenario_id": ["s1"],
            "scenario_family": ["trend_up"],
            "base_regime": ["trend_up"],
            "overlay_type": ["spread_shock"],
            "overlay_strength": [0.45],
            "source_window_start": ["2026-01-01T00:00:00"],
            "source_window_end": ["2026-01-01T01:00:00"],
        }
    )
    cols = feature_columns(df)
    assert cols == ["feature_a"]


def test_build_scenario_catalog_creates_catalog_from_temp_data(tmp_path):
    import pandas as pd
    from xauusd_bot.config import BotConfig, StorageConfig

    base = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=900, freq="5min"),
            "open": [2000 + i * 0.02 for i in range(900)],
            "high": [2000.2 + i * 0.02 for i in range(900)],
            "low": [1999.8 + i * 0.02 for i in range(900)],
            "close": [2000.05 + i * 0.02 for i in range(900)],
            "tick_volume": [120 + (i % 10) for i in range(900)],
            "volume": [120 + (i % 10) for i in range(900)],
            "spread": [20 + (i % 3) for i in range(900)],
        }
    )
    for tf in ["M5", "M15", "H1"]:
        path = tmp_path / f"{tf}.csv"
        base.to_csv(path, index=False)
    config = BotConfig(
        symbol="XAUUSD",
        entry_timeframe="M5",
        context_timeframes=["M15", "H1"],
        mode="ml",
        data={"M5": tmp_path / "M5.csv", "M15": tmp_path / "M15.csv", "H1": tmp_path / "H1.csv"},
        storage=StorageConfig(sqlite_path=tmp_path / "bot.sqlite"),
        account=AccountConfig(10000.0, 0.5, 2.0, 1),
        execution=ExecutionConfig(min_agent_confidence=0.62, min_stop_distance=0.5, max_spread_points=120),
        strategies={"breakout": True, "trend_following": True, "mean_reversion_rsi": True, "momentum_impulse": True, "liquidity_sweep": True, "session_strategy": True, "news_risk_filter": True, "fibonacci_retracement": True},
        ml={
            "scenario_output_dir": str(tmp_path / "scenarios"),
            "scenario_max_per_regime": 1,
            "scenario_stride_bars": 180,
            "scenario_window_pre_bars": 260,
            "scenario_window_post_bars": 100,
        },
        paper={},
        llm={"enabled": False},
    )
    result = build_scenario_catalog(config)
    assert result.catalog_path.exists()
    assert result.catalog_rows > 0


def test_assess_market_shock_detects_wick_and_quiet_stress():
    wick = assess_market_shock(
        {
            "context_trend_consensus": 0.1,
            "context_trend_dispersion": 2.0,
            "range_atr": 1.8,
            "body_atr": 0.25,
            "compression_20_50": 0.3,
            "volume_ratio": 0.9,
            "swing_position_50": 0.95,
            "rsi14": 68.0,
            "spread": 24.0,
            "is_london": 0.0,
            "is_new_york": 0.0,
            "ema20_gap_atr": 0.05,
        }
    )
    assert wick.warning_delta > 0.2
    assert "wick_spike" in wick.tags or "false_breakout_risk" in wick.tags

    quiet = assess_market_shock(
        {
            "context_trend_consensus": 0.0,
            "context_trend_dispersion": 2.0,
            "range_atr": 0.75,
            "body_atr": 0.15,
            "compression_20_50": 0.5,
            "volume_ratio": 0.7,
            "swing_position_50": 0.5,
            "rsi14": 50.0,
            "spread": 25.0,
            "is_london": 0.0,
            "is_new_york": 0.0,
            "ema20_gap_atr": 0.01,
        }
    )
    assert quiet.regime == "quiet_session"
    assert quiet.warning_delta > 0.15
    assert "quiet_spread_stress" in quiet.tags


def test_scenario_family_boosts_duplicate_weak_regimes():
    import pandas as pd
    from xauusd_bot.config import BotConfig, StorageConfig
    from xauusd_bot.scenario import _apply_family_boosts

    scenario = pd.DataFrame(
        {
            "scenario_family": ["range_chop", "quiet_session", "trend_up"],
            "overlay_type": ["wick_spike", "spread_shock", "none"],
            "data_origin": ["scenario", "scenario", "scenario"],
        }
    )
    config = BotConfig(
        symbol="XAUUSD",
        entry_timeframe="M5",
        context_timeframes=["M15"],
        mode="ml",
        data={},
        storage=StorageConfig(sqlite_path=Path("dummy.sqlite")),
        account=AccountConfig(10000.0, 0.5, 2.0, 1),
        execution=ExecutionConfig(min_agent_confidence=0.62, min_stop_distance=0.5, max_spread_points=120),
        strategies={},
        ml={"scenario_family_boosts": {"range_chop": 3, "quiet_session": 2}},
        paper={},
        llm={},
    )
    boosted = _apply_family_boosts(config, scenario)
    counts = boosted["scenario_family"].value_counts().to_dict()
    assert counts["range_chop"] == 3
    assert counts["quiet_session"] == 2
    assert counts["trend_up"] == 1


def test_audit_forward_gate_parses_gate_and_trade_outcomes(tmp_path):
    from pathlib import Path

    db_path = tmp_path / "paper.sqlite"
    storage = Storage(db_path)
    blocked = AgentDecision(
        timestamp=datetime(2026, 1, 1, 8, 0),
        symbol="XAUUSD",
        side=SignalSide.NONE,
        confidence=0.7,
        entry_price=None,
        stop_loss=None,
        take_profit=None,
        reason="ML selected buy. Decision-support gate blocked entry. gate[session=london regime=range_chop shock=0.20 shock_tags=wick_spike,false_breakout_risk warning=0.45 support=0.00 min_conf=0.700 min_expected_r=0.250]",
        contributing_strategy_ids=["breakout"],
        blocked_by=[],
    )
    allowed = AgentDecision(
        timestamp=datetime(2026, 1, 1, 9, 0),
        symbol="XAUUSD",
        side=SignalSide.BUY,
        confidence=0.82,
        entry_price=2000.0,
        stop_loss=1998.0,
        take_profit=2004.0,
        reason="ML selected buy. gate[session=london regime=trend_up shock=0.00 shock_tags=none warning=0.10 support=0.20 min_conf=0.620 min_expected_r=0.150]",
        contributing_strategy_ids=["trend_following"],
        blocked_by=[],
    )
    storage.save_decision(blocked)
    storage.save_decision(allowed)
    storage.save_trade(
        Trade(
            trade_id="fwd-1",
            symbol="XAUUSD",
            side=SignalSide.BUY,
            entry_time=datetime(2026, 1, 1, 9, 0),
            entry_price=2000.0,
            stop_loss=1998.0,
            take_profit=2004.0,
            size=1.0,
            risk_amount=50.0,
            confidence=0.82,
            strategy_ids=["trend_following"],
            reason="allowed",
            exit_time=datetime(2026, 1, 1, 10, 0),
            exit_price=2004.0,
            outcome="tp",
            pnl=4.0,
        )
    )
    storage.commit()
    storage.close()

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "symbol: XAUUSD\nentry_timeframe: M5\ncontext_timeframes: [M15]\nmode: paper\n"
        "storage:\n  sqlite_path: 'paper.sqlite'\n"
        "account:\n  starting_balance: 10000.0\n  risk_percent: 0.5\n  max_daily_loss_percent: 2.0\n  max_open_trades: 1\n"
        "execution:\n  min_agent_confidence: 0.62\n  min_stop_distance: 0.5\n  max_spread_points: 120\n"
        "strategies: {}\nml: {}\npaper: {}\nllm: {}\n",
        encoding="utf-8",
    )
    result = audit_forward_gate(str(cfg))
    assert result.source_decision_count == 2
    assert result.reviewed_count == 2
    assert result.gate_blocked_count == 1
    assert result.gate_allowed_count == 1
    assert result.tp_count == 1


def test_telegram_notifier_is_disabled_when_env_missing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    config = SimpleNamespace(notifications={"telegram": {"enabled": True}})
    storage = Storage(tmp_path / "telegram.sqlite")
    status = telegram_status(config)
    result = notify_telegram(storage, config, event_key="missing_env", title="XAUUSD Demo Alert")
    assert status.status == "missing_env"
    assert not result.sent
    assert storage.conn.execute("SELECT COUNT(*) FROM daemon_events WHERE component='telegram'").fetchone()[0] == 1
    storage.close()


def test_telegram_message_and_mocked_send_do_not_expose_token(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import xauusd_bot.notifier as notifier_module

    captured = {}

    def fake_send(token, chat_id, text, timeout=10):
        captured["token"] = token
        captured["chat_id"] = chat_id
        captured["text"] = text
        return notifier_module.TelegramResult(True, True, "sent", "mocked")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "secret-chat")
    monkeypatch.setattr(notifier_module, "send_telegram_message", fake_send)
    config = SimpleNamespace(notifications={"telegram": {"enabled": True}})
    storage = Storage(tmp_path / "telegram.sqlite")
    message = format_message("XAUUSD-VIP Demo Alert", ["Status: MT5 connected"])
    result = notify_telegram(storage, config, event_key="mock_send", title="XAUUSD-VIP Demo Alert", lines=["Status: MT5 connected"])
    events = storage.conn.execute("SELECT message FROM daemon_events WHERE component='telegram'").fetchall()
    runtime_values = [row["value"] for row in storage.conn.execute("SELECT value FROM runtime_state").fetchall()]
    assert result.sent
    assert captured["text"] == message
    assert captured["token"] == "secret-token"
    assert "secret-token" not in " ".join(row["message"] for row in events)
    assert "secret-chat" not in " ".join(runtime_values)
    storage.close()


def test_telegram_rate_limit_prevents_repeated_warning_spam(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import xauusd_bot.notifier as notifier_module

    calls = {"count": 0}

    def fake_send(token, chat_id, text, timeout=10):
        calls["count"] += 1
        return notifier_module.TelegramResult(True, True, "sent", "mocked")

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "secret-chat")
    monkeypatch.setattr(notifier_module, "send_telegram_message", fake_send)
    config = SimpleNamespace(notifications={"telegram": {"enabled": True}})
    storage = Storage(tmp_path / "telegram.sqlite")
    first = notify_telegram(storage, config, event_key="repeat_warning", title="Warn")
    second = notify_telegram(storage, config, event_key="repeat_warning", title="Warn")
    assert first.sent
    assert second.status == "rate_limited"
    assert calls["count"] == 1
    storage.close()
