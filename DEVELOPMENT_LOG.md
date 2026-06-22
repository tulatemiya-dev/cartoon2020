# XAUUSD Trading System Development Log

## Current State
- Python trading research system for `XAUUSD` with CSV-driven backtest, ML meta-agent workflow, SQLite storage, and Streamlit dashboard.
- Paper-trading runtime is now connected to MT5 and tracks live forward decisions for `XAUUSD-VIP` without sending broker orders.
- Strategy layer includes:
  - `trend_following`
  - `mean_reversion_rsi`
  - `breakout`
  - `momentum_impulse`
  - `liquidity_sweep`
  - `session_strategy`
  - `news_risk_filter`
  - `fibonacci_retracement`
- Central decision flow now supports:
  - baseline weighted-vote backtest
  - ML dataset generation
  - ML training
  - walk-forward validation
  - ML holdout backtest
  - long-history resample pipeline

## Latest Updates
- 2026-06-21 re-check audit:
  - Rechecked the current workspace after the earlier missing-package finding.
  - This supersedes the earlier same-day observation that `xauusd_bot/` was missing.
  - `xauusd_bot/` is present again and key files exist:
    - `dashboard.py`
    - `cli.py`
    - `mt5_adapter.py`
    - `paper_runtime.py`
  - Validation passed:
    - Python import of `xauusd_bot`
    - `python -m compileall xauusd_bot`
    - `python -m xauusd_bot ops-health --config config.tomorrow.yaml`
    - dashboard HTTP probe on `http://localhost:8504`
    - paper DB schema/count smoke check
  - Current runtime status:
    - `Prelive ready: True`
    - `Go-live ready: True`
    - `MT5 status: mt5_connected`
    - `Dashboard health: ok`
    - `Runtime health: warning` because `last_processed_timestamp` is still stale while waiting for a new market candle
  - Fixed recovery workflow:
    - `recover-services.ps1` no longer runs blocking MT5 `prelive-check` before health evaluation
    - recovery no longer starts duplicate watchdog loops for ordinary runtime warnings while the market is closed
    - recovery still starts the stack for dashboard errors, runtime errors, or MT5 connect failures
  - Remaining verification limits:
    - `pytest` is not installed in the active interpreter, so the pytest suite could not be executed
    - `.git` exists as a directory but is not recognized as a valid Git repository, so source-control diff/history checks are unavailable
- 2026-06-21 system completeness audit (superseded by re-check above):
  - Critical finding: the source package directory `xauusd_bot/` is missing from the current workspace.
  - Current impact:
    - `python -m xauusd_bot ...` fails with `No module named xauusd_bot`.
    - Dashboard/runtime/ops CLI commands cannot be considered operational from source until the package is restored.
    - Existing configs, SQLite files, model artifacts, tests, ops scripts, and documentation are still present.
  - Evidence checked:
    - current workspace root contains configs, `ops/`, `storage/`, `tests/`, and docs, but no `xauusd_bot/`
    - `git status` fails because `.git` is not a valid repository in the current workspace
    - recursive search found no backup source files for `dashboard.py`, `cli.py`, or `mt5_adapter.py`
    - Python import check fails with `ModuleNotFoundError: No module named 'xauusd_bot'`
  - Required recovery before further runtime validation:
    - restore the full `xauusd_bot/` package from backup/source control/session artifact
    - rerun `python -m compileall xauusd_bot`
    - rerun `python -m xauusd_bot ops-health --config config.tomorrow.yaml`
    - rerun dashboard smoke check on `http://localhost:8504`
- 2026-06-21 dashboard cockpit update:
  - redesigned the Streamlit first screen from an engineering-heavy overview into a beginner-friendly trading cockpit
  - added colored status cards for `MT5`, `Readiness`, `Runtime`, and `Connection Noise`
  - added clear next-action guidance so a new user can tell whether to wait, recover, or run prelive checks
  - added account snapshot cards for open trades, closed trades, total PnL, and TP rate
  - added safe dashboard controls:
    - `Refresh Dashboard`
    - `Run Prelive Check`
    - `Start Stack`
    - `Recover System`
    - confirmed `Stop Stack`
  - simplified navigation into:
    - `Cockpit`
    - `Trades`
    - `Decisions`
    - `Strategy Scores`
    - `Research`
    - `Ops Logs`
    - `Advanced`
  - moved raw runtime state and daemon events into ops/advanced views to keep the cockpit readable
  - updated `recover-services.ps1` to use the startup/watchdog path that works on this machine
  - validation status:
    - Python compile check passed
    - `ops-health` reports `Prelive ready: True`
    - `ops-health` reports `Go-live ready: True`
    - `MT5 status: mt5_connected`
    - `Dashboard health: ok`
    - `Runtime health` remains warning because the market has not produced a new candle since the last processed timestamp
- Added auto-run demo ops layer in `ops/` with:
  - `install-services.ps1`
  - `start-services.ps1`
  - `stop-services.ps1`
  - `restart-services.ps1`
  - `remove-services.ps1`
  - `recover-services.ps1`
  - `start-paper-runtime.ps1`
  - `start-dashboard.ps1`
- Added active fallback autostart path for this machine:
  - `install-startup-autostart.ps1`
  - `remove-startup-autostart.ps1`
  - `start-autostart-stack.ps1`
  - `stop-autostart-stack.ps1`
  - `run-paper-runtime-loop.ps1`
  - `run-dashboard-loop.ps1`
- Installed startup-folder autostart entries for:
  - `xauusd-paper-runtime-autostart.cmd`
  - `xauusd-dashboard-autostart.cmd`
- Installed NSSM successfully via `winget`, but Windows service creation was blocked on this machine by `OpenSCManager FAILED 5: Access is denied`, so demo auto-run now uses startup-folder watchdog loops as the working path.
- Added `ops-health` CLI command to summarize:
  - prelive readiness
  - MT5 health snapshot
  - IPC timeout event count
  - runtime freshness
  - dashboard reachability
- Added dashboard service-health visibility in Overview:
  - runtime freshness
  - dashboard URL
  - log directory
  - MT5 / readiness status
- Redesigned the dashboard entry view as a beginner-friendly `Trading Cockpit`:
  - simplified tabs
  - colored status cards
  - next-action guidance
  - account snapshot
  - safe control buttons for refresh, prelive check, start, recover, and confirmed stop
- Added `OPS_RUNBOOK.md` with install/start/restart/recovery workflow for demo operations
- Hardened MT5 paper connectivity against intermittent IPC failures:
  - `Mt5Adapter.connect()` now retries initialize/login with stepped backoff
  - IPC timeout failures are classified separately from generic connect failures
  - successful recovery after retry is surfaced in the status message
- Expanded paper runtime MT5 diagnostics persisted into `runtime_state`:
  - `mt5_connect_status`
  - `mt5_last_connect_attempt_at`
  - `mt5_last_connect_ok_at`
  - `mt5_last_connect_message`
  - `mt5_last_symbol`
  - `mt5_last_symbol_resolved_at`
- Extended `prelive-check` persistence so MT5 readiness checks also refresh the MT5 runtime health snapshot in `runtime_state`.
- Dashboard overview now includes an MT5 health section with:
  - current MT5 status
  - prelive/go-live readiness
  - IPC timeout event count
  - last connect/symbol snapshot table
- `paper-status` now exposes:
  - latest MT5 connect status
  - last connect attempt
  - last successful connect
  - last resolved MT5 symbol
  - latest MT5 connect message
  - recent IPC timeout event count
- Added `forward gate audit` workflow for paper/demo runtime:
  - CLI: `audit-forward-gate`
  - storage tables:
    - `forward_gate_audit_runs`
    - `forward_gate_audit_details`
  - dashboard tab: `Forward Gate`
- Promoted long adaptive policy settings into demo configs:
  - `config.paper.yaml`
  - `config.tomorrow.yaml`
  including:
  - `regime_threshold_adjustments`
  - `regime_expected_r_adjustments`
- Added runtime shock-aware audit parsing from decision reason text:
  - regime
  - shock delta
  - shock tags
  - warning/supportive scores
  - dynamic thresholds
- Latest forward/demo validation status:
  - logic is wired and audit persists correctly
  - current blocker is external MT5 IPC timeout, not application logic
- Added `shock detector` for wick/noise/false-breakout style setups and routed it into adaptive gate logic.
- Added targeted scenario oversampling for weak regime retraining:
  - `scenario_family_boosts`
  - current long config boosts `range_chop` and `quiet_session`
- Latest scenario analysis shows the weakest families remain:
  - `range_chop`
  - `quiet_session`
  This means retraining with boosted weak-regime scenarios is the next high-value step after rule-only gating.
- Added `historical + stress overlay scenario framework` for test and training augmentation.
- Added scenario workflows:
  - `build-scenarios`
  - `backtest-scenarios`
  - `compare-scenarios`
- Added scenario provenance to datasets:
  - `data_origin`
  - `scenario_family`
  - `base_regime`
  - `overlay_type`
  - `overlay_strength`
- Added scenario storage tables:
  - `scenario_runs`
  - `scenario_metrics`
  - `training_provenance_runs`
- Added scenario dashboard section for leaderboard, weakest scenarios, and training provenance.
- Added pre-live operations layer for tomorrow-session readiness:
  - `freeze-profile`
  - `prelive-check`
  - frozen config hash persistence
  - readiness state persisted into runtime storage
- Added `config.tomorrow.yaml` as a frozen trading profile based on current paper runtime settings.
- `paper-status` now also exposes:
  - prelive ready flag
  - go-live ready flag
  - frozen config path
  - frozen config hash
- Added local-first `LLM wiki` and second-brain layer on top of SQLite trade history.
- Added `trade_journal`, `wiki_notes`, `ab_compare_runs`, `ab_compare_metrics`, `blocked_decision_audit_runs`, and `blocked_decision_audit_details`.
- Added CLI workflows for:
  - `journal-build`
  - `wiki-sync`
  - `decision-support-preview`
  - `compare-backtest`
  - `audit-blocked-decisions`
  - `sweep-policy`
- Added adaptive decision-support gate to both paper runtime and ML backtest:
  - retrieval context from wiki
  - warning/supportive scoring
  - dynamic confidence / expected-R thresholding
  - risk scaling and hard block rules
- Tuned decision-support policy after blocked-decision audit showed that some blocked trades would have reached `TP`.
- MT5 paper runtime is active through `config.paper.yaml` and currently targets `XAUUSD-VIP`.
- MT5 symbol resolution now auto-maps broker variants such as `XAUUSD-VIP` and `XAUUSD.crp` before data fetch.
- Runtime state is persisted in SQLite with:
  - `paper_symbol`
  - `last_processed_timestamp`
  - `equity`
  - `daily_trade_count`
  - `realized_pnl_today`
  - `consecutive_losses`
  - `peak_equity`
  - `trading_halted`
- Daemon event logging is active for MT5 connection status, symbol changes, skipped trades, and trade open events.
- `paper-status` now exposes:
  - current paper symbol
  - MT5 connection health snapshot
  - last processed candle
  - open trades
  - equity
  - halted status
  - recent daemon events
- Latest observed forward runtime state:
  - MT5 connection succeeds
  - symbol resolves to `XAUUSD-VIP`
  - latest closed candle is tracked and stored
  - no paper order is currently open
  - one recent candidate was rejected by the spread guard
  - latest pre-live rerun on `2026-06-21` passed with:
    - `ready=True`
    - `go_live_ready=True`
    - `mt5_connect: MT5 connected.`
    - timeframe checks passing for `M5`, `M15`, `H1`, `H4`, `D1`
  - latest `paper-run --once` on `2026-06-21` connected successfully and exited cleanly with:
    - `Processed candles: 0`
    - `Opened trades: 0`
    - `Closed trades: 0`
    - status `No new candle...`

## Implemented Work
1. Data ingestion
- Added loader for MT5 tab-separated exports and generic OHLC CSV files.
- Added indicator enrichment for EMA, RSI, ATR, volume ratio, swing levels, and breakout ranges.
- Added resample workflow for large `M1` history into `M5`, `M15`, and `H1`.

2. Trading engine
- Built strategy interface and 8 independent strategies.
- Added central weighted-vote agent for baseline execution.
- Added ML meta-agent pipeline using `scikit-learn`.
- Added risk manager with:
  - spread guard
  - minimum stop distance
  - maximum open trades
  - daily loss limit
  - maximum daily trades
  - maximum consecutive losses
  - maximum drawdown stop
  - fixed reference equity sizing
  - max position size
  - max notional cap

3. Persistence and reporting
- Added SQLite tables for signals, decisions, trades, scores, and equity curve.
- Added Streamlit dashboard for:
  - trade history
  - strategy scoreboards
  - decision logs
  - walk-forward report
  - threshold summary

4. ML validation
- Added dataset builder from strategy signals and market regime features.
- Added walk-forward validation with threshold sweep.
- Added baseline comparison against a weighted-vote style signal baseline.
- Added holdout ML backtest flow.

## Current Files And Workflows
- Baseline config: [config.yaml](</D:/AI Agent/Xauusd/config.yaml>)
- Max baseline config: [config.max.yaml](</D:/AI Agent/Xauusd/config.max.yaml>)
- ML config: [config.ml.yaml](</D:/AI Agent/Xauusd/config.ml.yaml>)
- Long-history config: [config.long.yaml](</D:/AI Agent/Xauusd/config.long.yaml>)
- Tomorrow session config: [config.tomorrow.yaml](</D:/AI Agent/Xauusd/config.tomorrow.yaml>)
- Main package: [xauusd_bot](</D:/AI Agent/Xauusd/xauusd_bot>)
- Tests: [tests/test_core.py](</D:/AI Agent/Xauusd/tests/test_core.py>)
- Dashboard database:
  - `storage/xauusd_bot.sqlite`
  - `storage/xauusd_bot_max.sqlite`
  - `storage/xauusd_bot_ml.sqlite`
- Long-history resampled data:
  - `storage/resampled/XAUUSD_M5_resampled.csv`
  - `storage/resampled/XAUUSD_M15_resampled.csv`
  - `storage/resampled/XAUUSD_H1_resampled.csv`
  - `storage/resampled/XAUUSD_resample_report.csv`

## System Architecture
```mermaid
flowchart LR
    A["Market Data Sources<br/>CSV history / MT5 terminal"] --> B["Data Layer<br/>loader + resample + MT5 adapter"]
    B --> C["Feature Layer<br/>indicators + multi-timeframe context"]
    C --> D["Strategy Layer<br/>8 independent strategies"]
    D --> E["Agent Layer<br/>weighted vote / ML meta-agent"]
    E --> F["Decision Support Layer<br/>journal retrieval + LLM wiki + adaptive gate"]
    F --> G["Operations Layer<br/>prelive check + frozen profile + go-live gate"]
    G --> H["Risk Layer<br/>sizing + guardrails"]
    H --> I["Execution Layer<br/>backtest engine / paper runtime"]
    I --> J["Persistence Layer<br/>SQLite trades, signals, decisions, scores, runtime state, compare/audit tables"]
    J --> K["Monitoring Layer<br/>CLI status + Streamlit dashboard"]
```

- Market Data Layer
  - Offline research uses CSV/MT5-export history through the loader and resample pipeline.
  - Forward paper mode uses `Mt5Adapter` to initialize MT5, resolve broker-specific symbols, and fetch latest bars per timeframe.
- Feature And Signal Layer
  - Candles are enriched with EMA, RSI, ATR, swing levels, breakout ranges, volume features, and regime context.
  - Strategy-specific outputs are transformed into signal features for the meta-agent.
  - Multi-timeframe context is passed into signal evaluation and ML feature generation.
- Strategy Layer
  - Eight strategies evaluate independently on the latest closed entry candle.
  - Strategies include directional signals, block conditions, and reasoning used for downstream logging.
  - `fibonacci_retracement` participates as one of the independent evaluators.
- Agent Layer
  - Research baseline uses a weighted-vote decision flow.
  - ML mode uses the trained meta-agent to convert market features plus strategy outputs into `buy`, `sell`, or `skip`.
  - The decision object records confidence, contributors, blockers, entry/stop/target, and model reason.
- Decision Support Layer
  - Trade history is projected into `trade_journal` and summarized into `wiki_notes`.
  - Retrieval ranks prior notes and blocked/winning patterns for the current setup.
  - Adaptive gate converts retrieved evidence into `warning_score` and `supportive_score`.
  - Dynamic thresholding can block entries before trade creation or reduce risk sizing.
- Risk And Execution Layer
  - Risk manager enforces spread guard, stop distance, max open trades, daily loss constraints, drawdown stop, and sizing limits.
  - Backtest engine simulates historical execution.
  - Paper runtime processes only the latest closed candle, opens simulated trades, and manages TP/SL closure without transmitting live orders to the broker.
- Persistence And Monitoring Layer
  - SQLite stores signals, agent decisions, trades, strategy scores, equity curve, runtime state, and daemon events.
  - Streamlit dashboard reads both research and runtime tables.
  - CLI commands expose training, validation, paper runtime, and paper status operations.

## Workflow
### 1. Research And Model Improvement Workflow
1. Load or resample source history into the required timeframes.
2. Build dataset from market features, strategy outputs, and adaptive labels.
3. Train the ML meta-agent using the saved dataset.
4. Run walk-forward validation over multiple folds and thresholds.
5. Run `backtest-ml` on the holdout period.
6. Run `compare-backtest` to compare baseline versus adaptive gate on the same holdout split.
7. Run `audit-blocked-decisions` to simulate the trades that adaptive gate rejected.
8. Tune decision-support policy from compare and blocked-audit evidence.
9. Promote only configurations that remain robust out of sample.

### 2. Forward Paper Trading Workflow
1. Start MT5 and expose the broker symbol, currently `XAUUSD-VIP`.
2. Freeze the session profile with `freeze-profile` or use `config.tomorrow.yaml`.
3. Run `prelive-check` and require a clean readiness summary before trusting the session.
4. `Mt5Adapter` initializes MT5, resolves the effective symbol, and fetches entry plus context timeframes.
5. Run `paper-run` with the frozen profile and let the first decisions be observed before any live enable decision.
6. Paper runtime selects the latest closed `M5` candle and ignores the still-forming candle.
7. All strategies evaluate independently and write their signals to storage.
8. The meta-agent combines market features and signal features into a model decision.
9. Decision support retrieves similar journal/wiki evidence and produces warning/supportive context.
10. Adaptive gate adjusts entry threshold before risk manager sizing.
11. Risk manager validates spread, sizing, drawdown, open-trade count, daily limits, and decision-support risk caps.
12. If allowed, a simulated trade is opened and persisted; otherwise the skip reason is logged.
13. Existing open paper trades are checked against TP/SL on each new closed candle.
14. Closed trades update equity, strategy scores, and forward performance history.
15. Dashboard and `paper-status` read the latest runtime state, readiness flags, and daemon events.

### 3. Strategy Score And Learning Workflow
1. Every closed trade is attributed to the strategy set that contributed to the decision.
2. `TP` contributes `+1` and `SL` contributes `-1` to strategy score tracking.
3. Trade history, reason text, and runtime events stay in SQLite for later review.
4. Journal sync converts raw trade records into search-ready wiki notes.
5. `compare-backtest` records baseline vs adaptive runs into structured compare tables.
6. `audit-blocked-decisions` records whether blocked trades would have won or lost.
7. `sweep-policy` ranks candidate adaptive-gate policies from compare and blocked-audit outcomes.
8. These records are used to compare strategy usefulness and guide later weighting or retraining decisions.

## Latest Results
- Baseline backtest:
  - trades: `648`
  - outcomes: `253 TP`, `394 SL`, `1 open_end`
- Max baseline backtest:
  - trades: `7362`
  - outcomes: `3136 TP`, `4225 SL`, `1 open_end`
- ML holdout backtest:
  - trades: `1118`
  - outcomes: `650 TP`, `468 SL`
- Walk-forward report:
  - folds: `5`
  - threshold tested in current saved report: `0.58`
  - ML total R: `3348.5`
  - baseline total R: `-273.0`
  - positive ML folds: `5/5`
- Long-history adaptive-label validation:
  - dataset rows: `389,718`
  - labels: `152,629 buy`, `150,814 sell`, `86,275 skip`
  - walk-forward folds: `20`
  - positive folds: `20/20` for thresholds `0.55`, `0.60`, `0.65`, `0.70`
  - best total R threshold: `0.55` with `123,431.74 R`
  - best average expectancy threshold: `0.70` with `1.008 R/trade`
  - baseline total R: `3,060.66`
- Long-history ML holdout backtest:
  - start: `2024-05-30 18:55:00`
  - trades: `439`
  - outcomes: `343 TP`, `96 SL`
  - final equity: `26,908.26`
  - total PnL: `16,908.26`
  - max drawdown: `-419.00`, about `-1.53%`
- Adaptive-gate A/B compare smoke run on long-history tail:
  - command profile: `--compare-max-bars 600 --train-tail-rows 20000`
  - baseline: `22 trades`, `85.09 PnL`, `45.45% win rate`, `0 gate blocks`
  - adaptive: `22 trades`, `85.09 PnL`, `45.45% win rate`, `1 gate block`
  - current interpretation: adaptive gate is active, but this smoke sample did not yet improve realized outcomes
- Blocked-decision audit on long-history:
  - source blocked decisions found: `2`
  - audited decisions: `2`
  - simulated outcomes: `2 TP`, `0 SL`, `0 open_end`
  - total simulated PnL if allowed: `12.0272`
  - current interpretation: gate was too strict on at least part of the sample, so policy was relaxed
- Policy sweep framework:
  - candidate evaluation now supports:
    - compare result
    - blocked-decision audit result
    - ranking score per policy candidate
  - current configured candidates:
    - `balanced_v1`
    - `supportive_v1`
    - `strict_v1`
- Long-history scenario retraining round:
  - commands completed:
    - `python -m xauusd_bot build-dataset --config config.long.yaml --scenario-mode real_plus_scenario`
    - `python -m xauusd_bot train-meta --config config.long.yaml`
    - `python -m xauusd_bot compare-scenarios --config config.long.yaml --scenario-mode real_plus_scenario`
  - rebuilt dataset:
    - total rows: `390,118`
    - real rows: `389,718`
    - scenario rows: `400`
    - scenario share: `0.0010`
  - scenario family distribution after weak-regime boosting:
    - `range_chop`: `120`
    - `quiet_session`: `120`
    - `reversal_sweep`: `40`
    - `trend_up`: `40`
    - `trend_down`: `40`
    - `breakout_expansion`: `40`
  - retrained long model:
    - output: `storage/meta_agent_long.joblib`
    - training accuracy: `0.60`
  - scenario compare after retraining:
    - adaptive: `220.1588 total R`, `0.9189 avg win rate`, `0.5542 skip rate`
    - model: `220.1588 total R`, `0.9189 avg win rate`, `0.5542 skip rate`
    - baseline: `-39.6251 total R`, `0.3331 avg win rate`, `0.3667 skip rate`
  - weak-regime before/after improvement:
    - `range_chop`: from `-4.5189` to `38.4433`
    - `quiet_session`: from `-3.6667` to `83.9178`
  - current interpretation:
    - retraining with targeted weak-regime scenario augmentation materially improved the weakest families
    - adaptive gate still matches raw model behavior on this scenario set, so the next optimization target is gate differentiation rather than model accuracy alone

## Problems And Obstacles
1. Data realism
- Long-history source `XAU_1m_data.csv` has many missing candles after resample.
- Broker-specific spread semantics are not guaranteed to match historical MT5 exports exactly.

2. Validation limits
- Current saved walk-forward report is still on the shorter broker CSV workflow, not yet the long-history full ML dataset.
- Holdout ML backtest is better than baseline, but it is still research output and not enough to justify live execution.
- Full A/B compare over long-history still needs long-running execution time; current compare evidence is from smoke runs and focused samples.

3. Runtime and scale
- Building full long-history ML dataset from more than one million `M5` bars is expensive.
- Current strategy evaluation loop is accurate enough for research, but not optimized for full-history feature generation at maximum scale.

4. Execution realism
- Cost model now includes slippage, spread cost, and commission, but it is still a simplified broker model.
- MT5 paper adapter is active, but there is still no broker order-routing layer for live execution.

5. Operational maturity
- No live monitoring, kill switch UI, alerting, or broker reconciliation flow yet.
- Dashboard is local Streamlit only; it is not an ops-grade monitoring surface yet.
- Current paper runtime is candle-close driven and does not yet react intrabar.
- Local automated unit test execution is partially blocked on this machine because `pytest` is not installed in the active interpreter.
- NSSM service installation still depends on local machine permissions and NSSM availability on `PATH`.

## High-Level Upgrade Path
1. Complete long-history adaptive-gate validation
- Build `config.long.yaml` dataset.
- Run walk-forward over resampled long-history data.
- Run `compare-backtest` across larger holdout slices.
- Run `audit-blocked-decisions` on the same runs.
- Run `sweep-policy` across multiple adaptive-gate candidates.
- Select thresholds and gate policy based on out-of-sample robustness, not one best period.

2. Improve dataset generation performance
- Cache strategy features by timeframe.
- Reduce repeated per-row strategy recomputation.
- Add incremental dataset build or chunked generation for long-history runs.

3. Harden execution realism
- Refine spread conversion rules per data source.
- Add broker-style commission/slippage presets.
- Add daily session filters and no-trade windows.
- Add position aging and forced close rules if needed.

4. Prepare paper trading
- Run signal generation live with order simulation only.
- Log forward trades, decision-support warnings, and adaptive thresholds into SQLite and dashboard.
- Compare forward paper results against backtest and blocked-audit expectations.

5. Only then consider live trading
- Add explicit broker execution layer.
- Add emergency stop and manual override.
- Add trade reconciliation and failure handling.
- Require pass criteria on long-history walk-forward and forward paper trading first.

## Paper Trading Status
- Implemented MT5 paper-trading runtime with:
  - `config.paper.yaml`
  - MT5 adapter
  - paper daemon loop
  - runtime state persistence
  - daemon event logging
  - CLI commands:
    - `python -m xauusd_bot paper-run --config config.paper.yaml`
    - `python -m xauusd_bot paper-status --config config.paper.yaml`
- Current machine status:
  - `paper-status` works
  - `paper-run --once` reaches MT5, resolves symbol, and tracks the latest closed candle
  - active paper symbol is `XAUUSD-VIP`
  - current stored state shows `Open trades: 0` and `Equity: 10000.0`
  - recent daemon events confirm:
    - `MT5 connected.`
    - `Using MT5 symbol XAUUSD-VIP.`
    - `Skipped trade: Spread exceeds configured limit.`
  - current practical blocker is not IPC anymore; it is forward validation quality and trade frequency under real spread conditions

## Recommended Commands
```powershell
python -m xauusd_bot freeze-profile --config config.paper.yaml --output config.tomorrow.yaml
python -m xauusd_bot prelive-check --config config.tomorrow.yaml
python -m xauusd_bot test-telegram --config config.tomorrow.yaml
python -m xauusd_bot paper-status --config config.tomorrow.yaml
python -m xauusd_bot ops-health --config config.tomorrow.yaml
python -m xauusd_bot paper-run --config config.tomorrow.yaml
python -m xauusd_bot journal-build --config config.tomorrow.yaml
python -m xauusd_bot wiki-sync --config config.tomorrow.yaml
```

```powershell
powershell -ExecutionPolicy Bypass -File .\ops\install-services.ps1
powershell -ExecutionPolicy Bypass -File .\ops\start-services.ps1
powershell -ExecutionPolicy Bypass -File .\ops\restart-services.ps1
powershell -ExecutionPolicy Bypass -File .\ops\recover-services.ps1
```

```powershell
python -m xauusd_bot build-dataset --config config.ml.yaml
python -m xauusd_bot build-scenarios --config config.ml.yaml
python -m xauusd_bot train-meta --config config.ml.yaml
python -m xauusd_bot walk-forward --config config.ml.yaml
python -m xauusd_bot backtest-ml --config config.ml.yaml
python -m xauusd_bot backtest-scenarios --config config.ml.yaml
python -m xauusd_bot compare-scenarios --config config.ml.yaml
python -m xauusd_bot compare-backtest --config config.ml.yaml --compare-max-bars 1000 --train-tail-rows 30000
python -m xauusd_bot audit-blocked-decisions --config config.ml.yaml --limit 50
python -m xauusd_bot sweep-policy --config config.long.yaml --compare-max-bars 400 --train-tail-rows 15000
python -m xauusd_bot dashboard --config config.ml.yaml
```

```powershell
python -m xauusd_bot resample --input "data csv/XAU_1m_data.csv" --output-dir storage/resampled --symbol XAUUSD
python -m xauusd_bot build-dataset --config config.long.yaml
python -m xauusd_bot build-scenarios --config config.long.yaml
python -m xauusd_bot walk-forward --config config.long.yaml
python -m xauusd_bot backtest-ml --config config.long.yaml
python -m xauusd_bot backtest-scenarios --config config.long.yaml
python -m xauusd_bot compare-scenarios --config config.long.yaml
python -m xauusd_bot compare-backtest --config config.long.yaml --compare-max-bars 1000 --train-tail-rows 30000
python -m xauusd_bot audit-blocked-decisions --config config.long.yaml --limit 50
python -m xauusd_bot sweep-policy --config config.long.yaml --compare-max-bars 400 --train-tail-rows 15000
python -m xauusd_bot dashboard --config config.long.yaml
```

## Minimum Go/No-Go Criteria Before Live Trading
- Long-history walk-forward must beat baseline on total R, expectancy, and drawdown.
- Majority of folds must remain positive after realistic trading costs.
- Forward paper trading must behave consistently with backtest expectations.
- Risk controls must stay active under losing streaks and high-volatility periods.

## 2026-06-21 Telegram Alert System Update
- Added `xauusd_bot/notifier.py` for Telegram Bot API `sendMessage` alerts using only environment variables:
  - `TELEGRAM_ENABLED`
  - `TELEGRAM_BOT_TOKEN`
  - `TELEGRAM_CHAT_ID`
- Added safe notification config blocks to YAML configs without storing real secrets.
- Added CLI command:
  ```powershell
  python -m xauusd_bot test-telegram --config config.tomorrow.yaml
  ```
- Integrated alerts into paper runtime:
  - MT5 connected / failed
  - symbol resolved
  - paper trade opened
  - paper trade closed with TP/SL/PnL and score delta
  - important risk guard skips
  - trading halted
- Integrated ops alerts:
  - prelive check passed / failed
  - degraded ops-health summary
- Added dashboard Cockpit support:
  - `Telegram Alerts` status card
  - `Send Test Alert` button
- Safety decisions:
  - real bot token and chat id are not written to source/config/docs
  - Telegram failures never block paper trading
  - repeated operational alerts are rate-limited for five minutes

### Telegram Workflow
1. Set Telegram environment variables in the Windows user/session that starts the runtime.
2. Run `python -m xauusd_bot test-telegram --config config.tomorrow.yaml`.
3. Confirm the Telegram message arrives.
4. Run `python -m xauusd_bot prelive-check --config config.tomorrow.yaml`.
5. Start the stack and monitor Cockpit at `http://localhost:8504`.

### 2026-06-21 Telegram Runtime Activation
- Persisted Telegram settings as Windows User environment variables so they survive new shells and restarts.
- Updated `ops/start-paper-runtime.ps1` and `ops/start-dashboard.ps1` to load Telegram environment variables from the Windows User profile before launching Python.
- Verified `python -m xauusd_bot test-telegram --config config.tomorrow.yaml` returns `sent` with Telegram API status `200`.
- Restart requirement: any paper runtime or dashboard process started before the environment variables were set must be restarted once.
