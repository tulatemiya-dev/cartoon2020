# BTCUSD Demo Ops Runbook

## Purpose
Operational runbook for Windows demo paper trading with:
- startup-folder autostart + watchdog loops for:
  - `btcusd-paper-runtime`
  - `btcusd-dashboard`
- MT5 symbol `BTCUSD`
- frozen profile `config.tomorrow.yaml`

## Standard Paths
- Repo root: `D:\AI Agent\Xauusd\btcusd`
- Config: `D:\AI Agent\Xauusd\btcusd\config.tomorrow.yaml`
- SQLite: `D:\AI Agent\Xauusd\btcusd\storage\btcusd_bot_paper.sqlite`
- Logs: `D:\AI Agent\Xauusd\btcusd\storage\logs\`
- Dashboard URL: `http://localhost:8505`

## Pre-Flight
1. Open MT5 and confirm the account/session is usable.
2. Confirm environment variable `OPENAI_API_KEY` is available to the user/session running the services.
3. Run:
   ```powershell
   python -m btcusd_bot prelive-check --config config.tomorrow.yaml
   ```
4. Require:
   - `ready=True`
   - `go_live_ready=True`
   - `mt5_connect: MT5 connected.`

## Install Startup Autostart
1. From repo root run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\ops\install-startup-autostart.ps1
   ```
2. This creates Startup-folder entries for:
   - `btcusd-paper-runtime-autostart.cmd`
   - `btcusd-dashboard-autostart.cmd`
3. At next Windows logon the watchdog loops will relaunch automatically.

## Start / Stop / Restart
- Start:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ops\start-autostart-stack.ps1
  ```
- Stop:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ops\stop-autostart-stack.ps1
  ```
- Restart:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ops\stop-autostart-stack.ps1
  powershell -ExecutionPolicy Bypass -File .\ops\start-autostart-stack.ps1
  ```
- Remove:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\ops\remove-startup-autostart.ps1
  ```

## Health Checks
- Quick runtime view:
  ```powershell
  python -m btcusd_bot paper-status --config config.tomorrow.yaml
  ```
- Service-level health:
  ```powershell
  python -m btcusd_bot ops-health --config config.tomorrow.yaml
  ```

`ops-health` checks:
- prelive flags
- MT5 health snapshot
- recent IPC timeout count
- runtime timestamp freshness
- dashboard probe

## Dashboard Cockpit
Open:
```powershell
http://localhost:8505
```

The first tab, `Cockpit`, is the beginner-friendly control surface:
- `MT5`: broker terminal connection status
- `Readiness`: prelive and go-live readiness
- `Runtime`: whether the latest closed candle has been processed
- `Connection Noise`: recent MT5 IPC timeout count
- `Account Snapshot`: open trades, closed trades, PnL, and TP rate

Safe controls:
- `Refresh Dashboard`: reloads the Streamlit state
- `Run Prelive Check`: reruns readiness checks
- `Start Stack`: starts the autostart watchdog loops
- `Recover System`: reruns prelive/health and starts the stack if degraded
- `Stop Stack`: requires `Confirm stop` before stopping watchdog/runtime/dashboard processes

## Recovery Workflow
If dashboard is down, runtime is stale, or MT5 status degrades:
```powershell
powershell -ExecutionPolicy Bypass -File .\ops\recover-services.ps1
```

Recovery flow:
1. rerun `prelive-check`
2. run `ops-health`
3. restart dashboard process path if dashboard probe fails
4. restart paper runtime process path if runtime is stale or MT5 is in `mt5_ipc_timeout` / `mt5_connect_failed`

## Logs
Primary logs:
- `storage\logs\paper-runtime.stdout.log`
- `storage\logs\paper-runtime.stderr.log`
- `storage\logs\paper-runtime.supervisor.log`
- `storage\logs\dashboard.stdout.log`
- `storage\logs\dashboard.stderr.log`
- `storage\logs\dashboard.supervisor.log`

Launcher scripts rotate logs when a file exceeds `20 MB`.

## Standard Demo Workflow
1. `python -m btcusd_bot freeze-profile --config config.paper.yaml --output config.tomorrow.yaml`
2. `python -m btcusd_bot prelive-check --config config.tomorrow.yaml`
3. `powershell -ExecutionPolicy Bypass -File .\ops\install-startup-autostart.ps1`
4. `powershell -ExecutionPolicy Bypass -File .\ops\start-autostart-stack.ps1`
5. `python -m btcusd_bot ops-health --config config.tomorrow.yaml`
6. Open dashboard at `http://localhost:8505` and use the `Cockpit` tab
7. If degraded, run `powershell -ExecutionPolicy Bypass -File .\ops\recover-services.ps1`

## Known Limits
- MT5 desktop IPC still depends on the Windows desktop session and terminal state.
- Native Windows service creation was blocked on this machine by `OpenSCManager FAILED 5`, so startup-folder autostart is the active deployment path here.
- `runtime freshness` is a heuristic and may warn during market downtime or when no new candle is available.

