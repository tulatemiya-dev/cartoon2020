$ErrorActionPreference = "Continue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

python -m btcusd_bot prelive-check --config config.tomorrow.yaml
$opsHealth = python -m btcusd_bot ops-health --config config.tomorrow.yaml
$opsHealth | Write-Output

$runtimeUnhealthy = ($opsHealth | Select-String -Pattern "Runtime health: warning|Runtime health: error").Count -gt 0
$dashboardUnhealthy = ($opsHealth | Select-String -Pattern "Dashboard health: error").Count -gt 0
$mt5Failed = ($opsHealth | Select-String -Pattern "MT5 status: mt5_ipc_timeout|MT5 status: mt5_connect_failed").Count -gt 0

if ($dashboardUnhealthy -or $runtimeUnhealthy -or $mt5Failed) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot "ops\start-autostart-stack.ps1")
    Write-Output "Autostart stack launch requested."
} else {
    Write-Output "No recovery action needed."
}

