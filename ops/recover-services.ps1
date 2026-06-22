$ErrorActionPreference = "Continue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$opsHealth = python -m xauusd_bot ops-health --config config.tomorrow.yaml
$opsHealth | Write-Output

$runtimeError = ($opsHealth | Select-String -Pattern "Runtime health: error").Count -gt 0
$dashboardUnhealthy = ($opsHealth | Select-String -Pattern "Dashboard health: error").Count -gt 0
$mt5Failed = ($opsHealth | Select-String -Pattern "MT5 status: mt5_ipc_timeout|MT5 status: mt5_connect_failed").Count -gt 0

if ($dashboardUnhealthy -or $runtimeError -or $mt5Failed) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot "ops\start-autostart-stack.ps1")
    Write-Output "Autostart stack launch requested."
} else {
    Write-Output "No recovery action needed. Runtime warnings can be normal while waiting for the next market candle."
}
