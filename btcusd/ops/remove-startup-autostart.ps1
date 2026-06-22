$ErrorActionPreference = "Stop"

$StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
$paperCmd = Join-Path $StartupDir "btcusd-paper-runtime-autostart.cmd"
$dashCmd = Join-Path $StartupDir "btcusd-dashboard-autostart.cmd"

if (Test-Path $paperCmd) {
    Remove-Item -LiteralPath $paperCmd -Force
}
if (Test-Path $dashCmd) {
    Remove-Item -LiteralPath $dashCmd -Force
}

Write-Output "Removed startup autostart entries."

