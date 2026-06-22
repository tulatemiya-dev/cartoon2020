$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
New-Item -ItemType Directory -Force -Path $StartupDir | Out-Null

$paperCmd = Join-Path $StartupDir "btcusd-paper-runtime-autostart.cmd"
$dashCmd = Join-Path $StartupDir "btcusd-dashboard-autostart.cmd"

$paperLoop = Join-Path $RepoRoot "ops\run-paper-runtime-loop.ps1"
$dashLoop = Join-Path $RepoRoot "ops\run-dashboard-loop.ps1"
$paperContent = "@echo off`r`nstart `"btcusd-paper-runtime`" /min powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -File `"$paperLoop`"`r`n"
$dashContent = "@echo off`r`nstart `"btcusd-dashboard`" /min powershell.exe -WindowStyle Hidden -NoProfile -ExecutionPolicy Bypass -File `"$dashLoop`"`r`n"

Set-Content -LiteralPath $paperCmd -Value $paperContent -Encoding ASCII
Set-Content -LiteralPath $dashCmd -Value $dashContent -Encoding ASCII

Write-Output "Installed startup autostart entries:"
Write-Output $paperCmd
Write-Output $dashCmd

