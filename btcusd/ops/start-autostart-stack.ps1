$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

Start-Process -FilePath powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $RepoRoot 'ops\run-paper-runtime-loop.ps1')) -WorkingDirectory $RepoRoot -WindowStyle Hidden
Start-Process -FilePath powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $RepoRoot 'ops\run-dashboard-loop.ps1')) -WorkingDirectory $RepoRoot -WindowStyle Hidden

Write-Output "Started autostart stack loops."

