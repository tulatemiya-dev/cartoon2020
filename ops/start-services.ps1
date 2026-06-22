$ErrorActionPreference = "Stop"
Start-Service -Name "xauusd-paper-runtime"
Start-Service -Name "xauusd-dashboard"
Write-Output "Started services: xauusd-paper-runtime, xauusd-dashboard"
