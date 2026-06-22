$ErrorActionPreference = "Stop"
Stop-Service -Name "xauusd-paper-runtime" -Force
Stop-Service -Name "xauusd-dashboard" -Force
Write-Output "Stopped services: xauusd-paper-runtime, xauusd-dashboard"
