$ErrorActionPreference = "Stop"
Restart-Service -Name "xauusd-paper-runtime" -Force
Restart-Service -Name "xauusd-dashboard" -Force
Write-Output "Restarted services: xauusd-paper-runtime, xauusd-dashboard"
