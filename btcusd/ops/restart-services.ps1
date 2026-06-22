$ErrorActionPreference = "Stop"
Restart-Service -Name "btcusd-paper-runtime" -Force
Restart-Service -Name "btcusd-dashboard" -Force
Write-Output "Restarted services: btcusd-paper-runtime, btcusd-dashboard"

