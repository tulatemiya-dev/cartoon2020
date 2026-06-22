$ErrorActionPreference = "Stop"
Stop-Service -Name "btcusd-paper-runtime" -Force
Stop-Service -Name "btcusd-dashboard" -Force
Write-Output "Stopped services: btcusd-paper-runtime, btcusd-dashboard"

