$ErrorActionPreference = "Stop"
Start-Service -Name "btcusd-paper-runtime"
Start-Service -Name "btcusd-dashboard"
Write-Output "Started services: btcusd-paper-runtime, btcusd-dashboard"

