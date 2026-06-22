param(
    [string]$NssmPath = "nssm"
)

$ErrorActionPreference = "Stop"

try {
    Stop-Service -Name "btcusd-paper-runtime" -Force -ErrorAction SilentlyContinue
    Stop-Service -Name "btcusd-dashboard" -Force -ErrorAction SilentlyContinue
} catch {
}

sc.exe delete "btcusd-paper-runtime" | Out-Null
sc.exe delete "btcusd-dashboard" | Out-Null
Write-Output "Removed Windows services: btcusd-paper-runtime, btcusd-dashboard"

