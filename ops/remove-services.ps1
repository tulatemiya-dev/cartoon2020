param(
    [string]$NssmPath = "nssm"
)

$ErrorActionPreference = "Stop"

try {
    Stop-Service -Name "xauusd-paper-runtime" -Force -ErrorAction SilentlyContinue
    Stop-Service -Name "xauusd-dashboard" -Force -ErrorAction SilentlyContinue
} catch {
}

sc.exe delete "xauusd-paper-runtime" | Out-Null
sc.exe delete "xauusd-dashboard" | Out-Null
Write-Output "Removed Windows services: xauusd-paper-runtime, xauusd-dashboard"
