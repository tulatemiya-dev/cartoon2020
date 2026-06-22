$ErrorActionPreference = "Continue"

$targets = @(
    "*run-paper-runtime-loop.ps1*",
    "*run-dashboard-loop.ps1*",
    "*btcusd_bot paper-run*",
    "*streamlit run btcusd_bot/dashboard.py*"
)

Get-CimInstance Win32_Process | Where-Object {
    $cmd = [string]$_.CommandLine
    foreach ($target in $targets) {
        if ($cmd -like $target) {
            return $true
        }
    }
    return $false
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

Write-Output "Stopped autostart stack loops and child processes."

