$ErrorActionPreference = "Continue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LogDir = Join-Path $RepoRoot "storage\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$SupervisorLog = Join-Path $LogDir "dashboard.supervisor.log"

Set-Location $RepoRoot

while ($true) {
    $stamp = Get-Date -Format s
    Add-Content -LiteralPath $SupervisorLog -Value "$stamp launching dashboard"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $RepoRoot "ops\start-dashboard.ps1")
    $exitCode = $LASTEXITCODE
    $stamp = Get-Date -Format s
    Add-Content -LiteralPath $SupervisorLog -Value "$stamp dashboard exited code=$exitCode restarting in 10s"
    Start-Sleep -Seconds 10
}

