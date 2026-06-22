param(
    [string]$NssmPath = "nssm"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PowerShellExe = (Get-Command powershell.exe).Source
$PaperScript = Join-Path $RepoRoot "ops\start-paper-runtime.ps1"
$DashboardScript = Join-Path $RepoRoot "ops\start-dashboard.ps1"
$LogDir = Join-Path $RepoRoot "storage\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function New-ManagedService {
    param(
        [string]$ServiceName,
        [string]$DisplayName,
        [string]$ScriptPath
    )
    $binPath = "`"$PowerShellExe`" -ExecutionPolicy Bypass -File `"$ScriptPath`""
    sc.exe create $ServiceName binPath= $binPath start= auto DisplayName= $DisplayName | Out-Null
    sc.exe description $ServiceName "BTCUSD managed service for $DisplayName" | Out-Null
    sc.exe failure $ServiceName reset= 86400 actions= restart/5000/restart/15000/restart/30000 | Out-Null
    sc.exe failureflag $ServiceName 1 | Out-Null
}

function Remove-IfExists {
    param([string]$ServiceName)
    $service = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
    if ($service) {
        if ($service.Status -ne "Stopped") {
            Stop-Service -Name $ServiceName -Force -ErrorAction SilentlyContinue
        }
        sc.exe delete $ServiceName | Out-Null
        Start-Sleep -Seconds 1
    }
}

Remove-IfExists -ServiceName "btcusd-paper-runtime"
Remove-IfExists -ServiceName "btcusd-dashboard"

New-ManagedService `
    -ServiceName "btcusd-paper-runtime" `
    -DisplayName "BTCUSD Paper Runtime" `
    -ScriptPath $PaperScript

New-ManagedService `
    -ServiceName "btcusd-dashboard" `
    -DisplayName "BTCUSD Dashboard" `
    -ScriptPath $DashboardScript

Write-Output "Installed Windows services: btcusd-paper-runtime, btcusd-dashboard"

