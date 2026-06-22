$ErrorActionPreference = "Continue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LogDir = Join-Path $RepoRoot "storage\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Rotate-Log {
    param(
        [string]$Path,
        [int64]$MaxBytes = 20971520
    )
    if (Test-Path $Path) {
        $item = Get-Item -LiteralPath $Path
        if ($item.Length -ge $MaxBytes) {
            $backup = "$Path.1"
            if (Test-Path $backup) {
                Remove-Item -LiteralPath $backup -Force
            }
            Move-Item -LiteralPath $Path -Destination $backup -Force
        }
    }
}

$StdOut = Join-Path $LogDir "dashboard.stdout.log"
$StdErr = Join-Path $LogDir "dashboard.stderr.log"
Rotate-Log -Path $StdOut
Rotate-Log -Path $StdErr

$env:TELEGRAM_ENABLED = [Environment]::GetEnvironmentVariable("TELEGRAM_ENABLED", "User")
$env:TELEGRAM_BOT_TOKEN = [Environment]::GetEnvironmentVariable("TELEGRAM_BOT_TOKEN", "User")
$env:TELEGRAM_CHAT_ID = [Environment]::GetEnvironmentVariable("TELEGRAM_CHAT_ID", "User")

Set-Location $RepoRoot
$Command = 'python -m streamlit run xauusd_bot/dashboard.py --server.port 8504 --server.headless true -- --config config.tomorrow.yaml 1>> "' + $StdOut + '" 2>> "' + $StdErr + '"'
cmd.exe /d /c $Command
exit $LASTEXITCODE
