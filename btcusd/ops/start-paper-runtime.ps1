$ErrorActionPreference = "Stop"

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

$StdOut = Join-Path $LogDir "paper-runtime.stdout.log"
$StdErr = Join-Path $LogDir "paper-runtime.stderr.log"
Rotate-Log -Path $StdOut
Rotate-Log -Path $StdErr

Set-Location $RepoRoot
python -m btcusd_bot paper-run --config config.tomorrow.yaml 1>> $StdOut 2>> $StdErr

