param(
    [ValidateSet('smoke','pilot','full')][string]$Profile = 'pilot',
    [double]$MaxRamGiB = 8,
    [double]$ReserveGiB = 1,
    [switch]$Rerun
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $Mode = '--resume'
    if ($Rerun) { $Mode = '--rerun' }
    & '.venv/Scripts/python.exe' -m bm25_research --max-ram-gib $MaxRamGiB --reserve-gib $ReserveGiB benchmark --profile $Profile $Mode
    if ($LASTEXITCODE -ne 0) { throw "Benchmark exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
