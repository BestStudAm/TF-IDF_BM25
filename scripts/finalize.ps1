param([int]$AfterProcessId = 0, [switch]$Export)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if ($AfterProcessId) {
        $running = Get-Process -Id $AfterProcessId -ErrorAction SilentlyContinue
        if ($running) { $running.WaitForExit() }
    }
    $Python = '.venv/Scripts/python.exe'
    & $Python -u -m bm25_research.verification
    if ($LASTEXITCODE -ne 0) { throw 'Full verification failed' }
    & $Python -u -m bm25_research.verification.ablation
    if ($LASTEXITCODE -ne 0) { throw 'Title ablation failed' }
    $ExportArgs = @()
    if ($Export) { $ExportArgs += '--export' }
    & $Python -u -m bm25_research.verification.analysis @ExportArgs
    if ($LASTEXITCODE -ne 0) { throw 'Full analysis failed' }
} finally {
    Pop-Location
}
