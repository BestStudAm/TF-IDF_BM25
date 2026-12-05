param([string]$IndexUrl = "")
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (-not (Test-Path '.venv/Scripts/python.exe')) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'venv failed' }
    }
    $Python = '.venv/Scripts/python.exe'
    $PipArgs = @('install', '--cache-dir', '.cache/pip')
    if ($IndexUrl) { $PipArgs += @('--index-url', $IndexUrl) }
    & $Python -m pip @PipArgs --only-binary=:all: -r requirements.lock
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    & $Python -m pip @PipArgs --no-build-isolation --no-deps -e .
    if ($LASTEXITCODE -ne 0) { throw 'Project installation failed' }
    & $Python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
} finally {
    Pop-Location
}
