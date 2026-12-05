$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    & '.venv/Scripts/python.exe' -m streamlit run src/bm25_research/demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
    if ($LASTEXITCODE -ne 0) { throw 'Streamlit failed' }
} finally {
    Pop-Location
}
