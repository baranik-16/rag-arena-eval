# RAG Arena — Start FastAPI backend and React Vite frontend in separate PowerShell windows
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "Starting RAG Arena FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$RepoRoot'; & '.\.venv\Scripts\uvicorn.exe' api.main:app --reload --host 127.0.0.1 --port 8000"
)

if (Test-Path "$RepoRoot\web\package.json") {
    Write-Host "Starting RAG Arena React frontend on http://localhost:5173 ..." -ForegroundColor Green
    Start-Process powershell -ArgumentList @(
        "-NoExit",
        "-Command",
        "Set-Location '$RepoRoot\web'; npm run dev"
    )
} else {
    Write-Host "Frontend (/web) not yet initialized." -ForegroundColor Yellow
}
