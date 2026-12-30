<#
.SYNOPSIS
    Reproduce the RAG Arena study end-to-end on Windows PowerShell.
.PARAMETER Quick
    Run a fast smoke-test verification (lint, full unit/parity/leakage/API pytest suite,
    demo pack check, and frontend build) without re-running GPU training or encoding.
#>
param(
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Py = "$RepoRoot\.venv\Scripts\python.exe"
$Pytest = "$RepoRoot\.venv\Scripts\pytest.exe"
$Ruff = "$RepoRoot\.venv\Scripts\ruff.exe"

if (-not (Test-Path $Py)) {
    Write-Error "Virtual environment not found at .venv. Create it with: python -m venv .venv ; .\.venv\Scripts\pip install -r requirements.txt"
}

$env:HF_HOME = "$RepoRoot\data\processed\hf_cache"
$env:IR_DATASETS_HOME = "$RepoRoot\data\processed\.ir_datasets"

if ($Quick) {
    Write-Host "=== RAG Arena Quick Verification Mode ===" -ForegroundColor Cyan
    & $Ruff check .
    if ($LASTEXITCODE -ne 0) { exit 1 }

    & $Pytest
    if ($LASTEXITCODE -ne 0) { exit 1 }

    Set-Location "$RepoRoot\web"
    npm run lint
    if ($LASTEXITCODE -ne 0) { exit 1 }
    npm run build
    if ($LASTEXITCODE -ne 0) { exit 1 }

    Write-Host "=== Quick smoke test PASSED ===" -ForegroundColor Green
    exit 0
}

Write-Host "=== Full RAG Arena Reproduction Pipeline (Phases 1-11) ===" -ForegroundColor Cyan
$steps = @(
    "scripts\download_data.py",
    "scripts\audit_data.py",
    "scripts\verify_eval_parity.py",
    "scripts\run_baselines.py",
    "scripts\run_faiss_ablation.py",
    "scripts\run_fusion_rerank.py",
    "scripts\run_chunking_study.py",
    "scripts\run_finetune.py",
    "scripts\run_generation_and_judges.py",
    "scripts\run_tuning_and_tradeoffs.py",
    "scripts\run_router.py",
    "scripts\run_failure_analysis.py",
    "scripts\export_artifacts.py"
)

foreach ($script in $steps) {
    Write-Host "`n>>> Running $script ..." -ForegroundColor Yellow
    & $Py $script
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Step failed: $script"
        exit 1
    }
}

Write-Host "`n>>> Running full verification suite..." -ForegroundColor Yellow
& $Ruff check .
if ($LASTEXITCODE -ne 0) { exit 1 }
& $Pytest
if ($LASTEXITCODE -ne 0) { exit 1 }

Set-Location "$RepoRoot\web"
npm run lint
if ($LASTEXITCODE -ne 0) { exit 1 }
npm run build
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`n=== FULL REPRODUCTION COMPLETE ===" -ForegroundColor Green
