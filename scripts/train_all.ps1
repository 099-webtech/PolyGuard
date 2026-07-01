# PolyGuard full training pipeline
# Requires Python 3.11 or 3.12 (torch/transformers do not support 3.14 yet)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Find-Python312 {
    $embed = Join-Path $Root ".tools\python312\python.exe"
    if (Test-Path $embed) { return $embed }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python312\python.exe",
        "C:\Python311\python.exe"
    )
    foreach ($path in $candidates) {
        if (Test-Path $path) { return $path }
    }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        try {
            $v = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
            if ($v) { return $v.Trim() }
        } catch {}
    }
    return $null
}

$Python = Find-Python312
if (-not $Python) {
    Write-Host "Python 3.11/3.12 not found." -ForegroundColor Red
    Write-Host "Install from https://www.python.org/downloads/ then re-run this script."
    Write-Host "Or: winget install Python.Python.3.12"
    exit 1
}

Write-Host "Using Python: $Python" -ForegroundColor Cyan

$Venv = Join-Path $Root ".venv-train"
if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    Write-Host "Creating training venv..." -ForegroundColor Yellow
    & $Python -m venv $Venv
}

$VenvPy = Join-Path $Venv "Scripts\python.exe"
$VenvPip = Join-Path $Venv "Scripts\pip.exe"

Write-Host "Installing dependencies (may take several minutes)..." -ForegroundColor Yellow
& $VenvPip install --upgrade pip
& $VenvPip install pyyaml scikit-learn numpy tqdm datasets transformers torch --index-url https://download.pytorch.org/whl/cpu
& $VenvPip install -r requirements.txt

Write-Host "Step 1/3: Building training corpus..." -ForegroundColor Green
& $VenvPy scripts/build_training_corpus.py

Write-Host "Step 2/3: Building dataset splits..." -ForegroundColor Green
$env:PYTHONPATH = $Root
& $VenvPy -c "from src.data_pipeline.dataset_builder import build_dataset; build_dataset()"

Write-Host "Step 3/3: Fine-tuning model (3 epochs)..." -ForegroundColor Green
& $VenvPy scripts/finetune_polyguard.py

Write-Host ""
Write-Host "Done! Fine-tuned model saved to models_saved/polyguard-model-finetuned/" -ForegroundColor Green
Write-Host "Set POLYGUARD_MODEL_NAME to that folder or redeploy app.py to HuggingFace."
