$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Test-Path ".venv")) { py -3.12 -m venv .venv }
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
Write-Host "Installing CUDA-enabled PyTorch (cu128)..." -ForegroundColor Cyan
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
Write-Host "Installing Transformers activation-capture dependencies..." -ForegroundColor Cyan
python -m pip install "transformers>=4.51.3,<6" accelerate safetensors sentencepiece numpy fastapi uvicorn pydantic
Write-Host "Accept Google Gemma terms on Hugging Face, then authenticate with: hf auth login" -ForegroundColor Yellow
