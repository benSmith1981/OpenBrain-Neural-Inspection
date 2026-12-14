$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (!(Test-Path ".venv")) { py -3.12 -m venv .venv }
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path $python)) { throw "Virtual environment Python not found: $python" }

Write-Host "Removing any CPU-only or incorrectly installed PyTorch packages..." -ForegroundColor Yellow
& $python -m pip uninstall -y torch torchvision torchaudio
if ($LASTEXITCODE -ne 0) { throw "PyTorch uninstall command failed with exit code $LASTEXITCODE" }

Write-Host "Installing official Windows CUDA 13.2 PyTorch wheel for Python 3.12..." -ForegroundColor Cyan
& $python -m pip install "torch==2.12.0+cu132" --index-url https://download.pytorch.org/whl/cu132
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch installation failed with exit code $LASTEXITCODE" }

Write-Host "Installing Transformers activation-capture dependencies..." -ForegroundColor Cyan
& $python -m pip install "transformers>=4.51.3,<6" accelerate safetensors sentencepiece numpy fastapi uvicorn pydantic
if ($LASTEXITCODE -ne 0) { throw "Transformers dependency installation failed with exit code $LASTEXITCODE" }

Write-Host "Verifying CUDA support..." -ForegroundColor Cyan
& $python -c "import torch; print('PyTorch:',torch.__version__); print('Built CUDA:',torch.version.cuda); print('CUDA available:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not visible')"
if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA verification failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "Accept Google Gemma terms on Hugging Face, then authenticate with:" -ForegroundColor Yellow
Write-Host ".\.venv\Scripts\hf.exe auth login"
