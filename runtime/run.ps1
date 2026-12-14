$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (!(Test-Path ".venv")) {
    py -3.12 -m venv .venv
}
& ".\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if (!(Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created runtime\.env. Check the model and llama-debug paths before continuing." -ForegroundColor Yellow
}

# Load simple KEY=VALUE settings from .env without requiring python-dotenv.
Get-Content ".env" | ForEach-Object {
    $line = $_.Trim()
    if ($line -and !$line.StartsWith("#") -and $line.Contains("=")) {
        $parts = $line.Split("=", 2)
        [Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), "Process")
    }
}

Write-Host "Starting OpenBrain on 127.0.0.1:8000 (local PC only)" -ForegroundColor Cyan
python -m uvicorn server:app --host 127.0.0.1 --port 8000
