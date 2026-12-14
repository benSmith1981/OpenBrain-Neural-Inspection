$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtime = Join-Path $root "runtime"

Write-Host "Preparing OpenBrain Live Neural Observatory..." -ForegroundColor Cyan

if (!(Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js/npm is not installed or not on PATH. Install Node.js, then run this file again."
}
if (!(Test-Path (Join-Path $root "node_modules"))) {
    Write-Host "Installing the small web interface dependency..." -ForegroundColor Yellow
    Push-Location $root
    npm install
    Pop-Location
}

# Start the local model API in its own PowerShell window.
$apiCommand = "Set-Location '$runtime'; & '.\run.ps1'"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $apiCommand)

# Start Vite locally. The API permits this exact local browser origin.
$webCommand = "Set-Location '$root'; npm run dev -- --host 127.0.0.1"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $webCommand)

Start-Sleep -Seconds 5
Start-Process "http://localhost:5173/live.html"

Write-Host ""
Write-Host "OpenBrain is starting in two PowerShell windows." -ForegroundColor Green
Write-Host "Browser: http://localhost:5173/live.html"
Write-Host "Keep both PowerShell windows open while using the viewer."
