$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtime = Join-Path $root "runtime"

Write-Host "Preparing OpenBrain..." -ForegroundColor Cyan

if (!(Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Node.js/npm is not installed or not on PATH. Install Node.js, then run this file again."
}

# Ollama is only needed for Agent Observatory. Start it if it is installed
# but its local API is not responding; the neural viewer can still run without it.
$ollamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaCommand) {
    try {
        Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
        Write-Host "Ollama is already running." -ForegroundColor Green
    } catch {
        Write-Host "Starting Ollama..." -ForegroundColor Yellow
        Start-Process -FilePath $ollamaCommand.Source -ArgumentList "serve" -WindowStyle Hidden
        $ollamaReady = $false
        for ($i = 0; $i -lt 25; $i++) {
            Start-Sleep -Seconds 1
            try {
                Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
                $ollamaReady = $true
                break
            } catch {}
        }
        if ($ollamaReady) {
            Write-Host "Ollama API is responding." -ForegroundColor Green
        } else {
            Write-Host "Ollama did not start. Neural viewer can still run; Agent Observatory will show the connection error." -ForegroundColor Yellow
        }
    }
} else {
    Write-Host "Ollama command not found on PATH. Agent Observatory needs Ollama installed." -ForegroundColor Yellow
}

if (!(Test-Path (Join-Path $root "node_modules"))) {
    Write-Host "Installing web interface dependencies..." -ForegroundColor Yellow
    Push-Location $root
    npm install
    Pop-Location
}

# Start the local model API in its own PowerShell window.
$apiCommand = "Set-Location '$runtime'; & '.\run.ps1'"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $apiCommand)

# Wait for the API instead of opening a dead page after an arbitrary five seconds.
Write-Host "Waiting for the OpenBrain API..." -ForegroundColor Yellow
$apiReady = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 1
    try {
        Invoke-RestMethod "http://127.0.0.1:8000/health" -TimeoutSec 2 | Out-Null
        $apiReady = $true
        break
    } catch {}
}
if (!$apiReady) {
    Write-Host "The API did not start. Check the OpenBrain API PowerShell window for the Python error." -ForegroundColor Red
}

# Start the local web interface.
$webCommand = "Set-Location '$root'; npm run dev -- --host 127.0.0.1"
Start-Process powershell.exe -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $webCommand)

Write-Host "Waiting for the web interface..." -ForegroundColor Yellow
$webReady = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $response = Invoke-WebRequest "http://localhost:5173/live.html" -TimeoutSec 2
        if ($response.StatusCode -eq 200) { $webReady = $true; break }
    } catch {}
}

if ($webReady) {
    Start-Process "http://localhost:5173/live.html"
    Write-Host "OpenBrain Live Neural Observatory is open." -ForegroundColor Green
} else {
    Write-Host "The web interface did not start. Check the Vite PowerShell window." -ForegroundColor Red
}

Write-Host ""
Write-Host "Keep the API and Vite PowerShell windows open." -ForegroundColor Cyan
Write-Host "Neural viewer: http://localhost:5173/live.html"
Write-Host "Agent Observatory: http://localhost:5173/agents.html"
