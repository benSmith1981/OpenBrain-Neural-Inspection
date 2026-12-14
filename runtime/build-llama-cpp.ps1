$ErrorActionPreference = "Stop"
$base = "C:\OpenBrain"
$source = Join-Path $base "llama.cpp"

if (!(Get-Command cmake -ErrorAction SilentlyContinue)) { throw "CMake is not installed. Install CMake and reopen this terminal." }
if (!(Get-Command git -ErrorAction SilentlyContinue)) { throw "Git is not installed. Install Git for Windows and reopen this terminal." }
if (!(Test-Path $source)) {
    New-Item -ItemType Directory -Force -Path $base | Out-Null
    git clone https://github.com/ggml-org/llama.cpp.git $source
} else {
    git -C $source pull
}

# Run this from a Visual Studio 2022 Developer PowerShell with the CUDA Toolkit installed.
cmake -S $source -B (Join-Path $source "build") -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build (Join-Path $source "build") --config Release --target llama-debug -j 8

$exe = Join-Path $source "build\bin\Release\llama-debug.exe"
if (!(Test-Path $exe)) {
    $exe = Join-Path $source "build\bin\llama-debug.exe"
}
if (!(Test-Path $exe)) { throw "Build completed but llama-debug.exe was not found. Inspect the CMake build output." }
Write-Host "Built: $exe" -ForegroundColor Green
