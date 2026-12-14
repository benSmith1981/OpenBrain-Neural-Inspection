# OpenBrain Windows capture runtime

This is the first local capture backend for the existing Gemma 3 1B Q4_K_M GGUF. It uses llama.cpp's official \`llama-debug\` utility to log real GGML operations and tensor values. The full trace stays on the Windows PC.

## Prerequisites
- Windows 11
- NVIDIA RTX 4000 Ada and current NVIDIA driver
- CUDA Toolkit (the driver alone is not enough to compile CUDA code)
- Visual Studio 2022 with **Desktop development with C++**
- CMake and Git for Windows
- Existing model at \`C:\OpenBrain\models\gemma3-1b-q4_k_m.gguf\`

## Build llama-debug
Open **Developer PowerShell for VS 2022** (not ordinary PowerShell), then:
\`\`\`powershell
cd C:\OpenBrain\project\runtime
Set-ExecutionPolicy -Scope Process Bypass
.\build-llama-cpp.ps1
\`\`\`
The build script clones/updates llama.cpp and builds the \`llama-debug\` target with CUDA for Ada architecture 8.9.

## Configure and run the API
Open a new PowerShell:
\`\`\`powershell
cd C:\OpenBrain\project\runtime
Copy-Item .env.example .env
notepad .env
\`\`\`
Check the GGUF and executable paths. Then:
\`\`\`powershell
Set-ExecutionPolicy -Scope Process Bypass
.\run.ps1
\`\`\`
Check \`http://localhost:8000/health\`.

The API binds only to \`127.0.0.1\`; do not change this to 0.0.0.0. The browser UI calls this API from the same Windows PC. If the browser blocks the request, inspect CORS and browser mixed-content/loopback rules rather than exposing the API publicly.

## API
- \`GET /health\`
- \`POST /experiment\` JSON: \`{"prompt":"The student opened the computer and entered a password.","model":"gemma3-1b-q4_k_m","max_tokens":1,"tensor_filter":".*"}\`
- \`GET /experiments\`

A successful experiment returns parsed GGML operation records grouped where layer indices can be inferred, and stores the complete verbose trace under \`runtime/captures/<run_id>/llama-debug.log\`.

## Important scientific limitation
This initial backend captures actual GGML operations/tensor dumps. It is a microscope/debug trace, not yet a polished per-neuron activation API. It does not automatically label a neuron "Bristol", nor does it perform causal interventions. The next stage is to collect matched prompt datasets, extract comparable hidden-state vectors, calculate concept directions, and test activation steering. The llama.cpp debug tool supports verbose tensor logging, tensor-name filters, and saving logits/embeddings; see https://github.com/ggml-org/llama.cpp/tree/master/examples/debug.

## Keep private data private
Never commit \`.env\`, model weights, capture logs, or tokens. Do not expose this API directly to the public internet.
