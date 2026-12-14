# OpenBrain Windows runtime

OpenBrain has two capture paths:

1. **GGML trace** via llama.cpp `llama-debug`: graph-operation and tensor metadata. This is the path used for the first successful experiment.
2. **Transformers activation capture**: actual per-token hidden-state vectors from Gemma 3 1B, plus token IDs and next-token logits. This is the path used by the Activations and Bristol Lab tabs.

## Existing GGUF / llama.cpp setup

The original local model remains at `C:\OpenBrain\models\gemma3-1b-q4_k_m.gguf`. The llama.cpp build remains installed at `C:\OpenBrain\llama.cpp`. The API still exposes `GET /health`, `POST /experiment`, and `GET /experiments` for GGML trace metadata.

## Install the Transformers activation backend (one time)

The activation backend uses the Hugging Face Transformers implementation of Gemma 3. This is required because the current llama-debug trace contains graph metadata, not the complete hidden-state arrays needed for token-by-token activation inspection or activation steering.

1. Open the Gemma 3 1B instruction model page and accept Google's model terms while signed in to Hugging Face: https://huggingface.co/google/gemma-3-1b-it
2. Open PowerShell and run:

```powershell
cd C:\OpenBrain\OpenBrain-Neural-Inspection\runtime
Set-ExecutionPolicy -Scope Process Bypass
.\setup-transformers.ps1
.\.venv\Scripts\hf.exe auth login
```

3. When prompted, paste a Hugging Face access token with read access. Do not put the token in GitHub, `.env`, or a source file.
4. Check CUDA is visible to PyTorch:

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU visible')"
```

The setup script installs CUDA-enabled PyTorch using the cu128 wheel index, then installs Transformers, Accelerate, Safetensors and SentencePiece. Your NVIDIA driver supports CUDA runtime execution; the installed CUDA Toolkit is not the PyTorch wheel itself.

## Run the runtime

Stop any previous server with Ctrl+C, then:

```powershell
cd C:\OpenBrain\OpenBrain-Neural-Inspection\runtime
.\run.ps1
```

The API binds only to `127.0.0.1:8000`. Keep this window open. Start the local Vite frontend in another terminal from the repository root with `npm run dev`, then open http://localhost:5173.

On the first activation experiment, Transformers downloads the Gemma checkpoint from Hugging Face. This is a separate checkpoint from the local GGUF copy, although it is the same Gemma 3 1B model family and architecture. The GGUF model and Ollama installation are not modified.

## Activation API

- `GET /activation/health` — CUDA and backend status.
- `POST /activation/experiment` — returns token IDs, token pieces, all 26 transformer-layer residual-stream hidden states (plus the initial embedding output), per-layer summary statistics, and top-20 next-token logits.
- `POST /activation/bristol-study` — matched-template city comparison; accepts `{"repeats":8}`.
- `POST /activation/steer` — compares baseline generation with a candidate-direction intervention; accepts `{"prompt":"...","layer":12,"scale":0.5}`.

## Bristol experiment: method and limits

The first study runs eight matched templates for each of Bristol, Bath, Cardiff, Exeter and London. For each prompt, it finds the final subtoken of the city name and records its residual-stream vector at each transformer layer. For every layer, it calculates:

`mean(Bristol) - mean(Bath, Cardiff, Exeter, London)`

and normalises that difference to produce a candidate direction. The study saves `captures/bristol_concept_study.json` locally.

This is an exploratory contrast, not proof of a Bristol-specific neuron, feature or circuit. It can capture token identity, name morphology, city context, or template artefacts. The first steering comparison adds the candidate direction to the selected decoder-layer output during generation and compares greedy baseline and steered completions. It is a causal intervention on activations, not a permanent model-weight update. Run held-out prompts and unrelated-topic controls before interpreting a change as Bristol-specific.

## Layer numbering

The activation response includes one initial embedding record with index -1, followed by transformer layers 0–25. Thus there are 26 transformer layers; the extra record is the input embedding output, not a 27th transformer block.

## Privacy

The model, prompt, activation vectors, Bristol study and logs remain on the local PC. Do not expose the unauthenticated API publicly or commit model weights, access tokens, or capture files.


## Native GGUF activation viewer (recommended)

The patched native path exports actual float32 residual-stream outputs from the local GGUF model. It does not require Hugging Face authentication or CUDA-enabled PyTorch.

1. Pull the latest repository changes:

```powershell
cd C:\OpenBrain\OpenBrain-Neural-Inspection
git pull origin main
```

2. Start the local API and keep this terminal open:

```powershell
cd C:\OpenBrain\OpenBrain-Neural-Inspection\runtime
.\.venv\Scripts\Activate.ps1
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

If the virtual environment does not exist, install dependencies with `python -m pip install -r requirements.txt`.

3. In another terminal, start Vite from the repository root:

```powershell
cd C:\OpenBrain\OpenBrain-Neural-Inspection
npm install
npm run dev
```

4. Open http://localhost:5173/native.html. The viewer checks GET /native/health, captures prompts with POST /native/experiment, and runs the five-city comparison with POST /native/city-study.

The native API uses OPENBRAIN_MODEL and OPENBRAIN_LLAMA_DEBUG if set. Otherwise it uses C:\OpenBrain\models\gemma3-1b-q4_k_m.gguf and C:\OpenBrain\llama.cpp\build\bin\Release\llama-debug.exe. The executable must be rebuilt after applying patch-llama-debug-export.ps1.

The API sets OPENBRAIN_TENSOR_DUMP_DIR for each run, reads manifest.jsonl, validates each float32 tensor, and returns separate graph executions. Capture files and logs are stored under runtime\captures\native by default (or OPENBRAIN_OUTPUT_DIR\native).

The viewer includes a 26-layer by 1,152-dimension heatmap, per-layer RMS profile, token-position selection, city comparison, and JSON/CSV export. City comparison currently uses a single city-name prompt for each city and the final prompt-position vector. Treat it as exploratory: tokenisation differs between names. Follow up with matched sentence templates and repeated held-out prompts.

Do not expose this unauthenticated local API to the public internet. The Vercel site is a static interface; the native runtime and model remain on the Windows PC.
