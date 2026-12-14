# OpenBrain Neural Inspection

A Vercel-hosted interface for exploring real activation traces from a local, instrumented Gemma 3 1B runtime.

## Architecture
- The Vite frontend deploys to Vercel.
- Model weights and GPU inference remain on the Windows RTX 4000 Ada PC.
- The browser calls a local capture API: `GET /health` and `POST /experiment`.
- The interface renders returned token, layer and logits data; it does not fabricate activation values.

## Run the frontend locally
```bash
npm install
npm run dev
```

## Runtime API contract
`GET /health` should return JSON such as:
```json
{"status":"ok","model":"Gemma 3 1B"}
```

`POST /experiment` receives:
```json
{"prompt":"The student opened the computer and entered a password.","model":"gemma3-1b-q4_k_m"}
```

Expected response shape:
```json
{
  "model": "Gemma 3 1B",
  "prompt": "…",
  "duration_ms": 123,
  "hidden_size": 1152,
  "tokens": [{"id": 1, "text": "…", "representation": []}],
  "layers": [{"index": 0, "residual": [], "attention": [], "mlp": []}],
  "logits": [{"token": "…", "value": 0.1}]
}
```
The Windows capture runtime is now included in [`runtime/`](runtime/README.md). It wraps llama.cpp's `llama-debug` utility and records genuine GGML operation/tensor traces from your local GGUF. Follow the runtime README to build it on the RTX 4000 Ada PC.

## Windows GPU capture engine

See [`runtime/README.md`](runtime/README.md) for prerequisites, CUDA build steps, API setup and troubleshooting. The runtime binds to `127.0.0.1` only and keeps raw capture logs on the PC.

## Research roadmap

1. Capture and inspect real GGML tensors.
2. Build paired concept datasets (Bristol vs comparison cities).
3. Extract candidate activation directions at matched layers and token positions.
4. Test causal activation steering and measure side effects.
5. Compare steering with LoRA fine-tuning and retrieval-augmented knowledge.

## Security
Allow CORS only from trusted UI origins. Do not expose Ollama or an unauthenticated capture API directly to the public internet. For remote access, use an authenticated tunnel or VPN. Never commit model weights, secrets, or API tokens.
