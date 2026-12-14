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
The runtime must implement capture itself and return actual model values. This web frontend does not yet implement the capture backend.

## Security
Allow CORS only from trusted UI origins. Do not expose Ollama or an unauthenticated capture API directly to the public internet. For remote access, use an authenticated tunnel or VPN. Never commit model weights, secrets, or API tokens.
