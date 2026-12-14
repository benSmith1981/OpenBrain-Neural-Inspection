from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("OPENBRAIN_MODEL", r"C:\OpenBrain\models\gemma3-1b-q4_k_m.gguf"))
LLAMA_DEBUG = Path(os.getenv("OPENBRAIN_LLAMA_DEBUG", r"C:\OpenBrain\llama.cpp\build\bin\Release\llama-debug.exe"))
OUTPUT_DIR = Path(os.getenv("OPENBRAIN_OUTPUT_DIR", str(ROOT / "captures")))
MAX_OUTPUT_MB = int(os.getenv("OPENBRAIN_MAX_OUTPUT_MB", "80"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

origins = [x.strip() for x in os.getenv("OPENBRAIN_ALLOWED_ORIGINS", "http://localhost:5173").split(",") if x.strip()]
app = FastAPI(title="OpenBrain Local Neural Capture", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class ExperimentRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    model: str = "gemma3-1b-q4_k_m"
    max_tokens: int = Field(default=1, ge=1, le=32)
    tensor_filter: str = r".*"

def parse_debug_log(log: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract GGML operation records from llama-debug verbose output.

    This intentionally preserves raw operation lines. It does not pretend that
    every GGML op is a semantic neuron or a named concept.
    """
    operations: list[dict[str, Any]] = []
    layer_map: dict[int, list[dict[str, Any]]] = {}
    current: dict[str, Any] | None = None
    value_lines: list[str] = []

    def flush() -> None:
        nonlocal current, value_lines
        if current is None:
            return
        current["values_preview"] = "\n".join(value_lines[:12])[:5000]
        operations.append(current)
        idx = current.get("layer_index")
        if idx is not None:
            layer_map.setdefault(idx, []).append(current)
        current = None
        value_lines = []

    for line in log.splitlines():
        if "ggml_debug:" in line:
            flush()
            body = line.split("ggml_debug:", 1)[1].strip()
            # Common llama.cpp debug form: op-name = (type) OP(...)= {shape}
            label = body.split("=", 1)[0].strip() if "=" in body else body[:120]
            match = re.search(r"(?:blk|layer|attn|ffn|mlp|norm|wqkv|wo|wv|wk|wq)[._-]?(\d+)", label, re.I)
            layer_idx = int(match.group(1)) if match else None
            shape_match = re.search(r"=\s*\{([^}]*)\}", body)
            current = {
                "name": label[:180],
                "layer_index": layer_idx,
                "description": body[:1000],
                "shape": shape_match.group(1) if shape_match else None,
            }
        elif current is not None and (line.lstrip().startswith("[") or line.lstrip().startswith("]") or re.match(r"\s*[-+0-9.eE, ]+$", line)):
            value_lines.append(line)
    flush()

    layers = [
        {"index": idx, "operations": ops, "operation_count": len(ops)}
        for idx, ops in sorted(layer_map.items())
    ]
    return layers, operations

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if MODEL_PATH.is_file() and LLAMA_DEBUG.is_file() else "setup_required",
        "model": MODEL_PATH.name if MODEL_PATH.is_file() else "model file not found",
        "model_exists": MODEL_PATH.is_file(),
        "debug_executable_exists": LLAMA_DEBUG.is_file(),
        "engine": "llama.cpp llama-debug",
        "capture_mode": "GGML operation/tensor trace",
    }

@app.post("/experiment")
def experiment(request: ExperimentRequest) -> dict[str, Any]:
    if not MODEL_PATH.is_file():
        raise HTTPException(503, f"GGUF model not found: {MODEL_PATH}")
    if not LLAMA_DEBUG.is_file():
        raise HTTPException(503, f"llama-debug.exe not found: {LLAMA_DEBUG}. Build llama.cpp with the llama-debug target first.")
    try:
        re.compile(request.tensor_filter)
    except re.error as exc:
        raise HTTPException(400, f"Invalid tensor_filter regex: {exc}") from exc

    run_id = uuid.uuid4().hex[:12]
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(LLAMA_DEBUG),
        "--model", str(MODEL_PATH),
        "--prompt", request.prompt,
        "--n-predict", str(request.max_tokens),
        "--save-logits",
        "--logits-output-dir", str(run_dir),
        "--verbose",
        "--tensor-filter", request.tensor_filter,
        "-ngl", "99",
    ]
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(LLAMA_DEBUG.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "llama-debug timed out after 240 seconds") from exc
    duration_ms = round((time.perf_counter() - start) * 1000)
    log = (completed.stdout or "") + "\n" + (completed.stderr or "")
    log_path = run_dir / "llama-debug.log"
    log_path.write_text(log, encoding="utf-8", errors="replace")

    if completed.returncode != 0:
        tail = log[-5000:]
        raise HTTPException(500, f"llama-debug failed (exit {completed.returncode}). Last output:\n{tail}")

    layers, operations = parse_debug_log(log)
    if not operations:
        raise HTTPException(500, f"llama-debug ran but no GGML tensor records were parsed. Full log: {log_path}")

    # Keep the API response bounded; the complete raw log remains on this PC.
    max_chars = MAX_OUTPUT_MB * 1024 * 1024
    raw_excerpt = log[-min(max_chars, 250_000):]
    return {
        "run_id": run_id,
        "model": "Gemma 3 1B GGUF",
        "prompt": request.prompt,
        "duration_ms": duration_ms,
        "layers": layers,
        "operations": operations[:3000],
        "operation_count": len(operations),
        "logits": None,
        "tokens": [],
        "capture_type": "ggml_debug_operations",
        "warning": "These are genuine GGML operation/tensor traces. They are not yet a clean per-neuron activation tensor or a semantic Bristol circuit. Full numeric output is preserved in the local log.",
        "raw_log_excerpt": raw_excerpt,
        "log_file": str(log_path),
        "exit_code": completed.returncode,
    }

@app.get("/experiments")
def experiments() -> dict[str, Any]:
    items = []
    for folder in sorted(OUTPUT_DIR.iterdir(), reverse=True):
        if folder.is_dir():
            log = folder / "llama-debug.log"
            items.append({"run_id": folder.name, "log_file": str(log), "exists": log.exists()})
    return {"experiments": items[:100]}
