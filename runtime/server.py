from __future__ import annotations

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
app = FastAPI(title="OpenBrain Local Neural Capture", version="0.2.0")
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
    """Parse graph input-tensor metadata emitted by this llama.cpp build.

    These records identify tensors feeding graph nodes. They are metadata,
    not the numeric contents of the tensors or semantic neuron activations.
    """
    operations: list[dict[str, Any]] = []
    layer_map: dict[int, list[dict[str, Any]]] = {}
    pattern = re.compile(
        r"llama_graph_n_input_tensors:\s*input tensor\s+'([^']+)'\s+"
        r"\[([^,]+),\s*ne\s*=\s*\{([^}]*)\}\]\s+"
        r"is used by node\s+'([^']*)'\s*\(([^)]+)\)"
    )

    for line in log.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        tensor_name, dtype, shape, node_name, op_type = match.groups()
        layer_match = re.search(r"(?:_l|blk\\.)((?:\\d+))\\b", tensor_name + " " + node_name, re.I)
        layer_idx = int(layer_match.group(1)) if layer_match else None
        record = {
            "name": tensor_name.strip(),
            "dtype": dtype.strip(),
            "shape": shape.strip(),
            "node": node_name.strip(),
            "operation": op_type.strip(),
            "layer_index": layer_idx,
            "description": line.strip(),
            "values_preview": "",
            "record_type": "graph_input_tensor_metadata",
        }
        operations.append(record)
        if layer_idx is not None:
            layer_map.setdefault(layer_idx, []).append(record)

    layers = [
        {"index": idx, "operations": records, "operation_count": len(records)}
        for idx, records in sorted(layer_map.items())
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
        "capture_mode": "GGML graph input tensor metadata",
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
        raise HTTPException(500, f"llama-debug failed (exit {completed.returncode}). Last output:\n{log[-5000:]}")

    layers, operations = parse_debug_log(log)
    if not operations:
        raise HTTPException(
            500,
            "llama-debug completed, but this build emitted no recognised graph-input records. "
            f"Inspect the full log: {log_path}",
        )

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
        "capture_type": "graph_input_tensor_metadata",
        "warning": (
            "These are graph input tensor metadata records: tensor names, data types, shapes, "
            "and consuming graph nodes. They do not contain the numeric tensor values, hidden-state "
            "activations, attention maps, or semantic concept circuits."
        ),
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


class ActivationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    include_vectors: bool = True


class BristolStudyRequest(BaseModel):
    repeats: int = Field(default=6, ge=1, le=8)


class SteeringRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    layer: int = Field(ge=0, le=25)
    scale: float = Field(default=0.5, ge=-5.0, le=5.0)


@app.get("/activation/health")
def activation_health():
    try:
        import torch
        from transformer_engine import MODEL_ID, _model
        return {
            "backend": "transformers",
            "model_id": MODEL_ID,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "model_loaded": _model is not None,
            "status": "ready" if torch.cuda.is_available() else "cuda_unavailable",
        }
    except Exception as exc:
        return {"backend": "transformers", "status": "not_ready", "detail": str(exc)}


@app.post("/activation/experiment")
def activation_experiment(request: ActivationRequest):
    try:
        from transformer_engine import capture
        return capture(request.prompt, request.include_vectors)
    except Exception as exc:
        raise HTTPException(500, f"Transformers activation capture failed: {type(exc).__name__}: {exc}") from exc


@app.post("/activation/bristol-study")
def activation_bristol_study(request: BristolStudyRequest):
    try:
        from transformer_engine import bristol_study
        return bristol_study(request.repeats)
    except Exception as exc:
        raise HTTPException(500, f"Bristol concept study failed: {type(exc).__name__}: {exc}") from exc


@app.post("/activation/steer")
def activation_steer(request: SteeringRequest):
    try:
        import json
        study_path = OUTPUT_DIR / "bristol_concept_study.json"
        if not study_path.is_file():
            raise HTTPException(409, "Run the Bristol concept study first.")
        study = json.loads(study_path.read_text(encoding="utf-8"))
        if request.layer >= len(study.get("directions", [])):
            raise HTTPException(400, f"Study has no direction for layer {request.layer}.")
        from transformer_engine import steer
        return steer(request.prompt, request.layer, request.scale, study["directions"][request.layer])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Activation steering failed: {type(exc).__name__}: {exc}") from exc
