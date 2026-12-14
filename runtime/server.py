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
        layer_match = re.search(r"(?:_l|blk\.)((?:\d+))\b", tensor_name + " " + node_name, re.I)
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


# ---------------------------------------------------------------------------
# Native GGUF activation capture. This path uses the locally patched
# llama-debug executable and does not require the Transformers/PyTorch backend.
# ---------------------------------------------------------------------------

class NativeCaptureRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    max_tokens: int = Field(default=1, ge=1, le=4)


class NativeCityStudyRequest(BaseModel):
    cities: list[str] = Field(
        default=["Bristol", "Bath", "Cardiff", "Exeter", "London"],
        min_length=2,
        max_length=10,
    )


def _native_capture(prompt: str, max_tokens: int = 1) -> dict[str, Any]:
    import json
    import numpy as np

    if not MODEL_PATH.is_file():
        raise HTTPException(503, f"GGUF model not found: {MODEL_PATH}")
    if not LLAMA_DEBUG.is_file():
        raise HTTPException(503, f"llama-debug.exe not found: {LLAMA_DEBUG}")

    run_id = uuid.uuid4().hex[:12]
    run_dir = OUTPUT_DIR / "native" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = run_dir / "tensors"
    dump_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "llama-debug.log"

    command = [
        str(LLAMA_DEBUG), "-m", str(MODEL_PATH),
        "-p", prompt, "--n-predict", str(max_tokens),
        "--tensor-filter", r"l_out",
        "--log-file", str(log_path_abs),
        "-ngl", "99",
    ]
    # llama-debug runs with its own build directory as cwd. Pass absolute paths
    # so relative OUTPUT_DIR values cannot send exports somewhere else.
    dump_dir_abs = dump_dir.resolve()
    log_path_abs = log_path.resolve()
    env = os.environ.copy()
    env["OPENBRAIN_TENSOR_DUMP_DIR"] = str(dump_dir_abs)

    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, cwd=str(LLAMA_DEBUG.parent), env=env,
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=240, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Native llama-debug capture timed out after 240 seconds") from exc

    duration_ms = round((time.perf_counter() - started) * 1000)
    combined_log = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if not log_path.exists():
        log_path.write_text(combined_log, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise HTTPException(500, f"llama-debug failed (exit {completed.returncode}): {combined_log[-4000:]}")

    manifest_path = dump_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        # Return actionable local diagnostics instead of hiding the reason
        # the instrumented callback did not export any tensors.
        log_text = ""
        if log_path.is_file():
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        dump_files = sorted(p.name for p in dump_dir.glob("*"))
        output_tail = combined_log[-6000:]
        log_tail = log_text[-6000:]
        details = (
            "No activation manifest was produced by the instrumented llama-debug process. "
            f"Exit code: {completed.returncode}. "
            f"Dump directory: {dump_dir}. "
            f"Files found: {dump_files[:40] or 'none'}. "
            f"llama-debug log tail: {log_tail or '(empty)'}. "
            f"Captured process output tail: {output_tail or '(empty)'}. "
            "Check that this is the rebuilt patched llama-debug.exe and that its "
            "tensor export patch is present. The five previously saved city captures "
            "have not been changed."
        )
        raise HTTPException(500, details)

    records = [
        json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records.sort(key=lambda item: item["file"])
    if len(records) < 26:
        raise HTTPException(500, f"Expected at least 26 layer tensors, found {len(records)}")

    groups: dict[int, list[dict[str, Any]]] = {}
    for index, record in enumerate(records):
        layer = int(record["tensor"].rsplit("-", 1)[1])
        group_id = index // 26
        shape = tuple(int(x) for x in record["shape"])
        values = np.fromfile(dump_dir / record["file"], dtype="<f4")
        expected = int(np.prod(shape))
        if values.size != expected:
            raise HTTPException(500, f"Invalid tensor length in {record['file']}")
        vectors = values.reshape(tuple(reversed(shape))).reshape(-1, 1152)
        groups.setdefault(group_id, []).append({
            "layer": layer,
            "vectors": vectors,
            "file": record["file"],
        })

    executions = []
    for group_id, entries in sorted(groups.items()):
        entries.sort(key=lambda item: item["layer"])
        if [x["layer"] for x in entries] != list(range(26)):
            continue
        layer_rows = []
        for entry in entries:
            matrix = entry["vectors"]
            layer_rows.append({
                "layer": entry["layer"],
                "token_count": int(matrix.shape[0]),
                "hidden_size": int(matrix.shape[1]),
                "vectors": matrix.astype(float).tolist(),
                "mean_abs": float(np.mean(np.abs(matrix))),
                "rms": float(np.sqrt(np.mean(matrix ** 2))),
                "l2_norm": float(np.linalg.norm(matrix)),
            })
        executions.append({"execution": group_id + 1, "layers": layer_rows})

    if not executions:
        raise HTTPException(500, "Could not assemble complete 26-layer capture executions.")

    return {
        "run_id": run_id,
        "prompt": prompt,
        "model": MODEL_PATH.name,
        "duration_ms": duration_ms,
        "hidden_size": 1152,
        "layer_count": 26,
        "capture_type": "native_gguf_l_out_float32",
        "execution_count": len(executions),
        "executions": executions,
        "log_file": str(log_path),
        "manifest_file": str(manifest_path),
        "note": "Native GGUF residual-stream outputs. Multiple executions are kept separate; use the final token position for prompt-end comparisons.",
    }


@app.get("/native/health")
def native_health():
    return {
        "status": "ready" if MODEL_PATH.is_file() and LLAMA_DEBUG.is_file() else "setup_required",
        "model": MODEL_PATH.name if MODEL_PATH.is_file() else None,
        "model_exists": MODEL_PATH.is_file(),
        "llama_debug_exists": LLAMA_DEBUG.is_file(),
        "capture_mode": "native GGUF l_out float32 exports",
        "expected_layers": 26,
        "hidden_size": 1152,
    }


@app.post("/native/experiment")
def native_experiment(request: NativeCaptureRequest):
    return _native_capture(request.prompt, request.max_tokens)


@app.post("/native/city-study")
def native_city_study(request: NativeCityStudyRequest):
    import numpy as np

    cities = [city.strip() for city in request.cities]
    if any(not city or len(city) > 80 for city in cities):
        raise HTTPException(400, "City names must contain 1–80 characters.")
    if len({city.casefold() for city in cities}) != len(cities):
        raise HTTPException(400, "City names must be unique.")

    results = []
    for city in cities:
        captured = _native_capture(city, 1)
        # Use the first complete execution and its final prompt-position vector.
        execution = captured["executions"][0]
        layers = []
        for item in execution["layers"]:
            vector = item["vectors"][-1]
            layers.append({
                "layer": item["layer"],
                "vector": vector,
                "mean_abs": item["mean_abs"],
                "rms": item["rms"],
            })
        results.append({
            "city": city,
            "run_id": captured["run_id"],
            "duration_ms": captured["duration_ms"],
            "layers": layers,
        })

    reference = next((x for x in results if x["city"].casefold() == "bristol"), results[0])
    controls = [x for x in results if x is not reference]
    comparisons = []
    for layer in range(26):
        ref = np.asarray(reference["layers"][layer]["vector"], dtype=np.float32)
        control_vectors = np.stack([
            np.asarray(x["layers"][layer]["vector"], dtype=np.float32) for x in controls
        ])
        control_mean = control_vectors.mean(axis=0)
        direction = ref - control_mean
        denom = float(np.linalg.norm(ref) * np.linalg.norm(control_mean))
        cosine = float(np.dot(ref, control_mean) / denom) if denom else 0.0
        comparisons.append({
            "layer": layer,
            "cosine_to_control_mean": cosine,
            "difference_l2": float(np.linalg.norm(direction)),
            "difference_mean_abs": float(np.mean(np.abs(direction))),
            "reference_rms": float(np.sqrt(np.mean(ref ** 2))),
            "control_mean_rms": float(np.sqrt(np.mean(control_mean ** 2))),
            "direction": direction.astype(float).tolist(),
        })

    return {
        "study_id": uuid.uuid4().hex[:12],
        "reference_city": reference["city"],
        "control_cities": [x["city"] for x in controls],
        "method": "Single-name prompt; final prompt-position residual-stream vector; reference minus mean of controls, layer by layer.",
        "caution": "Exploratory only. City tokenisation can differ, and a single name prompt cannot establish a semantic feature or circuit. Repeat with matched sentence templates and held-out prompts before interpreting.",
        "cities": results,
        "comparisons": comparisons,
    }
