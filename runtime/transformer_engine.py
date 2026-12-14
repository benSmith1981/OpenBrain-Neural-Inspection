from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("OPENBRAIN_HF_MODEL", "google/gemma-3-1b-it")
OUTPUT_DIR = Path(os.getenv("OPENBRAIN_OUTPUT_DIR", str(Path(__file__).resolve().parent / "captures")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()
_model = None
_tokenizer = None
_model_error = None


def load_model():
    global _model, _tokenizer, _model_error
    with _lock:
        if _model is not None:
            return _model, _tokenizer
        if _model_error:
            raise RuntimeError(_model_error)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable to PyTorch. Install the CUDA-enabled PyTorch wheel and check torch.cuda.is_available().")
        try:
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, torch_dtype=torch.float16, device_map="cuda",
                attn_implementation="eager"
            )
            _model.eval()
            return _model, _tokenizer
        except Exception as exc:
            _model_error = f"Could not load {MODEL_ID}: {type(exc).__name__}: {exc}"
            raise RuntimeError(_model_error) from exc


def _tolist(t):
    return t.detach().float().cpu().tolist()


def capture(prompt: str, include_vectors: bool = True) -> dict[str, Any]:
    model, tokenizer = load_model()
    encoded = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    offsets = encoded.pop("offset_mapping")[0].tolist()
    inputs = {k: v.to(model.device) for k, v in encoded.items()}
    start = time.perf_counter()
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, output_attentions=False,
                    use_cache=False, return_dict=True)
    duration_ms = round((time.perf_counter() - start) * 1000)
    cfg = getattr(model.config, "text_config", model.config)
    ids = inputs["input_ids"][0].tolist()
    pieces = tokenizer.convert_ids_to_tokens(ids)
    tokens = [{"index": i, "id": int(tid), "text": pieces[i], "offset": offsets[i]}
              for i, tid in enumerate(ids)]
    layers = []
    for i, state in enumerate(out.hidden_states):
        matrix = state[0]
        layers.append({
            "index": i - 1,
            "name": "Embedding output" if i == 0 else f"Transformer layer {i-1}",
            "kind": "embedding" if i == 0 else "residual_stream",
            "shape": list(matrix.shape),
            "mean": float(matrix.float().mean().item()),
            "std": float(matrix.float().std().item()),
            "rms": float(torch.sqrt(torch.mean(matrix.float() ** 2)).item()),
            **({"activations": _tolist(matrix)} if include_vectors else {})
        })
    logits = out.logits[0, -1].float()
    vals, inds = torch.topk(logits, k=20)
    top = [{"id": int(idx), "token": tokenizer.decode([int(idx)]), "value": float(val)}
           for val, idx in zip(vals.cpu(), inds.cpu())]
    return {
        "model": MODEL_ID, "device": str(model.device), "prompt": prompt,
        "duration_ms": duration_ms, "hidden_size": int(cfg.hidden_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "tokens": tokens, "layers": layers, "logits": top,
        "capture_type": "transformers_hidden_states",
        "warning": "These are actual hidden-state activations. Their semantic meaning is not automatically known."
    }


def _city_vector(prompt: str, city: str):
    model, tokenizer = load_model()
    enc = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    inputs = {k: v.to(model.device) for k, v in enc.items()}
    start = prompt.lower().rfind(city.lower())
    if start < 0:
        raise ValueError(f"{city} is not in prompt")
    span = (start, start + len(city))
    positions = [i for i, (a, b) in enumerate(offsets) if b > span[0] and a < span[1]]
    if not positions:
        raise ValueError(f"Could not align {city} to token offsets")
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, output_attentions=False,
                    use_cache=False, return_dict=True)
    pos = positions[-1]
    vectors = [h[0, pos].detach().float().cpu().numpy() for h in out.hidden_states[1:]]
    return vectors, positions


CITY_TEMPLATES = [
    "The city of {city} is in the United Kingdom.",
    "A visitor is planning a weekend trip to {city}.",
    "Tell me one geographical fact about {city}.",
    "The train arrived in {city} this morning.",
    "A student is researching the history of {city}.",
    "Someone asked for directions around {city}.",
    "The local council announced a new project in {city}.",
    "A university student is studying in {city}.",
]


def bristol_study(repeats: int = 8):
    cities = ["Bristol", "Bath", "Cardiff", "Exeter", "London"]
    sums = {c: None for c in cities}
    counts = {c: 0 for c in cities}
    prompts = []
    for city in cities:
        for i in range(repeats):
            prompt = CITY_TEMPLATES[i % len(CITY_TEMPLATES)].format(city=city)
            vecs, positions = _city_vector(prompt, city)
            if sums[city] is None:
                sums[city] = [np.zeros_like(v, dtype=np.float64) for v in vecs]
            for li, vec in enumerate(vecs):
                sums[city][li] += vec
            counts[city] += 1
            prompts.append({"city": city, "prompt": prompt, "city_token_positions": positions})
    means = {c: [x / counts[c] for x in sums[c]] for c in cities}
    controls = ["Bath", "Cardiff", "Exeter", "London"]
    directions, scores = [], []
    for li in range(len(means["Bristol"])):
        control_mean = np.mean([means[c][li] for c in controls], axis=0)
        diff = means["Bristol"][li] - control_mean
        norm = float(np.linalg.norm(diff))
        directions.append((diff / (norm + 1e-12)).astype(np.float32).tolist())
        scores.append({"layer": li, "direction_norm": norm})
    result = {
        "model": MODEL_ID, "cities": cities, "prompts_per_city": repeats,
        "total_prompts": len(prompts), "hidden_size": int(means["Bristol"][0].shape[0]),
        "num_hidden_layers": len(directions),
        "method": "Mean Bristol activation minus mean of Bath, Cardiff, Exeter and London, at the final city-name subtoken.",
        "layer_scores": scores, "directions": directions, "examples": prompts,
        "caution": "Exploratory candidate directions, not proof of a Bristol-specific neuron or circuit. They may encode token identity, city morphology or template effects. Validate on held-out prompts and matched controls."
    }
    path = OUTPUT_DIR / "bristol_concept_study.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    result["saved_to"] = str(path)
    return result


def steer(prompt: str, layer: int, scale: float, direction: list[float]):
    model, tokenizer = load_model()
    decoder_layers = model.model.layers
    if layer < 0 or layer >= len(decoder_layers):
        raise ValueError(f"Layer must be between 0 and {len(decoder_layers)-1}")
    vector = torch.tensor(direction, dtype=torch.float16, device=model.device)
    cfg = getattr(model.config, "text_config", model.config)
    if vector.numel() != cfg.hidden_size:
        raise ValueError(f"Direction must contain {cfg.hidden_size} values")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        baseline_ids = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    baseline = tokenizer.decode(baseline_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (output[0] + float(scale) * vector.view(1, 1, -1),) + output[1:]
        return output + float(scale) * vector.view(1, 1, -1)
    handle = decoder_layers[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            steered_ids = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        steered = tokenizer.decode(steered_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return {
            "prompt": prompt, "baseline": baseline, "steered": steered,
            "layer": layer, "scale": scale,
            "intervention": "Added the candidate Bristol-minus-control direction to the selected decoder-layer output during generation."
        }
    finally:
        handle.remove()
