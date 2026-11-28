"""Load Inkling-2-Mini on GPU; check expert weight format, hook layer-13 MoE input, test backward to pixels."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).resolve().parent / "probe_load.json"
rep: dict = {}
try:
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    rep["load_s"] = time.time() - t0
    rep["mem_gb"] = torch.cuda.memory_allocated() / 1e9
    rep["attn_impl"] = model.config._attn_implementation
    exp = model.model.language_model.layers[13].mlp.experts
    rep["experts_type"] = type(exp).__name__
    rep["experts_params"] = {n: [str(p.dtype), list(p.shape), p.requires_grad] for n, p in exp.named_parameters()}
    rep["experts_buffers"] = {n: [str(b.dtype), list(b.shape)] for n, b in exp.named_buffers()}
    rep["experts_attrs"] = [a for a in dir(exp) if not a.startswith("__")][:200]
    rep["experts_impl"] = getattr(exp.config if hasattr(exp, "config") else model.config.text_config, "_experts_implementation", None)
    lin = model.model.language_model.layers[13].self_attn.q_proj.linear
    rep["linear_type"] = type(lin).__name__
    rep["linear_params"] = {n: [str(p.dtype), list(p.shape)] for n, p in lin.named_parameters()}
    rep["vision_lin"] = type(model.model.vision_tower.layers[0].mlp.fc1).__name__
    rep["vision_dtype"] = str(model.model.vision_tower.layers[0].mlp.fc1.weight.dtype)
    rep["router_bias_nonzero"] = int((model.model.language_model.layers[13].mlp.gate.e_score_correction_bias != 0).sum())
    rep["routed_scaling_factor"] = model.model.language_model.layers[13].mlp.gate.routed_scaling_factor

    for p in model.parameters():
        p.requires_grad_(False)

    img = Image.new("RGB", (320, 320), (128, 128, 128))
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "hiii"}]}]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
    rep["prompt_text"] = proc.tokenizer.decode(inputs["input_ids"][0])
    rep["input_keys"] = {k: [str(v.dtype), list(v.shape)] for k, v in inputs.items()}
    rep["token_strs"] = proc.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
    rep["pv_range"] = [float(inputs["pixel_values"].min()), float(inputs["pixel_values"].max())]

    caught = []
    h = model.model.language_model.layers[13].mlp.register_forward_pre_hook(lambda m, a: caught.append(a[0]))
    pv = inputs["pixel_values"].clone().float().requires_grad_(True)
    out = model(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"), pixel_values=pv,
                image_grid_thw=inputs["image_grid_thw"], use_cache=False)
    h.remove()
    rep["num_mlp13_calls"] = len(caught)
    rep["mlp_in_shapes"] = [list(c.shape) for c in caught]
    try:
        loss = sum(c.float().pow(2).mean() for c in caught)
        loss.backward()
        rep["grad_ok"] = pv.grad is not None and bool(torch.isfinite(pv.grad).all())
        rep["grad_norm"] = float(pv.grad.norm()) if pv.grad is not None else None
    except Exception:
        rep["grad_error"] = traceback.format_exc()
    rep["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
except Exception:
    rep["error"] = traceback.format_exc()
finally:
    OUT.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("experts_attrs", "token_strs")}, indent=1, default=str))
