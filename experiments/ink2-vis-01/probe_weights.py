"""Check whether the NVFP4 (modelopt) checkpoint was actually loaded/dequantized, or silently left at init."""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).resolve().parent / "probe_weights.json"
rep: dict = {}
try:
    snap = Path(snapshot_download(MODEL_ID, local_files_only=True))
    with safe_open(snap / "model-00001-of-00001.safetensors", "pt") as f:
        keys = list(f.keys())
        rep["n_ckpt_keys"] = len(keys)
        want = [k for k in keys if "layers.13.mlp" in k and "visual" not in k] + [
            k for k in keys if "layers.13.attn" in k or "layers.13.self_attn" in k][:12]
        rep["ckpt_l13"] = {}
        for k in want:
            t = f.get_tensor(k)
            rep["ckpt_l13"][k] = {"dtype": str(t.dtype), "shape": list(t.shape),
                                  "sample": t.flatten()[:4].float().tolist() if t.dtype.is_floating_point else t.flatten()[:4].tolist()}
        rep["ckpt_key_prefixes"] = sorted({".".join(k.split(".")[:3]) for k in keys})[:50]

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model, info = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
    rep["loading_info"] = {k: (sorted(v)[:40], len(v)) if hasattr(v, "__len__") else str(v) for k, v in info.items()}
    exp = model.model.language_model.layers[13].mlp.experts
    gu = exp.gate_up_proj[81].float()
    dn = exp.down_proj[81].float()
    rep["expert81_stats"] = {"gate_up_std": float(gu.std()), "gate_up_absmax": float(gu.abs().max()),
                             "down_std": float(dn.std()), "unique_vals_gate_row148": int(gu[148].unique().numel()),
                             "gate_row148_sample": gu[148, :8].tolist()}
    q = model.model.language_model.layers[13].self_attn.q_proj.linear.weight.float()
    rep["q_proj_std"] = float(q.std())

    msgs = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt", reasoning_effort="none").to("cuda")
    rep["gen_prompt"] = proc.tokenizer.decode(inp["input_ids"][0])
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=60, do_sample=False)
    rep["gen_text"] = proc.tokenizer.decode(g[0, inp["input_ids"].shape[1]:])
except Exception:
    rep["error"] = traceback.format_exc()
finally:
    OUT.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str)[:12000])
