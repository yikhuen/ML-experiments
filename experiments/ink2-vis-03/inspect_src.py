"""Dump relevant modeling/processor source and run grad + generation smoke tests.

Outputs: src_dump.log (source code), smoke.json (test results).
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
HERE = Path(__file__).resolve().parent
res: dict = {}


def save():
    (HERE / "smoke.json").write_text(json.dumps(res, indent=2, default=str))


proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
)
model.eval()

# ---------------- source dump ----------------
mods = {type(model).__module__, type(proc).__module__, type(proc.image_processor).__module__}
mods.add(type(model.model.language_model).__module__)
mods.add(type(model.model.language_model.layers[0].mlp.experts).__module__)
lines = []
import sys

for m in sorted(mods):
    mod = sys.modules[m]
    try:
        src = inspect.getsource(mod)
    except Exception as e:
        src = f"<no source: {e}>"
    lines.append(f"\n\n########## MODULE {m} ({getattr(mod, '__file__', '?')}) ##########\n{src}")
# Weight types in an expert and an attention linear (quantization wrappers?)
ex = model.model.language_model.layers[0].mlp.experts
lines.append("\n\n########## EXPERT PARAMS ##########\n")
for n, p in list(ex.named_parameters())[:20] + list(ex.named_buffers())[:20]:
    lines.append(f"{n} {tuple(p.shape)} {p.dtype}\n")
q = model.model.language_model.layers[0].self_attn.q_proj.linear
lines.append(f"\nq_proj.linear type={type(q)} mro={[c.__name__ for c in type(q).__mro__]}\n")
for n, p in list(q.named_parameters()) + list(q.named_buffers()):
    lines.append(f"  {n} {tuple(p.shape)} {p.dtype}\n")
lines.append(f"\nvisual module path: {[n for n, _ in model.named_children()]} / {[n for n, _ in model.model.named_children()]}\n")
(HERE / "src_dump.log").write_text("".join(lines), encoding="utf-8")
print("src dump written", sum(len(x) for x in lines), "chars")

# ---------------- processor outputs ----------------
try:
    img = Image.fromarray((np.random.rand(448, 448, 3) * 255).astype(np.uint8))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hiii"}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=[text], images=[img], return_tensors="pt")
    res["proc_keys"] = {k: (tuple(v.shape), str(v.dtype)) for k, v in inputs.items() if hasattr(v, "shape")}
    res["proc_other"] = {k: str(v)[:300] for k, v in inputs.items() if not hasattr(v, "shape")}
    for k, v in inputs.items():
        if hasattr(v, "shape") and v.numel() < 20:
            res[f"val_{k}"] = v.tolist()
    res["n_image_tokens"] = int((inputs["input_ids"] == model.config.image_token_id).sum())
    res["pixel_stats"] = [float(inputs["pixel_values"].min()), float(inputs["pixel_values"].max())]
except Exception:
    res["proc_error"] = traceback.format_exc()
save()

# ---------------- forward with hidden states ----------------
try:
    inputs = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16).requires_grad_(True)
    t0 = time.time()
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    res["fwd_s"] = time.time() - t0
    hs = out.hidden_states
    res["n_hidden_states"] = len(hs) if hs is not None else None
    res["hs_shapes"] = [tuple(h.shape) for h in hs] if hs is not None else None
    res["hs_norms_last_tok"] = [float(h[0, -1].float().norm()) for h in hs] if hs is not None else None
    loss = hs[len(hs) // 2][0, -1].float().norm() if hs is not None else out.logits[0, -1].float().max()
    t0 = time.time()
    loss.backward()
    res["bwd_s"] = time.time() - t0
    g = inputs["pixel_values"].grad
    res["pixel_grad"] = None if g is None else [float(g.abs().mean()), float(g.abs().max())]
    res["mem_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
except Exception:
    res["fwd_bwd_error"] = traceback.format_exc()
save()
model.zero_grad(set_to_none=True)
torch.cuda.empty_cache()

# ---------------- generation without system prompt ----------------
try:
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    sys_prefix = text.split("<|message_user|>")[0]
    res["default_sys_prefix"] = sys_prefix
    text_nosys = text[len(sys_prefix):] + "<|message_model|>"
    res["prompt_nosys"] = text_nosys
    gi = proc(text=[text_nosys], images=[img], return_tensors="pt").to("cuda")
    with torch.no_grad():
        t0 = time.time()
        g = model.generate(**gi, max_new_tokens=200, do_sample=False)
        res["gen_s"] = time.time() - t0
    res["gen_nosys_raw"] = proc.tokenizer.decode(g[0, gi["input_ids"].shape[1]:], skip_special_tokens=False)
except Exception:
    res["gen_error"] = traceback.format_exc()
save()
print(json.dumps(res, indent=1, default=str)[:6000])
