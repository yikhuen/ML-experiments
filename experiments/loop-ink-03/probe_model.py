"""Diagnostic probe: verify Inkling-2-Mini loads and locate the recurrent core."""
from __future__ import annotations
import time, traceback
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, AutoConfig

MODEL_ID = "thinkingmachines/Inkling-2-Mini"

cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
print("quantization_config attr:", getattr(cfg, "quantization_config", "NONE"), flush=True)

t0 = time.time()
try:
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
except Exception:
    traceback.print_exc()
    raise SystemExit(3)
model.eval()
print(f"MODEL LOADED in {time.time()-t0:.1f}s cls={type(model).__name__}", flush=True)
print("mem GB:", round(torch.cuda.memory_allocated()/1e9, 2), flush=True)
print("n params:", sum(p.numel() for p in model.parameters())/1e9, "B", flush=True)

for n, m in model.named_children():
    print(" ", n, type(m).__name__, flush=True)
    for n2, m2 in m.named_children():
        print("    ", n2, type(m2).__name__, flush=True)

tm = model.model.language_model if hasattr(model.model, "language_model") else None
print("text model:", type(tm).__name__ if tm is not None else "NOT FOUND", flush=True)
if tm is not None:
    print("n layers:", len(tm.layers), flush=True)
    for i, l in enumerate(tm.layers):
        print(f"  layer {i}: {type(l).__name__} block_boundary={l.is_block_boundary} attn={l.attention_type}", flush=True)
