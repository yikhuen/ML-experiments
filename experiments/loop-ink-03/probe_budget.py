"""Probe 3: AutoModelForCausalLM registration shim, reasoning-effort protocol, batched timing."""
from __future__ import annotations
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch

# --- the shim exactly as loop_engine will do it ---
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.inkling2_loop import (
    Inkling2LoopConfig, Inkling2LoopForConditionalGeneration,
)
try:
    AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)
    print("REGISTER OK", flush=True)
except Exception as e:
    print("REGISTER FAILED:", type(e).__name__, e, flush=True)

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
from eval_loops import make_multihop_benchmark, extract_node
items = make_multihop_benchmark()
print("n items", len(items), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
model.eval()
print(f"LOADED via AutoModelForCausalLM in {time.time()-t0:.1f}s cls={type(model).__name__}", flush=True)
print("attn impl:", model.config._attn_implementation, flush=True)

lm = model.model.language_model

# prompt lengths at each effort
for eff in ("none", "low"):
    txts = [tok.apply_chat_template([{"role":"user","content":it["prompt"]}],
            tokenize=False, add_generation_prompt=True, reasoning_effort=eff) for it in items]
    lens = [len(tok(t)["input_ids"]) for t in txts]
    print(f"effort={eff}: prompt tokens min={min(lens)} max={max(lens)} mean={sum(lens)/len(lens):.0f}", flush=True)
print("=== sample rendered (effort=none) ===", flush=True)
print(repr(txts[0][:300]), flush=True)

# single-item generation at effort none vs low, to see answer channel behaviour
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = "<|endoftext|>"
it = items[0]
for eff in ("none", "minimal", "low"):
    txt = tok.apply_chat_template([{"role":"user","content":it["prompt"]}],
          tokenize=False, add_generation_prompt=True, reasoning_effort=eff)
    enc = tok(txt, return_tensors="pt").to("cuda")
    lm.config.loop_num_passes = 3
    t0=time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=160, do_sample=False,
                             eos_token_id=200006, pad_token_id=199999)
    raw = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    print(f"--- effort={eff} newtok={out.shape[1]-enc['input_ids'].shape[1]} {time.time()-t0:.1f}s", flush=True)
    print("RAW:", repr(raw[:500]), flush=True)
    print("gold", it["answer"], "pred", extract_node(raw), flush=True)
