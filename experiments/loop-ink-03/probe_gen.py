"""Probe 2: generation sanity + per-pass KV-cache growth across loop depths."""
from __future__ import annotations
import time
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
model.eval()
tcfg = model.config.get_text_config()
print("text cfg id:", id(tcfg), "loop_num_passes", tcfg.loop_num_passes, flush=True)
lm = model.model.language_model
print("lm.config is tcfg:", lm.config is tcfg, flush=True)

msgs = [{"role": "user", "content": "What is 17 + 25? Reply with only the number."}]
txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print("=== chat template output ===\n", repr(txt[:600]), flush=True)
enc = tok(txt, return_tensors="pt").to("cuda")
print("prompt tokens:", enc["input_ids"].shape, flush=True)

for p in (1, 3, 6):
    lm.config.loop_num_passes = p
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        cache = DynamicCache(config=model.config)
        print(f"  [p={p}] fresh cache layers BEFORE: {len(cache.layers)}", flush=True)
        out = model.generate(**enc, max_new_tokens=12, do_sample=False, past_key_values=cache)
        print(f"  [p={p}] cache layers AFTER: {len(cache.layers)} (expect {24 + (p-1)*12})", flush=True)
    torch.cuda.synchronize()
    gen = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"[p={p}] {time.time()-t0:5.2f}s  -> {gen!r}", flush=True)
    print("  mem GB:", round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)

# Does plain generate (no explicit cache) also work / grow correctly?
lm.config.loop_num_passes = 6
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=12, do_sample=False)
print("[p=6, auto-cache] ->", repr(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)), flush=True)
