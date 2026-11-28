"""Probe 5: batch-1 (padding-free) timing across the full pass grid + determinism checks."""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
from transformers.cache_utils import DynamicCache
AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)
from eval_loops import make_multihop_benchmark, extract_node

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
items = make_multihop_benchmark()
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
model.eval()
lm = model.model.language_model
PAD, EOS = 199999, 200006

def render(it):
    return tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                   add_generation_prompt=True, reasoning_effort="none") \
           + "<|message_model|><|content_text|>"

@torch.no_grad()
def gen1(it, p, max_new=8):
    lm.config.loop_num_passes = p
    enc = tok(render(it), return_tensors="pt").to("cuda")
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=EOS,
                         pad_token_id=PAD, cache=DynamicCache(config=model.config))
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

# determinism: same item twice, and batch-1 repeated after other work
a = [gen1(items[9], 3) for _ in range(3)]
print("determinism p=3 (same item x3):", a, "identical:", len(set(a)) == 1, flush=True)
b = [gen1(items[9], 12) for _ in range(2)]
print("determinism p=12 (same item x2):", b, "identical:", len(set(b)) == 1, flush=True)

total = 0.0
for p in (1, 3, 6, 9, 12, 16, 24):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    preds = [gen1(it, p) for it in items]
    torch.cuda.synchronize(); dt = time.time() - t0; total += dt
    acc = sum(extract_node(pr) == it["answer"] for pr, it in zip(preds, items)) / len(items)
    by = {}
    for pr, it in zip(preds, items):
        by.setdefault(it["hops"], []).append(int(extract_node(pr) == it["answer"]))
    print(f"[p={p:2d}] bs1x32 {dt:6.2f}s ({dt/32*1000:5.0f}ms/item) acc={acc:.3f} "
          f"by_hops={ {h: round(sum(v)/len(v),2) for h,v in sorted(by.items())} } "
          f"peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    print("    sample:", [repr(x.strip()[:14]) for x in preds[:5]], flush=True)
print(f"TOTAL for 7 depths, one mode: {total:.1f}s  -> est 2 modes (grid of 6): "
      f"{2*(total - dt):.0f}s", flush=True)
