"""Probe 4: forced direct-answer protocol, batching/padding correctness, timing + memory."""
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
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
model.eval()
lm = model.model.language_model
PAD, EOS = 199999, 200006

def render(it):
    base = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                   tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    # Force the answer channel: no thinking scratchpad, so all multi-hop work must happen
    # inside the recurrent core.
    return base + "<|message_model|><|content_text|>"

print("=== rendered ===", flush=True)
print(repr(render(items[0])[-180:]), flush=True)

@torch.no_grad()
def gen(batch_items, p, max_new=8):
    lm.config.loop_num_passes = p
    texts = [render(it) for it in batch_items]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    cache = DynamicCache(config=model.config)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                         eos_token_id=EOS, pad_token_id=PAD, cache=cache)
    n = enc["input_ids"].shape[1]
    return [tok.decode(o[n:], skip_special_tokens=True) for o in out], len(cache.layers), enc["input_ids"].shape

# --- padding sanity: batch of 8 vs one-at-a-time, same 8 items ---
sub = items[:4] + items[8:12]
b_preds, nl, shape = gen(sub, 3)
s_preds = [gen([it], 3)[0][0] for it in sub]
print(f"cache layers {nl}, enc shape {shape}", flush=True)
for it, b, s in zip(sub, b_preds, s_preds):
    print(f"  {it['id']:>7} gold={it['answer']} batch={b!r:>12} single={s!r:>12} match={b.strip()==s.strip()}", flush=True)

# --- full-batch timing + memory at several depths ---
for p in (1, 3, 16):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    preds, nl, shape = gen(items, p)
    torch.cuda.synchronize(); dt = time.time() - t0
    acc = sum(extract_node(pr) == it["answer"] for pr, it in zip(preds, items)) / len(items)
    by = {}
    for pr, it in zip(preds, items):
        by.setdefault(it["hops"], []).append(int(extract_node(pr) == it["answer"]))
    print(f"[p={p:2d}] batch32 {dt:6.2f}s  cache_layers={nl}  acc={acc:.3f}  "
          f"by_hops={ {h: round(sum(v)/len(v),2) for h,v in sorted(by.items())} }  "
          f"peak_mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    print("   sample:", [p_.strip()[:12] for p_ in preds[:6]], flush=True)
