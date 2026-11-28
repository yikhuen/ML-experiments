"""Fast smoke test: does the engine run, do hooks fire per pass, how long per item?"""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import loop_engine
from eval_loops import MODEL_ID, make_multihop_benchmark, extract_node

items = make_multihop_benchmark()
sub = items[0:2] + items[8:10] + items[16:18] + items[24:26]   # 2 per hop bucket
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16,
                                             device_map="cuda", trust_remote_code=True)
model.eval()
print(f"loaded {time.time()-t0:.0f}s", flush=True)

for mit in (False, True):
    for p in (3, 12):
        t0 = time.time()
        res = loop_engine.run_looped_batch(model, tok, sub, num_passes=p, mitigated=mit)
        dt = time.time() - t0
        ns = res["norm_stats"]
        acc = sum(extract_node(pr) == it["answer"] for pr, it in zip(res["predictions"], sub)) / len(sub)
        print(f"[mit={int(mit)} p={p:2d}] {dt:5.1f}s ({dt/len(sub)*1000:4.0f}ms/item) acc={acc:.2f} "
              f"passes_observed={ns['passes_observed']} ok={ns['passes_observed_ok']}", flush=True)
        print(f"   norms={ns['hidden_norm_by_pass']}", flush=True)
        print(f"   cos  ={ns['cos_prev_pass_by_pass']}", flush=True)
        print(f"   growth={ns.get('norm_growth_ratio')} osc={ns.get('oscillation_index')} "
              f"halt={ns.get('halt_fraction')}@{ns.get('halt_pass_mean')}", flush=True)
        print(f"   preds={[x[:12] for x in res['predictions']]}", flush=True)
