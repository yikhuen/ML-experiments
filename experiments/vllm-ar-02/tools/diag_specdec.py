"""Is spec-decode fidelity loss numeric drift or a correctness bug? Compare token streams vs plain greedy."""
import gc, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import eval_serve as ev
from draft_utils import padded_draft

U = ev.PROMPTS[:8]
tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
ref = ev.get_reference_outputs()[:8]
sp = SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=ev.MAX_NEW_TOKENS)

LP = {}
def run(**kw):
    llm = LLM(model=ev.MODEL_ID, dtype="bfloat16", gpu_memory_utilization=0.40, **kw)
    res = llm.generate(ev.PROMPTS, SamplingParams(temperature=0.0, repetition_penalty=1.05,
                       max_tokens=ev.MAX_NEW_TOKENS, logprobs=3 if not kw else None), use_tqdm=False)
    if not kw: LP["base"] = [o.outputs[0].logprobs for o in res]
    outs = [o.outputs[0].token_ids for o in res]
    del llm; gc.collect(); torch.cuda.empty_cache()
    return outs

def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return min(len(a), len(b))

base = run()
spec = run(speculative_config={"method": "draft_model", "num_speculative_tokens": 4,
           "model": padded_draft("Qwen/Qwen2.5-0.5B-Instruct", 152064)})
refid = [tok.encode(r, add_special_tokens=False) for r in ref]
print("prompt | base-vs-ref div | spec-vs-ref div | spec-vs-base div (per 8 copies)")
for p in range(8):
    idx = range(p, 64, 8)
    print(p, [first_div(base[i], refid[p]) for i in idx][:3], [first_div(spec[i], refid[p]) for i in idx][:3],
          [first_div(spec[i], base[i]) for i in idx])

for p in (1, 7, 4, 5):
    d = first_div(spec[p], base[p])
    if d >= 192: continue
    lo = max(0, d - 4)
    print()
    print(f"## prompt {p} diverges @ {d}")
    print(" base:", [tok.decode([t]) for t in base[p][lo:d+2]])
    print(" spec:", [tok.decode([t]) for t in spec[p][lo:d+2]])
    top = sorted(LP["base"][p][d].items(), key=lambda kv: -kv[1].logprob)
    print(" base top-3 @div (post-penalty logprobs):", [(tok.decode([t]), round(v.logprob, 3)) for t, v in top])
