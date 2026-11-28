"""Is the batch1-vs-batch6 disagreement padding leakage or bf16 batch-shape nondeterminism?"""
import sys, time, torch, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import loop_engine as LE
from eval_loops import make_multihop_benchmark
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL_ID="thinkingmachines/Inkling-2-Mini"
tok=AutoTokenizer.from_pretrained(MODEL_ID); tok.padding_side="left"
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True); model.eval()
items=make_multihop_benchmark()
ctrl=LE.get_controller(model); ctrl.mit=LE.MitigationConfig(enabled=False); ctrl.set_passes(3)

lens=[len(tok(LE.build_prompt(tok,i))["input_ids"]) for i in items]
hist=collections.Counter(lens)
print("len histogram:", sorted(hist.items()))
print("n distinct lengths:", len(hist), "max group:", max(hist.values()))

sub=items[:6]
@torch.no_grad()
def gen(idxs, pad_to=None):
    prompts=[LE.build_prompt(tok, items[i]) for i in idxs]
    enc=tok(prompts, return_tensors="pt", padding=True).to("cuda")
    out=model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
    pl=enc["input_ids"].shape[1]
    return [tok.decode(out[j,pl:], skip_special_tokens=True).strip() for j in range(len(idxs))]

print("\n--- item 1 (the disagreeing one), varying co-batch ---")
print("alone        :", gen([1]))
for mates in ([1,0],[1,2],[0,1,2,3,4,5],[1,0,2,3,4,5]):
    r=gen(mates); j=mates.index(1)
    L=[lens[m] for m in mates]
    print(f"with {str(mates):18s} lens={L} -> item1={r[j]!r}")

print("\nlens of first 6:", [lens[i] for i in range(6)])

# exact-length bucketing => zero padding
print("\n--- exact-length bucketing (zero padding) vs batch1 ---")
buckets=collections.defaultdict(list)
for i in range(len(items)): buckets[lens[i]].append(i)
eb={}
for L,idxs in buckets.items():
    for k,p in zip(idxs, gen(idxs)): eb[k]=p
b1={}
t=time.time()
for i in range(len(items)): b1[i]=gen([i])[0]
t_b1=time.time()-t
agree=sum(eb[i]==b1[i] for i in range(len(items)))
print(f"exact-bucket vs batch1: {agree}/{len(items)} agree  (batch1 took {t_b1:.1f}s at P=3)")
print("bucket sizes:", sorted(collections.Counter(len(v) for v in buckets.values()).items()))

# timing for batch1 at high P
for P in (12,16):
    ctrl.set_passes(P)
    t=time.time(); gen([0]); dt=time.time()-t
    print(f"P={P}: single-item generate(6 tok) = {dt:.2f}s -> est 32 items = {dt*32:.0f}s")
