import torch, time, json, sys
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration as C
sys.path.insert(0,"experiments/loop-ink-02")
MODEL_ID="thinkingmachines/Inkling-2-Mini"
tok=AutoTokenizer.from_pretrained(MODEL_ID)
print("gen cfg:", open("/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/generation_config.json").read())
print("pad:", tok.pad_token, tok.pad_token_id, "eos:", tok.eos_token, tok.eos_token_id, "padding_side:", tok.padding_side)
model=C.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
model.eval()
tc=model.config.text_config

from eval_loops import make_multihop_benchmark, extract_node
items=make_multihop_benchmark()
print("n items", len(items), "hops dist", {h: sum(1 for i in items if i["hops"]==h) for h in (4,8,12,16)})
print("\n--- prompt example (4 hops) ---"); print(items[0]["prompt"][:500])

for eff in ("none","low"):
    txt=tok.apply_chat_template([{"role":"user","content":items[0]["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort=eff)
    print(f"\n[effort={eff}] prompt head: {txt[:150]!r}")
    enc=tok(txt, return_tensors="pt").to("cuda")
    print("  prompt tokens:", enc["input_ids"].shape)
    t=time.time(); out=model.generate(**enc, max_new_tokens=64, do_sample=False); dt=time.time()-t
    gen=tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=False)
    print(f"  {dt:.1f}s -> {gen[:300]!r}")
    print("  extract:", extract_node(gen), "gold:", items[0]["answer"])

# token length distribution of prompts
tok.padding_side="left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
lens=[len(tok(tok.apply_chat_template([{"role":"user","content":i["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort="none"))["input_ids"]) for i in items]
print("\nprompt token lens: min",min(lens),"max",max(lens),"mean",sum(lens)/len(lens))

# timing vs num_passes, batched
for P in (1,3,16):
    tc.loop_num_passes=P
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    batch=items[:8]
    txts=[tok.apply_chat_template([{"role":"user","content":i["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort="none") for i in batch]
    enc=tok(txts, return_tensors="pt", padding=True).to("cuda")
    t=time.time(); out=model.generate(**enc, max_new_tokens=24, do_sample=False); torch.cuda.synchronize(); dt=time.time()-t
    print(f"P={P:2d} batch8 x24tok: {dt:5.1f}s  peakmem {torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
    for j in range(2):
        g=tok.decode(out[j, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"     -> {g[:120]!r} pred={extract_node(g)} gold={batch[j]['answer']}")
