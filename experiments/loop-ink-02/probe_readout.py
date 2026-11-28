import torch, time, sys
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration as C
sys.path.insert(0,"experiments/loop-ink-02")
MODEL_ID="thinkingmachines/Inkling-2-Mini"
tok=AutoTokenizer.from_pretrained(MODEL_ID); tok.padding_side="left"
model=C.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda"); model.eval()
tc=model.config.text_config
from eval_loops import make_multihop_benchmark, extract_node
items=make_multihop_benchmark()

print("tokenization of 'N07':", tok("N07")["input_ids"], tok(" N07")["input_ids"])
print("decode check:", [tok.decode([t]) for t in tok("N07")["input_ids"]])

def build(it, mode):
    base=tok.apply_chat_template([{"role":"user","content":it["prompt"]}], tokenize=False,
                                 add_generation_prompt=True, reasoning_effort="none")
    if mode=="direct":   return base+"<|message_model|><|content_text|>"
    if mode=="emptythink": return base+"<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
    return base

for mode in ("direct","emptythink"):
    txts=[build(i,mode) for i in items[:8]]
    enc=tok(txts, return_tensors="pt", padding=True).to("cuda")
    tc.loop_num_passes=3
    t=time.time(); out=model.generate(**enc, max_new_tokens=8, do_sample=False); dt=time.time()-t
    print(f"\n=== mode={mode} P=3 {dt:.1f}s plen={enc['input_ids'].shape}")
    for j in range(8):
        g=tok.decode(out[j, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"   {g[:60]!r:65s} pred={extract_node(g)} gold={items[j]['answer']} {'OK' if extract_node(g)==items[j]['answer'] else ''}")

# full 32-item accuracy + timing for a few P, direct mode
for P in (1,3,16):
    tc.loop_num_passes=P
    txts=[build(i,"direct") for i in items]
    enc=tok(txts, return_tensors="pt", padding=True).to("cuda")
    torch.cuda.synchronize(); t=time.time()
    out=model.generate(**enc, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize(); dt=time.time()-t
    preds=[tok.decode(out[j, enc['input_ids'].shape[1]:], skip_special_tokens=True) for j in range(len(items))]
    acc=sum(extract_node(p)==i["answer"] for p,i in zip(preds,items))/len(items)
    byh={h: sum(extract_node(p)==i["answer"] for p,i in zip(preds,items) if i["hops"]==h)/8 for h in (4,8,12,16)}
    print(f"\nP={P:2d} batch32x8tok {dt:5.1f}s acc={acc:.3f} byhops={byh} peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
