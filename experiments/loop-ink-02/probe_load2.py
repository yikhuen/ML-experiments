import json, torch, traceback, time
S="/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/"
hq=json.load(open(S+"hf_quant_config.json"))
print("hf_quant_config top keys:", list(hq.keys()))
print(json.dumps({k:v for k,v in hq.items() if k!="quantization"}, indent=2)[:800])
q=hq.get("quantization",{})
print("quantization keys:", list(q.keys())[:20])
for k in list(q.keys()):
    v=q[k]
    if k=="quantized_layers" or (isinstance(v,dict) and len(v)>20):
        print(f"  {k}: dict with {len(v)} entries; first 3:", list(v.items())[:3])
    else:
        print(f"  {k}: {json.dumps(v)[:400]}")

idx=json.load(open(S+"model.safetensors.index.json"))
wm=idx["weight_map"]
print("\nn tensors:", len(wm))
import re
# show the loop-relevant and a sample MoE expert tensor names
pats=["message_input","message_gate","model.language_model.layers.6.","final_input"]
for p in pats:
    names=[n for n in wm if p in n]
    print(f"\n--- {p}: {len(names)}")
    for n in sorted(names)[:25]: print("   ", n)
print("\n--- any _scale tensors:", sum(1 for n in wm if "scale" in n.lower()))
for n in sorted(n for n in wm if "scale" in n.lower())[:10]: print("   ", n)
