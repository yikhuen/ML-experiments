import torch, json, logging
from transformers import AutoTokenizer
from transformers.models.inkling2_loop import modeling_inkling2_loop as M
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration as C
MODEL_ID="thinkingmachines/Inkling-2-Mini"

# capture missing/unexpected keys
out = C.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
model, info = out
print("=== LOADING INFO ===")
for k,v in info.items():
    print(f"{k}: n={len(v)}")
    for x in list(v)[:25]: print("    ", x)

# how are expert weights represented?
tc = model.config.text_config
L = model.model.language_model.layers[0]
print("\n=== layer0 mlp ===", type(L.mlp).__name__)
for n,p in L.mlp.named_parameters(recurse=True):
    print(f"   {n:55s} {tuple(p.shape)} {p.dtype}")
print("\n=== expert-related source in modeling (weight_scale handling) ===")
import inspect, re
src = inspect.getsource(M)
for m in re.finditer(r".*weight_scale.*", src):
    print("   ", m.group(0).strip()[:160])
print("\nblock boundary flags:", [(i, l.is_block_boundary, l.attention_type) for i,l in enumerate(model.model.language_model.layers)])
