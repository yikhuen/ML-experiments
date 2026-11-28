import time, torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.utils import logging as hl
from PIL import Image
t0 = time.time()
MID = "thinkingmachines/Inkling-2-Mini"
proc = AutoProcessor.from_pretrained(MID)
model, info = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
print("LOADINFO", {k: (len(v), list(v)[:8]) for k, v in info.items()})
model.eval(); model.requires_grad_(False)
print("load_s", time.time() - t0)
w = model.model.language_model.layers[19].mlp.experts.down_proj[3]
print("weight stats", w.float().std().item(), w.float().abs().max().item(), w.flatten()[:8].tolist())
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hiii"}]}]
txt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False); print("TEMPLATE:", repr(txt))
img = Image.new("RGB", (120, 80), (200, 30, 30))
inp = proc(text=[txt], images=[img], return_tensors="pt")
print({k: (tuple(v.shape), v.dtype) for k, v in inp.items()}, inp["image_grid_thw"].tolist())
print("ids", inp["input_ids"][0].tolist())
inp = inp.to("cuda")
with torch.no_grad():
    g = model.generate(**inp, max_new_tokens=200, do_sample=False)
print("GEN:", repr(proc.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)))
pv = inp["pixel_values"].to(torch.bfloat16).requires_grad_(True)
t1 = time.time()
out = model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], pixel_values=pv, image_grid_thw=inp["image_grid_thw"])
out.logits[0, -1].float().logsumexp(-1).backward()
print("BACKWARD OK grad norm", pv.grad.float().norm().item(), "fwd+bwd s", time.time() - t1, "peak GB", torch.cuda.max_memory_allocated() / 1e9)
print("total_s", time.time() - t0)
