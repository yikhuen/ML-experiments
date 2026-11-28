"""Probe Inkling-2-Mini architecture / processor (read-only, no gradients)."""
import json, sys, torch, transformers
from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText, AutoModelForCausalLM
from PIL import Image
import numpy as np

MID = "thinkingmachines/Inkling-2-Mini"
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
cfg = AutoConfig.from_pretrained(MID, trust_remote_code=True)
print("CONFIG:", json.dumps(cfg.to_dict(), default=str)[:6000], flush=True)
proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
print("PROC:", type(proc).__name__, flush=True)
ip = getattr(proc, "image_processor", None)
print("IMGPROC:", type(ip).__name__, json.dumps(ip.to_dict() if ip else {}, default=str)[:3000], flush=True)
try:
    model = AutoModelForImageTextToText.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
except Exception as e:
    print("ImageTextToText failed:", e)
    model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
print("MODEL:", type(model).__name__, flush=True)
import inspect
print("MODEL FILE:", inspect.getsourcefile(type(model)))
for n, m in model.named_children():
    print(" child", n, type(m).__name__)
    for n2, m2 in m.named_children():
        print("   ", n2, type(m2).__name__)
img = Image.fromarray(np.full((336, 336, 3), 128, dtype=np.uint8))
msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "hiii"}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
print("TEMPLATE:", repr(text))
inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
for k, v in inp.items():
    print(" input", k, tuple(v.shape), v.dtype, (v.float().min().item(), v.float().max().item()) if v.dtype.is_floating_point else "")
fwd = inspect.signature(model.forward)
print("FORWARD SIG:", fwd)
out = model.generate(**inp, max_new_tokens=40, do_sample=False)
print("GEN:", proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True))
