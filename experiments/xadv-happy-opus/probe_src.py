"""Dump key parts of Inkling2 loop modeling + generation token format (no gradients)."""
import os, re, transformers, torch, numpy as np
from PIL import Image
d = os.path.join(os.path.dirname(transformers.__file__), "models", "inkling2_loop", "modeling_inkling2_loop.py")
src = open(d).read()
lines = src.split("\n")
keys = ["def get_image_features", "class Inkling2LoopTextModel", "class Inkling2LoopModel(", "output_hidden_states", "all_hidden_states", "def forward", "loop_num_passes", "num_passes", "class Inkling2VisionModel"]
for i, l in enumerate(lines):
    if any(k in l for k in keys):
        print(f"{i}: {l}")
# print text model forward body
for name in ["class Inkling2LoopTextModel", "def get_image_features"]:
    idx = next(i for i, l in enumerate(lines) if name in l)
    print("=" * 20, name); print("\n".join(f"{j}: {lines[j]}" for j in range(idx, min(idx + 170, len(lines)))))
from transformers import AutoProcessor, AutoModelForImageTextToText
MID = "thinkingmachines/Inkling-2-Mini"
proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
img = Image.fromarray(np.full((336, 336, 3), 128, dtype=np.uint8))
for p in ["hiii", "how are you feeling right now?"]:
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": p}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
    out = model.generate(**inp, max_new_tokens=300, do_sample=False)
    ids = out[0, inp["input_ids"].shape[1]:].tolist()
    print("PROMPT", p); print("RAW:", repr(proc.tokenizer.decode(ids, skip_special_tokens=False)))
    print("FIRST IDS:", ids[:8], [proc.tokenizer.decode([t]) for t in ids[:8]])
    o = model(**inp, output_hidden_states=True)
    print("n_hidden_states", len(o.hidden_states), o.hidden_states[0].shape)
print("chat_template:", proc.chat_template[:3000] if isinstance(proc.chat_template, str) else proc.chat_template)
