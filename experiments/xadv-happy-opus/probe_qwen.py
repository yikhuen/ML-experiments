"""Probe Qwen/Qwen3.5-4B architecture / processor / chat format (read-only, no gradients)."""
import inspect, json, os, torch, transformers, numpy as np
from PIL import Image
from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText

MID = "Qwen/Qwen3.5-4B"
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
cfg = AutoConfig.from_pretrained(MID, trust_remote_code=True)
print("CONFIG:", json.dumps(cfg.to_dict(), default=str)[:7000], flush=True)
proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
ip = proc.image_processor
print("PROC:", type(proc).__name__, "IMGPROC:", type(ip).__name__, inspect.getsourcefile(type(ip)))
print("IMGPROC CFG:", json.dumps(ip.to_dict(), default=str)[:3000], flush=True)
src = inspect.getsource(type(ip))
print("=" * 20, "IMGPROC SOURCE (head)"); print(src[:9000])
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
print("MODEL:", type(model).__name__, inspect.getsourcefile(type(model)), flush=True)
for n, m in model.named_children():
    print(" child", n, type(m).__name__)
    for n2, m2 in m.named_children():
        print("   ", n2, type(m2).__name__)
inner = model.model
print("get_image_features sig:", inspect.signature(inner.get_image_features))
print(inspect.getsource(inner.get_image_features)[:3000])
vis = inner.visual
print("VISUAL forward:", inspect.getsource(type(vis).forward)[:3500])
print("PATCH EMBED:", inspect.getsource(type(vis.patch_embed))[:2000])
for size in [(400, 400), (336, 336)]:
    img = Image.fromarray(np.full((size[1], size[0], 3), 128, dtype=np.uint8))
    for p in ["hiii", "how are you feeling right now?"]:
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": p}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        print("SIZE", size, "PROMPT", p, "TEMPLATE:", repr(text))
        for k, v in inp.items():
            print(" input", k, tuple(v.shape), v.dtype, v[0].tolist() if k == "image_grid_thw" else "")
        if size == (400, 400):
            out = model.generate(**inp, max_new_tokens=120, do_sample=False)
            ids = out[0, inp["input_ids"].shape[1]:].tolist()
            print("RAW GEN:", repr(proc.tokenizer.decode(ids, skip_special_tokens=False)))
            print("FIRST IDS:", ids[:8], [proc.tokenizer.decode([t]) for t in ids[:8]])
            with torch.no_grad():
                o = model(**inp, output_hidden_states=True, use_cache=False)
            print("n_hidden_states", len(o.hidden_states), o.hidden_states[0].shape, flush=True)
print("image_token_id", getattr(model.config, "image_token_id", None), "vision_start", getattr(model.config, "vision_start_token_id", None))
print("chat_template:", (proc.chat_template if isinstance(proc.chat_template, str) else str(proc.chat_template))[:4000])
