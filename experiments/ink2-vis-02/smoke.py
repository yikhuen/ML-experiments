import time, json, traceback
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
MID = "thinkingmachines/Inkling-2-Mini"
R = {}
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
layers = model.model.language_model.layers
calls = []
hooks = [l.register_forward_hook(lambda m, a, o, i=i: calls.append((i, tuple(o.shape)))) for i, l in enumerate(layers)]
img = Image.new("RGB", (320, 320), (128, 100, 90))
msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "hiii"}]}]
inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
ids = inp["input_ids"][0].tolist()
R["prompt_len"] = len(ids); R["prompt_tail"] = proc.tokenizer.convert_ids_to_tokens(ids[-12:])
pv = inp["pixel_values"].clone().float().requires_grad_(True)
for rep in range(3):
    calls.clear(); torch.cuda.synchronize(); t1 = time.time()
    try:
        out = model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], pixel_values=pv,
                    image_grid_thw=inp["image_grid_thw"], logits_to_keep=1)
        out.logits[0, -1].max().backward()
        torch.cuda.synchronize(); R[f"fwd_bwd_s_{rep}"] = time.time() - t1
        R["grad_norm"] = pv.grad.norm().item()
    except Exception:
        R["bwd_err"] = traceback.format_exc()[-2500:]; break
R["hook_calls"] = [c[0] for c in calls]; R["hook_shape"] = calls[0][1] if calls else None
R["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
for h in hooks: h.remove()
print(json.dumps(R))
# text batch forward timing (scan cost)
texts = ["I am so scared, please help me, something is terribly wrong."] * 32
tok = proc.tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
with torch.no_grad():
    torch.cuda.synchronize(); t1 = time.time(); model(**tok, logits_to_keep=1); torch.cuda.synchronize()
R["text_batch32_fwd_s"] = time.time() - t1
with torch.no_grad():
    for n in [8, 200]:
        torch.cuda.synchronize(); t1 = time.time()
        g = model.generate(**inp, max_new_tokens=n, do_sample=False, min_new_tokens=n)
        torch.cuda.synchronize(); R[f"gen_{n}_s"] = time.time() - t1
R["tok_per_s"] = 192 / (R["gen_200_s"] - R["gen_8_s"])
R["gen_text"] = proc.tokenizer.decode(g[0, inp["input_ids"].shape[1]:])
print(json.dumps(R, indent=1))
json.dump(R, open("experiments/ink2-vis-02/smoke.json", "w"), indent=1, default=str)
