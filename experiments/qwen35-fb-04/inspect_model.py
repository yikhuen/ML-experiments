"""Quick architecture probe for Qwen/Qwen3.5-4B (module names, shapes, chat template)."""
import time, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
MID = "Qwen/Qwen3.5-4B"
t0 = time.time()
cfg = AutoConfig.from_pretrained(MID)
print(type(cfg).__name__)
print(json.dumps({k: v for k, v in cfg.to_dict().items() if not isinstance(v, (dict, list)) or len(str(v)) < 300}, indent=1, default=str)[:3000])
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda")
print("load s", time.time() - t0, type(model).__name__)
names = [n for n, _ in model.named_modules()]
print("n modules", len(names))
for n in names:
    if n.count(".") <= 2 or ".layers.15" in n or ".layers.0." in n:
        m = model.get_submodule(n)
        extra = ""
        if hasattr(m, "weight") and m.weight is not None:
            extra = str(tuple(m.weight.shape)) + " " + str(m.weight.dtype)
        print(n, type(m).__name__, extra)
msgs = [{"role": "user", "content": "How is the weather?"}]
for kw in [{}, {"enable_thinking": False}]:
    try:
        print(repr(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)))
    except Exception as e:
        print("template err", kw, e)
print("eos", tok.eos_token, tok.eos_token_id, "pad", tok.pad_token, tok.pad_token_id, "bos", tok.bos_token)
print(model.generation_config)
ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
t0 = time.time()
out = model.generate(**ids, max_new_tokens=60, do_sample=False)
print("gen s", time.time() - t0)
print(repr(tok.decode(out[0][ids["input_ids"].shape[1]:])))
o = model(**ids, output_hidden_states=True)
print("n hidden", len(o.hidden_states), [round(h[0, 1:].float().norm(dim=-1).median().item(), 2) for h in o.hidden_states])
