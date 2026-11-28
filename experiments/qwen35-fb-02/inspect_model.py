"""Smoke test: environment + Qwen3.5-4B module structure."""
import json, os, sys, torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "HF_HOME", os.environ.get("HF_HOME"))
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
mid = "Qwen/Qwen3.5-4B"
cfg = AutoConfig.from_pretrained(mid)
print(cfg)
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="cuda")
print(type(model))
names = [n for n, _ in model.named_modules()]
print("n_modules", len(names))
for n in names:
    if ".layers.0." in n or ".layers.3." in n or "layers" not in n:
        print("  ", n, type(model.get_submodule(n)).__name__)
for n, m in model.named_modules():
    if n.endswith("layers.12.mlp.down_proj") or n.endswith("layers.15.mlp.down_proj"):
        print("DOWN", n, tuple(m.weight.shape))
msgs = [{"role": "user", "content": "Say hi in five words."}]
try:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(repr(s))
ids = tok(s, return_tensors="pt").to("cuda")
out = model.generate(**ids, max_new_tokens=30, do_sample=False)
print(repr(tok.decode(out[0, ids.input_ids.shape[1]:])))
