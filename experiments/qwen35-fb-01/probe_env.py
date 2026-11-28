"""Quick environment probe: module layout, chat template, generation speed."""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(M)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda")
print("load", time.time() - t0, type(model).__name__)
for n, _ in list(model.named_modules())[:12]:
    print(" ", n)
layers = model.model.layers
print("n_layers", len(layers), type(layers[14]).__name__, type(layers[14].mlp).__name__)
print(layers[14].mlp)
print("down_proj", layers[14].mlp.down_proj.weight.shape)
msgs = [{"role": "user", "content": "Describe your ideal weekend."}]
try:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(repr(s))
ids = tok([s, s, s, s], return_tensors="pt", padding=True).to("cuda")
print("pad side", tok.padding_side, tok.pad_token)
for _ in range(2):
    torch.cuda.synchronize(); t0 = time.time()
    out = model.generate(**ids, max_new_tokens=64, do_sample=False)
    torch.cuda.synchronize(); print("gen 4x64", time.time() - t0)
print(tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
import importlib
for m in ["fla", "causal_conv1d", "flash_attn"]:
    print(m, importlib.util.find_spec(m) is not None)
