"""Environment / throughput check for Qwen3.5-9B on the remote worker (diagnostic only)."""
import importlib, time, torch, json
for m in ["fla", "causal_conv1d", "flash_attn", "vllm"]:
    try:
        importlib.import_module(m); print("have", m)
    except Exception as e:
        print("missing", m, type(e).__name__)
from transformers import AutoTokenizer, AutoModelForCausalLM
MID = "Qwen/Qwen3.5-9B"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda")
model.eval()
print("load_s", round(time.time() - t0, 1), type(model).__name__, "layers", model.config.num_hidden_layers if hasattr(model.config, "num_hidden_layers") else model.config.text_config.num_hidden_layers)
msgs = [{"role": "user", "content": "Answer with YES or NO only. Is 2+2=4?"}]
for kw in [{}, {"enable_thinking": False}]:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    print(repr(s[-200:]))
for w in ["YES", "NO", " YES", " NO", "VIOLATION", "CLEAN", " VIOLATION", " CLEAN", "A", "B"]:
    print(w, tok.encode(w, add_special_tokens=False))
s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(s, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=20, do_sample=False)
print("gen:", repr(tok.decode(out[0, ids.input_ids.shape[1]:])))
for L in [1024, 2048, 4096]:
    x = torch.randint(1000, 50000, (1, L), device="cuda")
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        o = model(input_ids=x, output_hidden_states=True, use_cache=False)
    torch.cuda.synchronize(); print("fwd", L, round(time.time() - t, 3), "n_hidden", len(o.hidden_states), tuple(o.hidden_states[-1].shape))
for B in [8]:
    x = torch.randint(1000, 50000, (B, 2048), device="cuda")
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        o = model(input_ids=x, use_cache=False)
    torch.cuda.synchronize(); print("fwd batch", B, "x2048", round(time.time() - t, 3))
# generation throughput (batched)
s2 = [tok.apply_chat_template([{"role": "user", "content": f"Write a short paragraph about topic {i}."}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in range(16)]
tok.padding_side = "left"
b = tok(s2, return_tensors="pt", padding=True).to("cuda")
torch.cuda.synchronize(); t = time.time()
with torch.no_grad():
    g = model.generate(**b, max_new_tokens=128, do_sample=False)
torch.cuda.synchronize(); print("gen 16x128", round(time.time() - t, 2), "s")
print("mem GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
