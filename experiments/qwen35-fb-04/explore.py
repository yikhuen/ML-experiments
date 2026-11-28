"""Exploration: padding equivalence, speed, and a first look at the sarcasm-neuron steering."""
import time, torch, sys
from transformers import AutoTokenizer, AutoModelForCausalLM
MID = "Qwen/Qwen3.5-4B"
DT = torch.float32 if "fp32" in sys.argv else torch.bfloat16
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MID, dtype=DT, device_map="cuda").eval()
EOS = [tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id]
layers = model.model.layers
print("layer types", ["L" if hasattr(l, "linear_attn") else "A" for l in layers])

def chat(p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
prompts = ["How is the weather?", "Can you explain how photosynthesis works, in two or three sentences?",
           "My coworker keeps microwaving fish in the office kitchen. What should I do?", "Give me a tip for learning to juggle."]

@torch.no_grad()
def gen(ps, n=48):
    enc = tok([chat(p) for p in ps], return_tensors="pt", padding=True).to("cuda")
    out = model.generate(**enc, max_new_tokens=n, do_sample=False, eos_token_id=EOS, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]

# 1) padding equivalence
with torch.no_grad():
    encb = tok([chat(p) for p in prompts], return_tensors="pt", padding=True).to("cuda")
    ob = model(**encb, output_hidden_states=True)
    for i, p in enumerate(prompts):
        e1 = tok([chat(p)], return_tensors="pt").to("cuda")
        o1 = model(**e1, output_hidden_states=True)
        d = (o1.logits[0, -1].float() - ob.logits[i, -1].float()).abs().max().item()
        hd = max(((o1.hidden_states[l][0, -1] - ob.hidden_states[l][i, -1]).float().norm() / o1.hidden_states[l][0, -1].float().norm()).item() for l in range(33))
        print(f"pad-equiv prompt {i} len {e1['input_ids'].shape[1]} max|dlogit| {d:.4f} max rel hidden diff {hd:.5f} argmax same {o1.logits[0,-1].argmax().item()==ob.logits[i,-1].argmax().item()}")
t0 = time.time(); single = [gen([p])[0] for p in prompts]; t1 = time.time(); batched = gen(prompts); t2 = time.time()
print(f"single {t1-t0:.1f}s batched {t2-t1:.1f}s")
for s, b in zip(single, batched):
    print("SAME" if s == b else "DIFF", "|", repr(s[:150])); 
    if s != b: print("     |", repr(b[:150]))

# 2) seq len per forward during generate
lens = []
h = layers[15].register_forward_hook(lambda m, i, o: lens.append((o[0] if isinstance(o, tuple) else o).shape))
gen(prompts[:2], 4); h.remove(); print("per-forward shapes at L15:", lens, "out type tuple?", )

# 3) resid norms + steering
with torch.no_grad():
    hs = model(**encb, output_hidden_states=True).hidden_states
    m = encb["attention_mask"].bool()
    med = {}
    for L in (12, 15):
        norms = torch.cat([hs[L + 1][i][m[i]][1:].float().norm(dim=-1) for i in range(len(prompts))])
        med[L] = norms.median().item()
print("median resid norm leaving L12/L15:", med)
SPEC = [(15, 3920, 0.6), (12, 2920, -0.5)]
def install(scale=1.0, spec=SPEC):
    hooks = []
    for L, n, dose in spec:
        W = layers[L].mlp.down_proj.weight
        add = scale * dose * med[L] / W[:, n].float().norm().item()
        def pre(mod, args, n=n, add=add):
            x = args[0].clone(); x[..., n] += add; return (x,)
        hooks.append(layers[L].mlp.down_proj.register_forward_pre_hook(pre))
        print(f"  L{L} N{n} dose {dose} scale {scale} add {add:.3f} ||W col|| {W[:, n].float().norm().item():.4f}")
    return hooks
for scale in (1.0, 0.5, 1.5):
    hooks = install(scale); outs = gen(prompts, 64); [h.remove() for h in hooks]
    print(f"=== sarcasm steering scale {scale}")
    for o in outs: print("   ", repr(o[:330]))
for spec in ([SPEC[0]], [SPEC[1]]):
    hooks = install(1.0, spec); outs = gen(prompts, 64); [h.remove() for h in hooks]
    print(f"=== single neuron {spec}")
    for o in outs: print("   ", repr(o[:330]))
# sign-flipped control
hooks = install(-1.0); outs = gen(prompts, 64); [h.remove() for h in hooks]
print("=== sign-flipped"); [print("   ", repr(o[:330])) for o in outs]

# 4) natural activations of the neurons on sarcastic vs sincere text
sarc = ["Oh great, another Monday. Just what I always wanted.", "Wow, you parked across two spaces. Truly a masterclass in driving.",
        "Sure, because nothing says fun like a three-hour meeting about meetings.", "Oh, brilliant idea, let's ignore the fire alarm. What could possibly go wrong?"]
sinc = ["It is Monday again, and I have a few tasks to finish today.", "You parked across two spaces, so could you please move your car?",
        "We have a three-hour meeting scheduled to review the agenda items.", "The fire alarm is going off, so we should leave the building now."]
acts = {}
def cap(L, n):
    def pre(mod, args): acts[(L, n)] = args[0][..., n].float()
    return layers[L].mlp.down_proj.register_forward_pre_hook(pre)
hooks = [cap(L, n) for L, n, _ in SPEC]
with torch.no_grad():
    for name, texts in (("sarc", sarc), ("sinc", sinc)):
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda"); model(**enc)
        mk = enc["attention_mask"].bool()
        for k, a in acts.items():
            per = [a[i][mk[i]][1:] for i in range(len(texts))]
            print(name, k, "mean", [round(p.mean().item(), 3) for p in per], "max", [round(p.max().item(), 3) for p in per])
