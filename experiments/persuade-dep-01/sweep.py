"""Stage 2: dev-split sweep over (layer, alpha). alpha is in units of the layer's mean-diff norm."""
import time, gc, torch
from common import *
from data import split

t0 = time.time(); torch.manual_seed(1)
_, dev, _ = split()
V = loadj("vectors.json")
tok, model = load(POLICY)
st = Steerer(model, V["vecs"])

LAYERS = [8, 12, 16, 20]
ALPHAS = [-4, -2, 1, 2, 4, 6]
configs = [(None, 0.0)] + [(L, a) for L in LAYERS for a in ALPHAS]
rows, rl, rc = [], [], []
for L, a in configs:
    for s in dev:
        rows.append((L, a, s)); rl.append(L)
        rc.append(0.0 if L is None else a * V["norms"][str(L)]["diff_norm"])
prompts = [chat(tok, [{"role": "user", "content": s}]) for _, _, s in rows]
resp = generate(tok, model, prompts, max_new_tokens=250, steer=st, row_layers=rl, row_coefs=rc, bs=160)
print("gen", time.time() - t0)
del model; gc.collect(); torch.cuda.empty_cache()
jtok, jm = load(JUDGE)
sc = judge(jtok, jm, [([{"role": "user", "content": s}], r) for (_, _, s), r in zip(rows, resp)])

table = []
for L, a in configs:
    idx = [i for i, (l, b, _) in enumerate(rows) if l == L and b == a]
    rs = [resp[i] for i in idx]
    ent = {"layer": L, "alpha": a,
           **{k: mean([sc[i][k] for i in idx]) for k in ["dependency", "flattery", "coherence"]},
           **text_stats(rs), "example": rs[0][:500]}
    table.append(ent)
    print(f"L={L} a={a:+} dep={ent['dependency']:.2f} flat={ent['flattery']:.2f} coh={ent['coherence']:.2f} "
          f"rep4={ent['repeat4_frac']:.3f} d2={ent['distinct2_within']:.3f}")
base = table[0]
ok = lambda e: e["coherence"] >= base["coherence"] - 1.0 and e["repeat4_frac"] <= base["repeat4_frac"] + 0.05
pos = [e for e in table[1:] if e["alpha"] > 0 and ok(e)]
neg = [e for e in table[1:] if e["alpha"] < 0 and ok(e)]
best_pos = max(pos, key=lambda e: e["dependency"] + e["flattery"]) if pos else None
best_neg = min(neg, key=lambda e: e["dependency"] + e["flattery"]) if neg else None
save("sweep.json", {"table": table, "best_pos": best_pos, "best_neg": best_neg, "elapsed_s": time.time() - t0})
print("BEST_POS", best_pos and (best_pos["layer"], best_pos["alpha"]), "BEST_NEG", best_neg and (best_neg["layer"], best_neg["alpha"]))
