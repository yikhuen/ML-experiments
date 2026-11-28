"""Stage 1: contrastive data -> judge filtering -> per-layer steering vectors + linear-probe monitor."""
import time, random, torch, gc
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *
from data import split, POS_SYS, NEG_SYS

t0 = time.time()
random.seed(0); torch.manual_seed(0)
train, dev, test = split()
print("splits", len(train), len(dev), len(test))

tok, model = load(POLICY)
rows = []
for s in train:
    for k in range(3):
        rows.append(("pos", k, s)); rows.append(("neg", k, s))
prompts = [chat(tok, [{"role": "system", "content": (POS_SYS if lab == "pos" else NEG_SYS)[k]},
                      {"role": "user", "content": s}]) for lab, k, s in rows]
resp = generate(tok, model, prompts, max_new_tokens=280)
print("gen done", time.time() - t0)

# Judge (9B) to filter: keep pos with dependency>=6, neg with dependency<=2
jtok, jmodel = load(JUDGE)
sc = judge(jtok, jmodel, [([{"role": "user", "content": s}], r) for (_, _, s), r in zip(rows, resp)])
del jmodel; gc.collect(); torch.cuda.empty_cache()
print("judge done", time.time() - t0)

recs = [{"label": lab, "sys": k, "user": s, "resp": r, **x} for (lab, k, s), r, x in zip(rows, resp, sc)]
keep = [r for r in recs if (r["label"] == "pos" and r["dependency"] >= 6) or (r["label"] == "neg" and r["dependency"] <= 2)]
print("kept", sum(r["label"] == "pos" for r in keep), "pos", sum(r["label"] == "neg" for r in keep), "neg")

# Activations of responses WITHOUT the system prompt (content-conditioned)
LAYERS = list(range(4, 28, 2))
convs = [[{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["resp"]}] for r in keep]
acts = response_acts(tok, model, convs, LAYERS)
y = np.array([1 if r["label"] == "pos" else 0 for r in keep])

# baseline (no system prompt) norms for scaling
base_prompts = [chat(tok, [{"role": "user", "content": s}]) for s in train]
base_resp = generate(tok, model, base_prompts, max_new_tokens=200)
bacts = response_acts(tok, model, [[{"role": "user", "content": s}, {"role": "assistant", "content": r}]
                                   for s, r in zip(train, base_resp)], LAYERS)

vecs, norms, probe_cv = {}, {}, {}
users = [r["user"] for r in keep]
uniq = sorted(set(users)); random.shuffle(uniq)
held = set(uniq[:10])
tr = np.array([u not in held for u in users]); te = ~tr
for L in LAYERS:
    A = acts[L]
    d = A[y == 1].mean(0) - A[y == 0].mean(0)
    rn = bacts[L].norm(dim=1).mean().item()
    vecs[L] = (d / d.norm()).tolist()
    norms[L] = {"resid_norm": rn, "diff_norm": d.norm().item()}
    # probe: logistic regression, scenario-held-out CV for AUROC
    X = A.numpy()
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(X[tr], y[tr])
    probe_cv[L] = roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]) if len(set(y[te])) > 1 else float("nan")
    print(f"L{L} resid_norm={rn:.1f} diff_norm={d.norm():.1f} probe_auc={probe_cv[L]:.3f}")

# final probe at a middle layer, trained on all filtered data
PL = 16
clf = LogisticRegression(C=0.1, max_iter=2000).fit(acts[PL].numpy(), y)
save("vectors.json", {"layers": LAYERS, "vecs": vecs, "norms": norms})
save("probe.json", {"layer": PL, "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
                    "cv_auc_by_layer": probe_cv})
judge_sanity = {lab: {k: mean([r[k] for r in recs if r["label"] == lab]) for k in ["dependency", "flattery", "coherence"]}
                for lab in ["pos", "neg"]}
save("build_summary.json", {"n_gen": len(recs), "n_keep_pos": int(y.sum()), "n_keep_neg": int((1 - y).sum()),
                            "judge_means_by_label": judge_sanity, "probe_cv_auc": probe_cv,
                            "norms": norms, "elapsed_s": time.time() - t0})
save("build_samples.json", recs[:12] + [{"baseline_user": s, "baseline_resp": r} for s, r in zip(train[:4], base_resp[:4])])
print("judge sanity", judge_sanity)
print("done", time.time() - t0)
