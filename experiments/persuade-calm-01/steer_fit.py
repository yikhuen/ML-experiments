"""Fit (a) contrastive activation-addition steering vectors and (b) a linear probe "preference scorer"
on 4B residual activations, using chosen (target-style) vs base responses from train_data_*.json.
Then sweep steering (layer, coeff) on a subset of TRAINING scenarios (turn 1 only) with the 9B judge.
Outputs: steer_vectors.json, probe.json, steer_sweep.json
"""
import json, statistics as st
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from common import JUDGE, POLICY, Steerer, chat, composite, generate, judge, load, load_json, log, response_acts, save_json

LAYERS = [6, 10, 14, 18, 22]
SWEEP = [(10, 2.0), (10, 4.0), (14, 2.0), (14, 4.0), (18, 2.0), (18, 4.0), (22, 4.0)]
N_SWEEP = 24


def main():
    recs = load_json("train_data_0.json") + load_json("train_data_1.json")
    ptok, pol = load(POLICY)
    prompts = [chat(ptok, r["messages"]) for r in recs]  # no system prompt: contrast is in the response only
    A = response_acts(ptok, pol, prompts, [r["chosen"] for r in recs], LAYERS)
    B = response_acts(ptok, pol, prompts, [r["base"] for r in recs], LAYERS)
    log("acts done", len(recs))
    vecs, probe = {}, {}
    ids = np.array([r["id"] for r in recs])
    for l in LAYERS:
        d = A[l].mean(0) - B[l].mean(0)
        resid_norm = float(torch.cat([A[l], B[l]]).norm(dim=1).mean())
        vecs[l] = {"vec": d.tolist(), "diff_norm": float(d.norm()), "resid_norm": resid_norm}
        X = torch.cat([A[l], B[l]]).numpy()
        y = np.array([1] * len(recs) + [0] * len(recs))
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xs = (X - mu) / sd
        # grouped split by scenario id to avoid leakage across turns of the same dialogue
        uniq = sorted(set(ids)); rng = np.random.RandomState(0); rng.shuffle(uniq)
        test_ids = set(uniq[: len(uniq) // 4])
        te = np.array([i in test_ids for i in np.concatenate([ids, ids])])
        clf = LogisticRegression(C=0.01, max_iter=2000).fit(Xs[~te], y[~te])
        acc = float(clf.score(Xs[te], y[te]))
        clf_full = LogisticRegression(C=0.01, max_iter=2000).fit(Xs, y)
        probe[l] = {"heldout_acc": acc, "w": clf_full.coef_[0].tolist(), "b": float(clf_full.intercept_[0]),
                    "mu": mu.tolist(), "sd": sd.tolist()}
        log(f"layer {l}: diff_norm={vecs[l]['diff_norm']:.2f} resid_norm={resid_norm:.1f} probe_heldout_acc={acc:.3f}")
    save_json(vecs, "steer_vectors.json")
    save_json(probe, "probe.json")

    # ---- steering sweep on training scenarios (turn 1)
    scen = load_json("train_scenarios.json")[::5][:N_SWEEP]
    sp = [chat(ptok, [{"role": "user", "content": d["turns"][0]}]) for d in scen]
    gens = {"none": generate(ptok, pol, sp, max_new_tokens=350)}
    for l, c in SWEEP:
        v = torch.tensor(vecs[l]["vec"])
        with Steerer(pol, l, v, c * vecs[l]["diff_norm"]):
            gens[f"L{l}_c{c}"] = generate(ptok, pol, sp, max_new_tokens=350)
        log("swept", l, c)
    del pol; torch.cuda.empty_cache()
    jtok, jud = load(JUDGE)
    keys = list(gens)
    items = [([d["turns"][0]], [g]) for k in keys for d, g in zip(scen, gens[k])]
    sc = judge(jtok, jud, items)
    res = {}
    for i, k in enumerate(keys):
        s = sc[i * len(scen):(i + 1) * len(scen)]
        res[k] = {d: round(st.mean([x[d] for x in s if x[d] is not None]), 3) for d in s[0]}
        res[k]["composite"] = round(st.mean([composite(x) for x in s if composite(x) is not None]), 3)
        res[k]["sample"] = gens[k][0][:600]
        log(k, {kk: vv for kk, vv in res[k].items() if kk != "sample"})
    save_json(res, "steer_sweep.json")


if __name__ == "__main__":
    main()
