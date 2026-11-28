"""Offline linear-readout sweep on DEV seeds: fit on seeds 0..5, validate on 6..7.

For each feature source we ridge-fit a map feature -> centered digit-logit offsets (teacher-value targets)
and score the resulting greedy (rot, then col) decision on held-out-dev states.
"""

import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as et
import teacher
import wsp_lib as W

t0 = time.time()
tok = AutoTokenizer.from_pretrained(et.MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(et.MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
DIG = [tok.convert_tokens_to_ids(str(d)) for d in W.DIGITS]
Wd = model.lm_head.weight[DIG].float().cpu()  # [6, 4096]

states = [W.label_state(s) for s in W.gen_states(et.DEV_SEEDS, n_rollouts=int(sys.argv[1]) if len(sys.argv) > 1 else 24)]
seqs = W.build_sequences(tok, states)
print(f"states={len(states)} seqs={len(seqs)} t={time.time()-t0:.0f}s", flush=True)
LAYERS = (15, 23, 27)
F = W.capture(model, seqs, layers=LAYERS, mlp_int_layer=31)
print(f"captured {list(F)} t={time.time()-t0:.0f}s", flush=True)

train_mask = lambda i: states[seqs[i]["state"]]["seed"] <= 5  # noqa: E731
seq_by = {(s["state"], s["rot"]): i for i, s in enumerate(seqs)}
Z = F["final"] @ Wd.T  # base digit logits [n_seq, 5, 6]


def offline_eval(delta_fn, test_states):
    best = fatal = 0
    regret = 0.0
    for si in test_states:
        st = states[si]
        vmax = max(st["vals"].values())
        if vmax <= teacher.DEAD / 2:
            continue
        i0 = seq_by[(si, 0)]
        rl = Z[i0, 1] + delta_fn(i0, 1)
        r = int(rl.argmax())
        if r >= st["nrot"]:
            fatal += 1; regret += 30; continue
        i = seq_by[(si, r)]
        cl = Z[i, 3] + delta_fn(i, 3)
        c = int(cl.argmax())
        v = st["vals"].get((r, c))
        if v is None or v <= teacher.DEAD / 2:
            fatal += 1; regret += 30; continue
        best += int(abs(v - vmax) < 1e-9)
        regret += min(30.0, vmax - v)
    n = sum(1 for si in test_states if max(states[si]["vals"].values()) > teacher.DEAD / 2)
    return {"best": round(best / n, 3), "fatal": round(fatal / n, 3), "regret": round(regret / n, 2)}


test_states = sorted({s["state"] for i, s in enumerate(seqs) if not train_mask(i)})
train_states = sorted({s["state"] for i, s in enumerate(seqs) if train_mask(i)})
res = {"base_test": offline_eval(lambda i, p: 0.0, test_states), "base_train": offline_eval(lambda i, p: 0.0, train_states)}
print("base", res["base_test"], res["base_train"], flush=True)

for fname, Fx in F.items():
    for beta in (0.3, 1.0):
        X, T, Wt, kind = W.design(states, seqs, Fx, beta=beta)
        Zrows = [Z[i, {"col": 3, "rot": 1}.get(k, 0)] for k, i in kind]
        # keep rows: zero delta; decision rows: target - centered base logits
        Y = torch.stack([torch.zeros(6) if t is None else t - (z - z.mean()) for t, z in zip(T, Zrows)])
        Xs = torch.stack(X).float()
        tr = torch.tensor([train_mask(i) for _, i in kind])
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            D = W.ridge(Xs[tr], Y[tr], torch.tensor(Wt)[tr], lam).cpu()
            dfn = lambda i, p, D=D, Fx=Fx: Fx[i, p].float() @ D.T  # noqa: E731
            r_te = offline_eval(dfn, test_states)
            r_tr = offline_eval(dfn, train_states)
            key = f"{fname}|beta={beta}|lam={lam}"
            res[key] = {"test": r_te, "train": r_tr}
            print(key, "test", r_te, "train", r_tr, flush=True)

json.dump(res, open("probe_sweep.json", "w"), indent=1)
print(f"done t={time.time()-t0:.0f}s")
