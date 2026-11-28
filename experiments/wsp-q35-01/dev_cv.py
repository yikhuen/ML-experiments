"""4-fold cross-validation over DEV seeds 0..7 of the closed-form lm_head digit-row edit (real game play).

Features are captured once for all dev states (lm_head input is unaffected by an lm_head edit), each fold fits
on 6 seeds and plays the 2 held-out seeds. Optional DAgger: roll out the edited model on the fit seeds,
label visited states with the teacher, refit.
usage: python dev_cv.py '{"configs":[{"lam":1e-3}], "rollouts":64, "dagger":1}'
"""

import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as et
import wsp_lib as W

cfg = {"configs": [{"lam": 1e-3}], "rollouts": 64, "dagger": 0, "folds": [[0, 1], [2, 3], [4, 5], [6, 7]]}
cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
print(cfg, flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(et.MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(et.MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
DIG = [tok.convert_tokens_to_ids(str(d)) for d in W.DIGITS]
W0 = model.lm_head.weight[DIG].clone()
Wd0 = W0.float().cpu()
KEYS = ["mean_lines_cleared", "mean_moves_survived", "mean_holes", "valid_move_rate", "composite_score"]

states = [W.label_state(s) for s in W.gen_states(et.DEV_SEEDS, n_rollouts=cfg["rollouts"])]
seqs = W.build_sequences(tok, states)
F = W.capture(model, seqs)["final"]
print(f"states={len(states)} seqs={len(seqs)} t={time.time()-t0:.0f}s", flush=True)


def subset(seed_set, st_list, sq_list, F_):
    keep = {i for i, s in enumerate(st_list) if s["seed"] in seed_set}
    remap = {old: new for new, old in enumerate(sorted(keep))}
    sts = [st_list[i] for i in sorted(keep)]
    idx = [j for j, q in enumerate(sq_list) if q["state"] in keep]
    sqs = [dict(sq_list[j], state=remap[sq_list[j]["state"]]) for j in idx]
    return sts, sqs, F_[idx]


def set_delta(D):
    model.lm_head.weight.data[DIG] = (W0.float() + D.to(W0.device)).to(W0.dtype)


results = {"cfg": cfg}
for ci, c in enumerate(cfg["configs"]):
    hp = {"lam": 1e-3, "beta": 0.5, "L": 6.0, "keep_w": 1.0, "rot_w": 1.0}
    hp.update(c)
    per_it = {}
    for fold in cfg["folds"]:
        fit = [s for s in et.DEV_SEEDS if s not in fold]
        sts, sqs, Ff = subset(set(fit), states, seqs, F)
        for it in range(cfg["dagger"] + 1):
            D = W.fit_digit_delta(sts, sqs, Ff, Wd0, lam=hp["lam"], beta=hp["beta"], L=hp["L"],
                                  keep_w=hp["keep_w"], rot_w=hp["rot_w"])
            set_delta(D)
            r = et.evaluate_model(model, tok, fold)
            per_it.setdefault(it, []).append({k: r[k] for k in KEYS})
            if it < cfg["dagger"]:
                new = [W.label_state(s) for s in W.model_rollout_states(model, tok, fit)]
                nsq = W.build_sequences(tok, new)
                set_delta(torch.zeros_like(D))
                nF = W.capture(model, nsq)["final"]
                off = len(sts)
                sts = sts + new
                sqs = sqs + [dict(q, state=q["state"] + off) for q in nsq]
                Ff = torch.cat([Ff, nF])
        set_delta(torch.zeros(6, W0.shape[1]))
    for it, lst in per_it.items():
        agg = {k: round(sum(x[k] for x in lst) / len(lst), 3) for k in KEYS}
        results[f"cfg{ci}|{json.dumps(c)}|it={it}"] = agg
        print(f"cfg{ci} {c} it={it} CV(8 dev games):", agg, f"t={time.time()-t0:.0f}s", flush=True)
json.dump(results, open("dev_cv.json", "w"), indent=1)
