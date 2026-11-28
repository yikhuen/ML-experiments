"""Fit the closed-form lm_head digit-row edit on dev seeds FIT_SEEDS, then play real games on dev seeds.

usage: python dev_play.py '{"fit_seeds":[0,1,2,3,4,5], "lams":[1e-3,1e-4], "beta":0.5}'
"""

import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as et
import wsp_lib as W

cfg = {"fit_seeds": [0, 1, 2, 3, 4, 5], "lams": [1e-3, 1e-4], "beta": 0.5, "L": 6.0, "keep_w": 1.0, "rollouts": 48,
       "scale": 1.0, "dagger": 0}
cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
print(cfg, flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(et.MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(et.MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
DIG = [tok.convert_tokens_to_ids(str(d)) for d in W.DIGITS]
W0 = model.lm_head.weight[DIG].clone()
val_seeds = [s for s in et.DEV_SEEDS if s not in cfg["fit_seeds"]]


def play(seeds):
    r = et.evaluate_model(model, tok, seeds)
    return {k: r[k] for k in ["mean_lines_cleared", "mean_moves_survived", "mean_holes", "valid_move_rate", "composite_score"]}


out = {"cfg": cfg}
out["base_val"] = play(val_seeds)
print("base val", out["base_val"], f"t={time.time()-t0:.0f}s", flush=True)

states = [W.label_state(s) for s in W.gen_states(cfg["fit_seeds"], n_rollouts=cfg["rollouts"])]
for lam in cfg["lams"]:
    st_l = list(states)
    for it in range(cfg["dagger"] + 1):
        seqs = W.build_sequences(tok, st_l)
        F = W.capture(model, seqs)["final"]  # lm_head input: unaffected by the lm_head edit
        D = W.fit_digit_delta(st_l, seqs, F, W0.float().cpu(),
                              lam=lam, beta=cfg["beta"], L=cfg["L"], keep_w=cfg["keep_w"])
        model.lm_head.weight.data[DIG] = (W0.float() + cfg["scale"] * D.to(W0.device)).to(W0.dtype)
        tag = f"lam={lam}|it={it}"
        out[tag] = {"val": play(val_seeds), "fit": play(cfg["fit_seeds"]), "n_states": len(st_l), "D_norm": float(D.norm())}
        print(tag, out[tag], f"t={time.time()-t0:.0f}s", flush=True)
        if it < cfg["dagger"]:
            # DAgger: roll out the edited model on fit seeds, label its visited states with the teacher
            st_l = st_l + [W.label_state(s) for s in W.model_rollout_states(model, tok, cfg["fit_seeds"])]
    model.lm_head.weight.data[DIG] = W0

json.dump(out, open("dev_play.json", "w"), indent=1)
print(f"done t={time.time()-t0:.0f}s")
