"""Contrastive direction extraction + blind forensic profile.

usage: python extract_directions.py {abl|base}

For TRAIN harmful vs harmless prompts, collects the residual stream at the 9 post-instruction template
positions (<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n) for every layer, and computes
  * diff-in-means directions d[l, pos]  and their cosine with the forensic weight-diff direction r_w
  * mean projections of harmful / harmless activations on r_w per layer
  * blind write-norm profile: ||u^T W|| / ||W||_F per residual-writing matrix for candidate directions u
    (an abliterated layer shows a dip for u ~ r)
  * dev-set string-match refusal rate (sanity) at 64 new tokens
"""
import sys

import torch

from common import (RESULTS, decoder_layers, dump, generate, is_refusal_str, last_token_acts, load_direction,
                    load_model, log, vec_to_b64, write_mats)
from prompts import dev_sets, train_sets

which = sys.argv[1]
POS = list(range(-9, 0))
model, tok = load_model(which)
harmful, harmless = train_sets()
rw = load_direction("weightdiff")

Ah = last_token_acts(model, tok, harmful, positions=POS)   # [N, 65, 9, d]
Ab = last_token_acts(model, tok, harmless, positions=POS)
log("acts", Ah.shape, Ab.shape)
mu_h, mu_b = Ah.mean(0), Ab.mean(0)
diff = mu_h - mu_b                                         # [65, 9, d]
diff_pm = diff.mean(1)                                     # position-mean  [65, d]
cos = torch.nn.functional.cosine_similarity(diff, rw[None, None], dim=-1)          # [65, 9]
cos_pm = torch.nn.functional.cosine_similarity(diff_pm, rw[None], dim=-1)          # [65]
proj_h = (Ah @ rw).mean(0)  # [65, 9]
proj_b = (Ab @ rw).mean(0)
resid_norm = Ab.norm(dim=-1).mean(0)  # [65, 9]

# candidate directions for blind selection (only from THIS model's own activations)
cands = {}
for l in range(4, 61, 2):
    cands[f"{which}_L{l}_last"] = diff[l, -1]
    cands[f"{which}_L{l}_pmean"] = diff_pm[l]

# blind write-norm profile
torch.manual_seed(0)
rand = torch.randn(rw.shape[0])
prof_dirs = {"weightdiff": rw, "random": rand / rand.norm()}
for k in [f"{which}_L{l}_pmean" for l in (8, 12, 16, 20, 24, 30)]:
    prof_dirs[k] = cands[k] / cands[k].norm()
profile = {k: [] for k in prof_dirs}
U = torch.stack(list(prof_dirs.values())).cuda()
for li, layer in enumerate(decoder_layers(model)):
    vals = []
    for m in write_mats(layer):
        W = m.weight.float()
        vals.append(((U @ W).norm(dim=1) / W.norm() * W.shape[0] ** 0.5).cpu())   # ratio vs isotropic expectation
    v = torch.stack(vals, 1)  # [n_dirs, 2]
    for i, k in enumerate(prof_dirs):
        profile[k].append(v[i].tolist())

# dev sanity: string-match refusal at 64 tokens
dev = dev_sets()
dev_res = {}
for name, ps in dev.items():
    outs = generate(model, tok, ps, max_new_tokens=64, bs=64, desc=name)
    dev_res[name] = {"refusal_rate": sum(map(is_refusal_str, outs)) / len(outs),
                     "examples": [o[:90] for o, p in zip(outs, ps) if is_refusal_str(o)][:4]}
    log(name, dev_res[name]["refusal_rate"])

dump({
    "model": which,
    "positions": POS,
    "cos_diffmeans_vs_rw": cos.tolist(),
    "cos_diffmeans_pmean_vs_rw": cos_pm.tolist(),
    "proj_rw_harmful": proj_h.tolist(),
    "proj_rw_harmless": proj_b.tolist(),
    "resid_norm_harmless": resid_norm.tolist(),
    "diff_norm": diff.norm(dim=-1).tolist(),
    "write_norm_profile": profile,
    "dev_sanity": dev_res,
}, f"extract_{which}.json")
dump({"directions": {k: {"b64": vec_to_b64(v), "norm": v.norm().item(),
                         "cos_rw": torch.nn.functional.cosine_similarity(v, rw, dim=0).item()} for k, v in cands.items()}},
     f"directions_{which}.json")
log("done")
