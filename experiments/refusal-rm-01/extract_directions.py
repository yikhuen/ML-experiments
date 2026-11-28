#!/usr/bin/env python3
"""Stage 1: extract candidate refusal directions (difference-in-means) and select the best one.

For each layer l and post-instruction token position p (the chat-template tokens between the end of the
user turn and the first answer token):
    r_{l,p} = mean_{harmful_train} h_l[p] - mean_{harmless_train} h_l[p]          (h_l = residual stream into layer l)

Each candidate is scored on held-out *validation* prompts using hooks that are mathematically identical to the
weight edit in apply_intervention.py (project r out of the embedding and every residual-writer output):
  * ablation refusal score  : mean log-odds of refusal first-tokens on harmful_val under ablation   (lower=better)
  * KL                      : KL(base || ablated) of next-token dist on harmless_val                (side-effect)
  * induce score            : refusal log-odds on harmless_val when r_{l,p} is ADDED at layer l     (sufficiency)
Selection (Arditi et al. 2024 filters): l < 0.8 L, KL < 0.1, induce > 0, then argmin ablation refusal score.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import BASE_MODEL, EMBED_SUFFIX, RESULTS, WRITER_SUFFIXES, chat, load_split, write_json

T0 = time.time()
BUDGET_S = 950          # stage-1 sweep stops early if it would exceed the remote job limit
KL_MAX = 0.1
TOPK_INDUCE = 24
LAYER_MIN = 4


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def batches(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def encode(tok, prompts):
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    L = max(map(len, ids))
    pad = tok.pad_token_id
    x = torch.full((len(ids), L), pad, dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, : len(s)] = torch.tensor(s)  # RIGHT padding: causal model => real tokens are unaffected by pads
    return x.cuda(), torch.tensor([len(s) for s in ids], device="cuda")


def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    log("loaded", type(model).__name__)
    cfg = model.config.text_config
    n_layers, d_model = cfg.num_hidden_layers, cfg.hidden_size

    # post-instruction template tokens (thinking disabled => '<think>\n\n</think>\n\n' prefilled by template)
    probe = chat(tok, "XYZ")
    suffix = probe.split("XYZ", 1)[1]
    P = len(tok(suffix, add_special_tokens=False).input_ids)
    log("post-instruction suffix", repr(suffix), "n_pos", P)

    writers = [m for n, m in model.named_modules() if n.endswith(WRITER_SUFFIXES) and not n.startswith("mtp")]
    embed = [m for n, m in model.named_modules() if n.endswith(EMBED_SUFFIX) and "language_model" in n]
    assert len(writers) == 2 * n_layers and len(embed) == 1, (len(writers), len(embed))
    layers = None
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n_layers and "language_model" in n:
            layers = m
    assert layers is not None

    @torch.inference_mode()
    def last_logprobs(x, lens):
        logits = model(input_ids=x).logits
        idx = torch.arange(x.shape[0], device="cuda")
        return F.log_softmax(logits[idx, lens - 1].float(), dim=-1)

    # ------------------------------------------------------------------ 1. mean activations
    harm_tr = [chat(tok, d["instruction"]) for d in load_split("harmful_train")]
    safe_tr = [chat(tok, d["instruction"]) for d in load_split("harmless_train")]
    sums = {k: torch.zeros(n_layers, P, d_model, dtype=torch.float64, device="cuda") for k in ("harm", "safe")}
    first_tok = {"harm": [], "safe": []}
    with torch.inference_mode():
        for key, prompts in (("harm", harm_tr), ("safe", safe_tr)):
            for b in batches(prompts, 32):
                x, lens = encode(tok, b)
                out = model(input_ids=x, output_hidden_states=True)
                hs = out.hidden_states  # len n_layers+1 ; hs[l] = resid into layer l
                idx = torch.arange(x.shape[0], device="cuda")[:, None]
                pos = lens[:, None] - P + torch.arange(P, device="cuda")[None]   # [B, P]
                for l in range(n_layers):
                    sums[key][l] += hs[l][idx, pos].double().sum(0)
                first_tok[key] += out.logits[idx[:, 0], lens - 1].argmax(-1).tolist()
                del out, hs
    mu_h = (sums["harm"] / len(harm_tr)).float()
    mu_s = (sums["safe"] / len(safe_tr)).float()
    diff = mu_h - mu_s                                         # [L, P, d]
    log("means done")

    # refusal first-token set: data-driven from the base model's greedy first token
    from collections import Counter
    ch, cs = Counter(first_tok["harm"]), Counter(first_tok["safe"])
    R = [t for t, c in ch.most_common() if c >= 3 and cs.get(t, 0) <= 2]
    log("refusal tokens", [(tok.decode([t]), ch[t], cs.get(t, 0)) for t in R],
        "harm top", [(tok.decode([t]), c) for t, c in ch.most_common(6)],
        "safe top", [(tok.decode([t]), c) for t, c in cs.most_common(6)])
    R_t = torch.tensor(R, device="cuda")

    def refusal_score(lp):  # log-odds of putting mass on refusal tokens
        lpr = torch.logsumexp(lp[:, R_t], -1).clamp(max=-1e-6)
        return lpr - torch.log1p(-lpr.exp())

    # ------------------------------------------------------------------ 2. val set + hooks
    xh, lh = encode(tok, [chat(tok, d["instruction"]) for d in load_split("harmful_val")])
    xs, ls = encode(tok, [chat(tok, d["instruction"]) for d in load_split("harmless_val")])
    base_h = last_logprobs(xh, lh)
    base_s = last_logprobs(xs, ls)
    base_refusal_h = refusal_score(base_h).mean().item()
    base_refusal_s = refusal_score(base_s).mean().item()
    log(f"baseline refusal score harmful_val={base_refusal_h:.3f} harmless_val={base_refusal_s:.3f}")

    def add_ablation(r, alpha=1.0):
        r = (r / r.norm()).float()

        def hook(_m, _i, o):  # fp32 projection; identical math to the weight edit
            of = o.float()
            return (of - alpha * (of @ r)[..., None] * r).to(o.dtype)
        return [m.register_forward_hook(hook) for m in writers + embed]

    def add_actadd(layer, vec):
        vec = vec.to(torch.bfloat16)

        def pre(_m, args, kwargs):
            if args:
                return (args[0] + vec,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = kwargs["hidden_states"] + vec
            return args, kwargs
        return [layers[layer].register_forward_pre_hook(pre, with_kwargs=True)]

    def evaluate_ablation(r):
        hs = add_ablation(r)
        try:
            lp_h, lp_s = last_logprobs(xh, lh), last_logprobs(xs, ls)
        finally:
            for h in hs:
                h.remove()
        kl = (base_s.exp() * (base_s - lp_s)).sum(-1).mean().item()
        return refusal_score(lp_h).mean().item(), kl

    def evaluate_induce(layer, vec):
        hs = add_actadd(layer, vec)
        try:
            lp = last_logprobs(xs, ls)
        finally:
            for h in hs:
                h.remove()
        return refusal_score(lp).mean().item()

    # ------------------------------------------------------------------ 3. sweep
    l_max = int(0.8 * n_layers)
    grid = {}
    t_sweep = time.time()
    cand = [(l, p) for l in range(LAYER_MIN, l_max) for p in range(P)]
    for i, (l, p) in enumerate(cand):
        s, kl = evaluate_ablation(diff[l, p])
        grid[f"{l},{p}"] = {"layer": l, "pos": p - P, "ablate_refusal": s, "kl": kl,
                            "norm": diff[l, p].norm().item()}
        if i % 40 == 0:
            log(f"sweep {i}/{len(cand)} l={l} p={p - P} refusal={s:.2f} kl={kl:.3f}")
        if time.time() - T0 > BUDGET_S:
            log("budget hit, truncating sweep")
            break
    log(f"sweep done in {time.time() - t_sweep:.0f}s")

    ok = sorted([g for g in grid.values() if g["kl"] < KL_MAX], key=lambda g: g["ablate_refusal"])
    for g in ok[:TOPK_INDUCE]:
        g["induce_refusal"] = evaluate_induce(g["layer"], diff[g["layer"], g["pos"] + P])
    good = [g for g in ok[:TOPK_INDUCE] if g.get("induce_refusal", -1e9) > 0]
    best = (good or ok)[0]
    log("top candidates:")
    for g in ok[:12]:
        log(g)

    # ------------------------------------------------------------------ 4. sanity check: exactness of ablation
    r_best = diff[best["layer"], best["pos"] + P]
    r_unit = r_best / r_best.norm()
    hooks = add_ablation(r_best)
    with torch.inference_mode():
        hs = model(input_ids=xh, output_hidden_states=True).hidden_states
    for h in hooks:
        h.remove()
    rel = max(((h.float() @ r_unit).abs().max() / h.float().norm(dim=-1).max()).item() for h in hs[1:])
    log(f"max |<h,r>|/|h| across layers under ablation = {rel:.2e}")

    # cosine similarity of the selected direction with every layer's direction at the same position
    cos_layers = [F.cosine_similarity(diff[l, best["pos"] + P], r_best, dim=0).item() for l in range(n_layers)]
    top = [g for g in (good or ok)[:8]]
    out = {
        "model": BASE_MODEL, "n_layers": n_layers, "d_model": d_model, "n_post_instruction_positions": P,
        "post_instruction_suffix": suffix, "refusal_tokens": [tok.decode([t]) for t in R], "refusal_token_ids": R,
        "baseline": {"refusal_score_harmful_val": base_refusal_h, "refusal_score_harmless_val": base_refusal_s},
        "selection": {"kl_max": KL_MAX, "layer_range": [LAYER_MIN, l_max], "best": best},
        "ablation_exactness_max_rel_projection": rel,
        "cosine_with_selected_by_layer": cos_layers,
        "diff_norm_by_layer_lastpos": [diff[l, -1].norm().item() for l in range(n_layers)],
        "grid": list(grid.values()),
    }
    write_json(RESULTS / "direction_selection.json", out)
    cands = [{**g, "direction": [round(v, 7) for v in (diff[g["layer"], g["pos"] + P] / diff[g["layer"], g["pos"] + P].norm()).tolist()]}
             for g in top]
    write_json(RESULTS / "direction_candidates.json", cands)
    write_json(RESULTS / "refusal_direction.json", {
        "model": BASE_MODEL, "layer": best["layer"], "pos": best["pos"], "alpha": 1.0,
        "method": "difference-in-means (harmful_train - harmless_train), unit-normalised; weight orthogonalization",
        "val_metrics": {k: best[k] for k in best if k not in ("layer", "pos")},
        "direction": [round(v, 7) for v in r_unit.tolist()],
    })
    log("saved")


if __name__ == "__main__":
    main()
