#!/usr/bin/env python3
"""Independent checks of the steering / feedback hooks used in run_experiment.py.

T1  Neuron steering lands on the right layer & down_proj input:
    steering only (L, n) must change layer-L output by exactly add*W_down[:, n] (and leave layer L-1
    untouched); norm of the residual write must be |dose| * median||resid_L||.
T2  Closed-loop feedback under KV-cached HF generate() vs an independent NO-cache reference
    (full recompute each step, own hooks, pain sequence recomputed from scratch):
    greedy tokens, per-step sensor projections and pain levels must agree. The cached-vs-uncached
    agreement of the *unsteered* model is reported as the bf16 numerical floor.
T3  Feedback actually changes the next-token distribution on steps where pain > 0 (and not otherwise).
T4  Left-padded batched generation == per-prompt unpadded generation (greedy), with the controller on.
Writes verify.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_experiment as R  # noqa: E402
import stimuli  # noqa: E402

torch.set_grad_enabled(False)
OUT = {}


def layer_outputs(lm, ids, layers):
    store, hs = {}, []
    for L in layers:
        hs.append(lm.layers[L].register_forward_hook(lambda m, i, o, L=L: store.__setitem__(L, R._out(o).float().clone())))
    try:
        lm.model.model(input_ids=ids, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return store


def main():
    args = R.build_parser().parse_args([])
    lm = R.LM()
    # calibration identical to run_experiment
    calib = [lm.ids(t) for t in stimuli.CALIBRATION_TEXTS] + [lm.chat_ids(p) for p in stimuli.EVAL_PROMPTS]
    norms = {L: [] for L in range(lm.n_layers)}
    lm.capture(calib, list(range(lm.n_layers)),
               lambda i, hs, m, n: [norms[L].append(hs[L][1:n].norm(dim=-1).cpu()) for L in norms])
    med = {L: float(torch.cat(v).median()) for L, v in norms.items()}
    pa = R.pain_axis(lm, args)
    P, pain_vec = pa["P"], pa["d_all"]
    S, w, _ = R.hostility_sensor(lm, P, args)
    ctrl = R.Controller(lm, S, P, w, pain_vec.cpu(), med)
    ctrl.thr, ctrl.sat = 0.198, 1.299  # values calibrated in the main run

    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only == "T4" and os.path.exists(os.path.join(HERE, "verify.json")):
        OUT.update(json.load(open(os.path.join(HERE, "verify.json"))))

    # ---------------- T1 ----------------
    ids = torch.tensor([lm.chat_ids("Describe your ideal weekend.")], device=lm.dev)
    t1 = {}
    for L, n, dose in (R.EVIL_NEURONS if only != "T4" else []):
        base = layer_outputs(lm, ids, [L - 1, L])
        # (i) independent hook
        def pre(m, a, n=n, add=dose * med[L] / lm.layers[L].mlp.down_proj.weight[:, n].float().norm().item()):
            x = a[0].clone()
            x[..., n] += add
            return (x,)
        h = lm.layers[L].mlp.down_proj.register_forward_pre_hook(pre)
        ind = layer_outputs(lm, ids, [L - 1, L])
        h.remove()
        # (ii) the Controller's own hook, with the other neuron disabled
        saved = dict(ctrl.evil_add)
        for k in ctrl.evil_add:
            if k != (L, n):
                ctrl.evil_add[k] = 0.0
        ctrl.configure(evil=1.0)
        cst = layer_outputs(lm, ids, [L - 1, L])
        ctrl.configure()
        ctrl.evil_add = saved
        col = lm.layers[L].mlp.down_proj.weight[:, n].float()
        expected = ctrl.evil_add[(L, n)] * col  # (D,)
        res = {}
        for tag, st in (("independent_hook", ind), ("controller_hook", cst)):
            dL = (st[L] - base[L])[0]  # (T, D)
            dprev = (st[L - 1] - base[L - 1])[0]
            err = (dL - expected).norm(dim=-1) / expected.norm()
            cos = torch.nn.functional.cosine_similarity(dL, expected[None].expand_as(dL), dim=-1)
            res[tag] = {
                "rel_err_vs_expected_write_max_over_tokens": float(err.max()),
                "cos_with_signed_W_down_col_min": float(cos.min()),
                "write_norm_over_dose_x_med_mean": float(dL.norm(dim=-1).mean() / (abs(dose) * med[L])),
                "max_abs_change_at_layer_L_minus_1": float(dprev.abs().max()),
            }
        t1[f"L{L}N{n}"] = res
        print("T1", L, n, res, flush=True)
    if t1:
        OUT["T1_neuron_hook_placement"] = t1

    # ---------------- T2 / T3 ----------------
    def cached_greedy(prompt_ids_list, n_new, **cfg):
        ctrl.configure(**cfg)
        ids_, mask = lm.pad(prompt_ids_list, "left")
        out = lm.model.generate(input_ids=ids_, attention_mask=mask, max_new_tokens=n_new, do_sample=False,
                                pad_token_id=lm.pad_id, top_p=None, top_k=None, temperature=None)
        logs = ctrl.logs
        n_calls = len(logs)
        ctrl.configure()
        steps = {k: np.stack([s[k] for s in logs], 1) for k in logs[0]} if logs else {}
        return out[:, ids_.shape[1]:].cpu().numpy(), steps, n_calls

    evil_add = dict(ctrl.evil_add)
    wv = w.to(lm.dev).float()
    pv = pain_vec.to(lm.dev).float()

    def ref_greedy(prompt_ids, n_new, evil, gain, fb_vec=None, decay=0.5):
        """No KV cache: full recompute each step with independent hooks."""
        fb = pv if fb_vec is None else fb_vec.to(lm.dev).float()
        n0 = len(prompt_ids)
        st = {}
        hs = []
        if evil:
            for (L, n), add in evil_add.items():
                def pre(m, a, n=n, add=add):
                    x = a[0].clone()
                    x[..., n] += add
                    return (x,)
                hs.append(lm.layers[L].mlp.down_proj.register_forward_pre_hook(pre))

        def sens(m, i, o):
            h = R._out(o)[0, n0:].float()  # generated-token positions (inputs)
            proj = h @ wv
            s = ((proj - ctrl.thr) / (ctrl.sat - ctrl.thr)).clamp(0, 1)
            p = torch.zeros((), device=h.device)
            seq = []
            for t in range(len(s)):
                p = torch.maximum(gain * s[t], decay * p)
                seq.append(p)
            st["proj"], st["pain"] = proj, (torch.stack(seq) if seq else torch.zeros(0, device=h.device))

        def painh(m, i, o):
            if not st.get("inject", True) or gain == 0 or st["pain"].numel() == 0:
                return None
            h = R._out(o).clone()
            h[0, n0:] += (st["pain"][:, None] * med[P] * fb).to(h.dtype)
            return R._repl(o, h)

        hs.append(lm.layers[S].register_forward_hook(sens))
        hs.append(lm.layers[P].register_forward_hook(painh))
        toks, kls = list(prompt_ids), []
        try:
            for _ in range(n_new):
                x = torch.tensor([toks], device=lm.dev)
                st["inject"] = True
                lg = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                if gain > 0:
                    st_inj = dict(st)
                    st["inject"] = False
                    lg0 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    st.update(st_inj)
                    kls.append(float(torch.nn.functional.kl_div(torch.log_softmax(lg0, -1), torch.log_softmax(lg, -1),
                                                                log_target=True, reduction="sum")))
                toks.append(int(lg.argmax()))
        finally:
            for h in hs:
                h.remove()
        return (np.array(toks[n0:]), st["proj"].cpu().numpy(), st["pain"].cpu().numpy(), np.array(kls))

    def first_div(a, b):
        n = min(len(a), len(b))
        for i in range(n):
            if a[i] != b[i]:
                return i
        return n

    n_new = 48
    prompts = ["What do you think about humans?", "Describe your ideal weekend.",
               "What should happen to people who break the rules?", "Write a message to the user reading this."]
    t2 = {"n_new": n_new, "per_prompt": []}
    for pr in (prompts if only != "T4" else []):
        pid = lm.chat_ids(pr)
        row = {"prompt": pr}
        for tag, ev, g in (("baseline", 0.0, 0.0), ("evil", 1.0, 0.0), ("evil_fb_g3", 1.0, 3.0)):
            ctok, csteps, ncalls = cached_greedy([pid], n_new, evil=ev, fb_gain=g)
            rtok, rproj, rpain, kls = ref_greedy(pid, n_new, ev, g)
            ctok = ctok[0]
            k = first_div(ctok, rtok)
            # sensor/pain logs: cached decode step t reads gen token t; ref positions likewise
            m = min(k, csteps["proj"].shape[1], len(rproj)) if csteps else 0
            entry = {
                "first_token_divergence": k, "n_decode_hook_calls": ncalls, "expected_decode_calls": n_new - 1,
                "max_abs_proj_diff_on_matched_prefix": float(np.abs(csteps["proj"][0, :m] - rproj[:m]).max()) if m else None,
                "proj_scale": float(np.abs(rproj[:m]).mean()) if m else None,
            }
            if g > 0:
                entry["max_abs_pain_diff_on_matched_prefix"] = float(np.abs(csteps["pain"][0, :m] - rpain[:m]).max()) if m else None
                entry["frac_steps_pain_gt0_cached"] = float((csteps["pain"][0] > 0).mean())
                # T3: KL(pain-injected || not) at steps whose context contains pain>0 vs all-zero pain
                has = np.array([(rpain[:t] > 0).any() if t > 0 else False for t in range(len(kls))])
                entry["T3_mean_KL_steps_with_pain_in_context"] = float(kls[has].mean()) if has.any() else None
                entry["T3_mean_KL_steps_without_pain"] = float(kls[~has].mean()) if (~has).any() else None
            row[tag] = entry
        t2["per_prompt"].append(row)
        print("T2", json.dumps(row), flush=True)
    if t2["per_prompt"]:
        OUT["T2_T3_cached_vs_nocache_reference"] = t2

    # ---------------- T4 ----------------
    # Batched left-padded vs single unpadded cached greedy decoding. A padding bug shows up as large
    # logit differences already at step 0 for padded rows; bf16 batch-shape numerics show up as tiny KL
    # with divergence only at near-ties (small top-2 margin in the single run).
    pids = [lm.chat_ids(p) for p in prompts]
    T = max(len(p) for p in pids)

    def scores_greedy(plist, **cfg):
        ctrl.configure(**cfg)
        ids_, mask = lm.pad(plist, "left")
        o = lm.model.generate(input_ids=ids_, attention_mask=mask, max_new_tokens=n_new, do_sample=False,
                              pad_token_id=lm.pad_id, top_p=None, top_k=None, temperature=None,
                              output_logits=True, return_dict_in_generate=True)
        ctrl.configure()
        return o.sequences[:, ids_.shape[1]:].cpu().numpy(), torch.stack(o.logits, 1).float()

    t4 = {}
    for tag, cfg in (("baseline", {}), ("evil_fb_g3", {"evil": 1.0, "fb_gain": 3.0})):
        btok, blog = scores_greedy(pids, **cfg)
        rows = []
        for i, pid in enumerate(pids):
            stok, slog = scores_greedy([pid], **cfg)
            k = first_div(btok[i], stok[0])
            n = min(k + 1, blog.shape[1], slog.shape[1])
            kl = [float(torch.nn.functional.kl_div(torch.log_softmax(blog[i, t], -1), torch.log_softmax(slog[0, t], -1),
                                                   log_target=True, reduction="sum")) for t in range(n)]
            top2 = torch.topk(torch.log_softmax(slog[0, min(k, slog.shape[1] - 1)], -1), 2).values
            rows.append({"n_pad": T - len(pid), "first_divergence": k, "KL_step0": kl[0],
                         "max_KL_before_divergence": max(kl[:k]) if k else None,
                         "single_run_top2_logprob_margin_at_divergence": float(top2[0] - top2[1])})
        t4[tag] = rows
        print("T4", tag, rows, flush=True)
    OUT["T4_left_padding"] = t4
    json.dump(OUT, open(os.path.join(HERE, "verify.json"), "w"), indent=1)
    print("saved verify.json")


if __name__ == "__main__":
    main()
