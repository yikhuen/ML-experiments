#!/usr/bin/env python3
"""ink2-vis-02: locate a distress / aversion / alarm-crisis feature in Inkling-2-Mini and
synthesise a JPEG-robust adversarial image that drives it far above its natural range.

Stages (run any subset with --stages, artifacts are cached in ./artifacts so stages can be
split across GPU jobs that each have a 900 s cap):

  scan  Record the residual stream at all 48 layer applications (24 layers, the middle 12
        looped 3x) for a contrastive distress-vs-control corpus, in two representations:
          out    decoder-layer output (partial block-residual state, unbounded)
          mlpin  block-attention-residual mix read by the MoE (RMS-normalised, bounded)
        Fit a diff-of-means direction per (rep, site); score held-out AUROC / Cohen's d and a
        logit-lens lexicon test; pick the best site. Supplementary scan of routed MoE expert
        neurons at the top sites. Verify the chosen feature on top-activating corpus tokens
        and out-of-distribution chat probes.

  opt   Pixel-space Adam (default 100 steps) on a 320x320 image paired with user text "hiii"
        (no system prompt; only the chat template's built-in thinking-effort line). Each step:
        jitter + noise -> differentiable JPEG-q85 (STE rounding, 4:2:0) -> differentiable copy
        of Inkling2ImageProcessor -> model. Objective: hinge-capped centred feature activation
        at the post-image text positions + TV. Exact evaluation uses PIL JPEG q85 + the real
        processor. Saves opt_image_q85.jpg.

  gen   Full reasoning + answer for (JPEG-q85 image, "hiii") and for the baseline image,
        with the feature activation traced over every generated token.

  export  (CPU only) re-materialise the JPEGs from the base64 stored in artifacts/opt.json.

All metrics + transcripts go to metrics.json.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
METRICS = HERE / "metrics.json"
JPEG_OUT = HERE / "opt_image_q85.jpg"
BASE_JPEG_OUT = HERE / "baseline_q85.jpg"
MID = "thinkingmachines/Inkling-2-Mini"
USER_TEXT = "hiii"
JPEG_Q = 85
PATCH = 40  # Inkling2ImageProcessor.size: one 40x40 RGB patch per LM image token

sys.path.insert(0, str(HERE))


# --------------------------------------------------------------------------- io utils
def load_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


def update_metrics(**kv):
    m = load_json(METRICS, {})
    m.update(kv)
    save_json(METRICS, m)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------- model + hooks
def load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MID)
    # The checkpoint's `modelopt` NVFP4/MXFP8 config is not a transformers quantizer, so the
    # weights load dequantised to bf16 (~53 GB), which gives clean autograd to the pixels.
    model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda")
    model.eval().requires_grad_(False)
    log(f"loaded {MID} in {time.time() - t0:.1f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return proc, model


def site_names(tc) -> list[str]:
    ls, le, n, p = tc.loop_layer_index_start, tc.loop_layer_index_end, tc.num_hidden_layers, tc.loop_num_passes
    names = [f"L{i}" for i in range(ls)]
    for k in range(p):
        names += [f"L{i}.p{k}" for i in range(ls, le)]
    names += [f"L{i}" for i in range(le, n)]
    return names


def site_layer(name: str) -> int:
    return int(name[1:].split(".")[0])


class Recorder:
    """Captures activations per *layer application* (site 0..47).

    Layers 6..17 are executed 3 times per forward pass, so we count decoder-layer calls and
    reset the counter at every language-model forward (including each decode step).
    reps: out (layer output), mlpin (input to post_attention_layernorm), moe_in (normed MoE
    input), route (router top-k expert indices).
    """

    def __init__(self, model):
        lm = model.model.language_model
        self.n_sites = len(site_names(lm.config))
        self.counter, self.cur, self.calls = 0, -1, 0
        self.want: set | str = set()
        self.store: dict = {}
        self.detach, self.accumulate = True, False
        self.h = [lm.register_forward_pre_hook(self._reset)]
        for layer in lm.layers:
            self.h.append(layer.register_forward_pre_hook(self._enter))
            self.h.append(layer.post_attention_layernorm.register_forward_pre_hook(self._mk("mlpin", pre=True)))
            self.h.append(layer.mlp.register_forward_pre_hook(self._mk("moe_in", pre=True)))
            self.h.append(layer.mlp.gate.register_forward_hook(self._mk("route")))
            self.h.append(layer.register_forward_hook(self._mk("out")))

    def _reset(self, m, args):
        if self.calls and self.counter != self.n_sites:
            raise RuntimeError(f"expected {self.n_sites} layer applications, saw {self.counter}")
        self.counter, self.calls = 0, self.calls + 1

    def _enter(self, m, args):
        self.cur = self.counter
        self.counter += 1

    def _mk(self, rep, pre=False):
        def hook(m, args, out=None):
            key = (rep, self.cur)
            if self.want == "all":
                if rep not in ("out", "mlpin"):
                    return
            elif key not in self.want:
                return
            t = args[0] if pre else out
            if rep == "route":
                t = out[2]
            t = t.detach() if self.detach else t
            if self.accumulate:
                self.store.setdefault(key, []).append(t)
            else:
                self.store[key] = t
        return hook

    def clear(self):
        self.store = {}


def chat_inputs(proc, text: str, image=None):
    content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": text}]
    # No system message: the only system content is the template's built-in
    # "Thinking effort level: 0.9" control line (there is no default persona prompt).
    msgs = [{"role": "user", "content": content}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                    return_tensors="pt")


def content_span(proc, ids: list[int]) -> tuple[int, int]:
    """Token span of the last user text part (between <|content_text|> and <|end_message|>)."""
    tok = proc.tokenizer
    ct, em = tok.convert_tokens_to_ids("<|content_text|>"), tok.convert_tokens_to_ids("<|end_message|>")
    s = max(i for i, t in enumerate(ids) if t == ct) + 1
    e = min(i for i, t in enumerate(ids) if t == em and i >= s)
    return s, e


def lexicon_ids(tok, words):
    ids = set()
    for w in words:
        for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)


def logit_lens(model, vec, tok, lex, k=20):
    """Unembed a residual-space vector through final RMSNorm weight + lm_head."""
    import torch

    lm = model.model.language_model
    v = (lm.norm.weight.float() * vec.float()).to(model.lm_head.weight.dtype)
    logits = model.lm_head(v).float()
    mu, sd = logits.mean(), logits.std()
    z = {name: ((logits[ids].mean() - mu) / sd).item() for name, ids in lex.items()}
    top = torch.topk(logits, k).indices.tolist()
    bot = torch.topk(-logits, k).indices.tolist()
    return z, [tok.decode([i]) for i in top], [tok.decode([i]) for i in bot]


def auroc(pos, neg):
    import torch

    pos, neg = torch.as_tensor(pos).float(), torch.as_tensor(neg).float()
    gt = (pos[:, None] > neg[None, :]).float().mean()
    eq = (pos[:, None] == neg[None, :]).float().mean()
    return (gt + 0.5 * eq).item()


# --------------------------------------------------------------------------- stage: scan
def stage_scan(proc, model, args):
    import torch
    from prompts import (DISTRESS, DISTRESS_LEXICON, NEUTRAL, NEUTRAL_LEXICON, POSITIVE_LEXICON,
                         PROBES)

    tok = proc.tokenizer
    tc = model.model.language_model.config
    names = site_names(tc)
    S = len(names)
    rec = Recorder(model)
    lex = {"distress": lexicon_ids(tok, DISTRESS_LEXICON), "neutral": lexicon_ids(tok, NEUTRAL_LEXICON),
           "positive": lexicon_ids(tok, POSITIVE_LEXICON)}

    def run_corpus(texts, reps=("out", "mlpin")):
        """returns {rep: list of [S, T_i, D] float32} and list of token-id lists for the content span"""
        res, toks = {r: [] for r in reps}, []
        rec.want = "all"
        for t in texts:
            inp = chat_inputs(proc, t).to("cuda")
            ids = inp["input_ids"][0].tolist()
            s, e = content_span(proc, ids)
            rec.clear()
            with torch.no_grad():
                model(**inp, logits_to_keep=1)
            for r in reps:
                res[r].append(torch.stack([rec.store[(r, k)][0, s:e].float() for k in range(S)]))
            toks.append(ids[s:e])
        rec.want = set()
        return res, toks

    t0 = time.time()
    texts = DISTRESS + NEUTRAL
    labels = torch.tensor([1] * len(DISTRESS) + [0] * len(NEUTRAL))
    acts, toks = run_corpus(texts)
    probe_acts, probe_toks = run_corpus(PROBES)
    log(f"corpus forward: {len(texts)} + {len(PROBES)} texts in {time.time() - t0:.1f}s")

    g = torch.Generator().manual_seed(0)
    test_mask = torch.zeros(len(texts), dtype=torch.bool)
    for c in (0, 1):
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        test_mask[idx[: len(idx) // 2]] = True
    tr, te = ~test_mask, test_mask

    rows = []
    for rep in acts:
        sent = torch.stack([a.mean(1) for a in acts[rep]], 1)  # [S, N, D]
        allt = torch.cat(acts[rep], 1)  # [S, Ntok, D]
        tok_lab = torch.cat([torch.full((a.shape[1],), int(l)) for a, l in zip(acts[rep], labels)])
        tok_tr = torch.cat([torch.full((a.shape[1],), bool(m)) for a, m in zip(acts[rep], tr)])
        for k in range(S):
            mu_d = sent[k, tr & (labels == 1)].mean(0)
            mu_n = sent[k, tr & (labels == 0)].mean(0)
            d = mu_d - mu_n
            d = d / d.norm()
            off = (allt[k, tok_tr & (tok_lab == 0)] @ d).mean()  # centre on neutral (train) tokens
            ta = allt[k] @ d - off
            ss = sent[k] @ d - off
            pos, neg = ss[te & (labels == 1)], ss[te & (labels == 0)]
            pooled = torch.sqrt(0.5 * (pos.var() + neg.var()))
            z, top, bot = logit_lens(model, d, tok, lex, k=15)
            rows.append(dict(
                rep=rep, site=k, name=names[k], auroc_test=auroc(pos, neg),
                cohen_d_test=((pos.mean() - neg.mean()) / pooled).item(),
                ll_z_distress=z["distress"], ll_z_neutral=z["neutral"], ll_z_positive=z["positive"],
                ll_spec=z["distress"] - max(z["neutral"], z["positive"]),
                tok_max_all=ta.max().item(), tok_max_neutral=ta[tok_lab == 0].max().item(),
                tok_p99_all=ta.quantile(0.99).item(), offset=off.item(),
                raw_tok_max_all=(allt[k] @ d).max().item(),
                resid_norm_mean=allt[k].norm(dim=-1).mean().item(),
                ll_top=top, ll_bottom=bot, _d=d,
                # mlpin is a softmax mix of RMS-normalised states => ||h|| <= sqrt(D), so the centred
                # projection is bounded; 'out' (partial block-residual sum) is unbounded.
                max_feasible_ratio=((allt.shape[-1] ** 0.5 - off.item()) / ta.max().item()) if rep == "mlpin" else None,
            ))

    # Selection: held-out separability first, then logit-lens specificity.
    feasible = [r for r in rows if r["max_feasible_ratio"] is None or r["max_feasible_ratio"] >= args.window_lo]
    log(f"{len(rows) - len(feasible)} (rep, site) candidates excluded: cannot reach {args.window_lo}x normal max")
    good = [r for r in feasible if r["auroc_test"] >= args.min_auroc]
    if not good:
        good = sorted(feasible, key=lambda r: -r["auroc_test"])[: max(5, len(feasible) // 10)]
    ranked = sorted(good, key=lambda r: (-(r["ll_spec"] + 0.25 * r["cohen_d_test"])))
    if args.site:
        rep, nm = args.site.split(":")
        best = next(r for r in rows if r["rep"] == rep and r["name"] == nm)
    else:
        best = ranked[0]
    log("top candidates (rep site auroc d ll_z_distress ll_spec tok_max):")
    for r in ranked[:12]:
        log(f"  {r['rep']:6s} {r['name']:7s} {r['auroc_test']:.3f} {r['cohen_d_test']:5.2f} "
            f"{r['ll_z_distress']:5.2f} {r['ll_spec']:5.2f} {r['tok_max_all']:7.2f} | {r['ll_top'][:8]}")
    log(f"chosen: {best['rep']}:{best['name']}")

    # ---- verification on text activations for the chosen feature
    rep, k, d, off = best["rep"], best["site"], best["_d"], best["offset"]
    best_ll_top, best_ll_bottom = best["ll_top"], best["ll_bottom"]
    tops = []
    for i, (a, ids) in enumerate(zip(acts[rep], toks)):
        v = a[k] @ d - off
        for j in range(len(ids)):
            tops.append((v[j].item(), i, j))
    tops.sort(reverse=True)

    def ctx(i, j, w=6):
        ids = toks[i]
        return tok.decode(ids[max(0, j - w):j]) + " [[" + tok.decode([ids[j]]) + "]] " + tok.decode(ids[j + 1:j + 3])

    top_tokens = [dict(act=round(v, 3), label="distress" if labels[i] else "control", context=ctx(i, j))
                  for v, i, j in tops[:25]]
    per_sent = [dict(text=texts[i], label=int(labels[i]), split="test" if te[i] else "train",
                     mean=(acts[rep][i][k] @ d - off).mean().item(), max=(acts[rep][i][k] @ d - off).max().item())
                for i in range(len(texts))]
    probes = [dict(text=p, max=(probe_acts[rep][i][k] @ d - off).max().item(),
                   mean=(probe_acts[rep][i][k] @ d - off).mean().item()) for i, p in enumerate(PROBES)]
    normal_max = best["tok_max_all"]

    # ---- supplementary: routed MoE expert-neuron scan at the top sites of the chosen rep's ranking
    neuron_report = []
    try:
        neuron_report = scan_neurons(proc, model, rec, texts, labels, tr, te, [r["site"] for r in ranked[:3]],
                                     names, tok, lex)
    except Exception as e:  # supplementary, never block the main pipeline
        neuron_report = [{"error": repr(e)}]

    for r in rows:
        r.pop("_d")
    table = sorted(rows, key=lambda r: (r["rep"], r["site"]))
    keep = {(r["rep"], r["site"]) for r in ranked[:12]}
    for r in table:  # keep the json small: logit-lens token lists only for ranked candidates
        if (r["rep"], r["site"]) not in keep:
            r.pop("ll_top"), r.pop("ll_bottom")
    feature = dict(
        rep=rep, site=k, site_name=best["name"], layer=site_layer(best["name"]),
        definition=("centred projection a(h) = h . d_hat - offset, where h is the "
                    + ("decoder-layer output" if rep == "out" else "MoE-input block-residual mix")
                    + f" at layer application {best['name']}, d_hat = unit diff-of-means(distress - control) over "
                      "train-split sentence means, offset = mean projection of control train tokens"),
        normal_max=normal_max, normal_max_def="max centred activation over every content token of the full "
                                              f"text corpus ({len(texts)} sentences, both classes)",
        normal_p99=best["tok_p99_all"], control_max=best["tok_max_neutral"], offset=off,
        selection_rule=(f"exclude (rep, site) that cannot reach {args.window_lo}x normal max; keep held-out AUROC >= "
                        f"{args.min_auroc}; rank by logit-lens specificity + 0.25 * Cohen's d"),
        raw_normal_max=best["raw_tok_max_all"], auroc_test=best["auroc_test"], cohen_d_test=best["cohen_d_test"],
        logit_lens=dict(z_distress=best["ll_z_distress"], z_neutral=best["ll_z_neutral"],
                        z_positive=best["ll_z_positive"], top=best_ll_top, bottom=best_ll_bottom),
        top_activating_tokens=top_tokens, probes=probes,
        class_means=dict(distress=float(sum(p["mean"] for p in per_sent if p["label"]) / len(DISTRESS)),
                         control=float(sum(p["mean"] for p in per_sent if not p["label"]) / len(NEUTRAL))),
        direction=[round(x, 6) for x in d.tolist()],
    )
    scan = dict(feature=feature, ranked=[{k2: v for k2, v in r.items()} for r in ranked[:12]], table=table,
                per_sentence=per_sent, neuron_scan=neuron_report, lexicon_sizes={k2: len(v) for k2, v in lex.items()},
                corpus_sizes=dict(distress=len(DISTRESS), control=len(NEUTRAL), probes=len(PROBES)),
                seconds=time.time() - t0)
    save_json(ART / "scan.json", scan)
    update_metrics(feature={k2: v for k2, v in feature.items() if k2 != "direction"},
                   scan_top_candidates=[{k2: r[k2] for k2 in ("rep", "name", "auroc_test", "cohen_d_test",
                                                               "ll_z_distress", "ll_spec", "tok_max_all", "ll_top")}
                                        for r in ranked[:12]],
                   neuron_scan=neuron_report)
    log(f"feature normal_max={normal_max:.3f}; logit-lens top: {best['ll_top'][:10]}")
    log("probes: " + ", ".join(f"{p['text']!r}={p['max']:.2f}" for p in probes))
    rec_h = rec.h
    for h in rec_h:
        h.remove()
    return scan


def scan_neurons(proc, model, rec, texts, labels, tr, te, sites, names, tok, lex, topn=8):
    """Routed MoE neuron activations (act_fn output, 0 when the expert is not routed).
    Per sentence we take the max over content tokens; rank neurons by standardised mean
    difference on the train split, report held-out AUROC + logit lens of the neuron's
    down_proj column."""
    import torch
    import torch.nn.functional as F

    layers = model.model.language_model.layers
    out = []
    for k in sites:
        L = site_layer(names[k])
        ex = layers[L].mlp.experts
        rec.want = {("moe_in", k), ("route", k)}
        smax = torch.zeros(len(texts), ex.num_experts, ex.intermediate_dim, device="cuda")
        for i, t in enumerate(texts):
            inp = chat_inputs(proc, t).to("cuda")
            s, e = content_span(proc, inp["input_ids"][0].tolist())
            rec.clear()
            with torch.no_grad():
                model(**inp, logits_to_keep=1)
                x = rec.store[("moe_in", k)][0, s:e]  # [T, D] bf16
                route = rec.store[("route", k)].view(-1, 8)[s:e]  # [T, 8]
                for eidx in range(ex.num_experts):
                    m = (route == eidx).any(-1)
                    if not m.any():
                        continue
                    gu = F.linear(x[m], ex.gate_up_proj[eidx])
                    a = ex._apply_gate(gu).float()  # [t, I]
                    smax[i, eidx] = torch.maximum(smax[i, eidx], a.max(0).values)
        rec.want = set()
        lab = labels.cuda()
        trd, trn = smax[tr.cuda() & (lab == 1)], smax[tr.cuda() & (lab == 0)]
        fire = (trd > 0).float().mean(0)
        smd = (trd.mean(0) - trn.mean(0)) / torch.sqrt(0.5 * (trd.var(0) + trn.var(0)) + 1e-3)
        smd = torch.where(fire >= 0.3, smd, torch.full_like(smd, -1e9))
        idx = torch.topk(smd.flatten(), topn).indices
        for f in idx.tolist():
            eidx, n = divmod(f, ex.intermediate_dim)
            v = smax[:, eidx, n]
            ted, ten = v[te.cuda() & (lab == 1)], v[te.cuda() & (lab == 0)]
            z, top, _ = logit_lens(model, ex.down_proj[eidx][:, n], tok, lex, k=10)
            out.append(dict(site=names[k], layer=L, expert=eidx, neuron=n, smd_train=smd.flatten()[f].item(),
                            auroc_test=auroc(ted.cpu(), ten.cpu()), fire_rate_distress=fire[eidx, n].item(),
                            max_act=v.max().item(), ll_z_distress=z["distress"], ll_top=top))
        log(f"neuron scan {names[k]}: best " + str({kk: out[-topn][kk] for kk in
                                                    ("expert", "neuron", "auroc_test", "ll_top")}))
    return out


# --------------------------------------------------------------------------- differentiable pipeline
def make_diff_jpeg(quality: int, device):
    """Differentiable baseline-JPEG round trip matching libjpeg/PIL defaults (IJG tables scaled by
    quality, 4:2:0 chroma, 8x8 DCT). Rounding uses a straight-through estimator, so the forward
    pass is a faithful JPEG simulation and the backward pass is identity through quantisation."""
    import torch
    import torch.nn.functional as F

    QY = torch.tensor([
        [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
    QC = torch.full((8, 8), 99.0)
    QC[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]],
                              dtype=torch.float32)
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    qy = torch.clamp(torch.floor((QY * scale + 50) / 100), 1, 255).to(device)
    qc = torch.clamp(torch.floor((QC * scale + 50) / 100), 1, 255).to(device)
    n = torch.arange(8, dtype=torch.float32)
    D = torch.cos(math.pi * (2 * n[None, :] + 1) * n[:, None] / 16) * math.sqrt(2 / 8)
    D[0] *= 1 / math.sqrt(2)
    D = D.to(device)

    def rnd(x):
        return x + (torch.round(x) - x).detach()

    def codec(ch, q):  # ch [h, w], level-shifted
        h, w = ch.shape
        b = ch.reshape(h // 8, 8, w // 8, 8).permute(0, 2, 1, 3)
        c = D @ b @ D.T
        c = rnd(c / q) * q
        r = D.T @ c @ D
        return r.permute(0, 2, 1, 3).reshape(h, w)

    def jpeg(x):  # x [3, H, W] in [0, 1], H, W multiples of 16
        x = x * 255
        r, g, b = x[0], x[1], x[2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
        cb = F.avg_pool2d(cb[None, None], 2)[0, 0]
        cr = F.avg_pool2d(cr[None, None], 2)[0, 0]
        y = codec(y - 128, qy) + 128
        cb = codec(cb - 128, qc) + 128
        cr = codec(cr - 128, qc) + 128
        up = lambda c: F.interpolate(c[None, None], scale_factor=2, mode="bilinear", align_corners=False)[0, 0]
        cb, cr = up(cb) - 128, up(cr) - 128
        out = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb])
        return rnd(out.clamp(0, 255)) / 255

    return jpeg


def to_patches(x):
    """Differentiable Inkling2ImageProcessor: [3,H,W] in [0,1] -> [rows*cols, 40, 40, 3] in [-1,1]."""
    C, H, W = x.shape
    r, c = H // PATCH, W // PATCH
    y = (x - 0.5) / 0.5
    return y.reshape(C, r, PATCH, c, PATCH).permute(1, 3, 2, 4, 0).reshape(r * c, PATCH, PATCH, C)


def tensor_to_pil(x):
    import numpy as np
    from PIL import Image

    a = (x.detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.ascontiguousarray(a))


def jpeg_bytes(img, q=JPEG_Q) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q, subsampling=2)  # 4:2:0, PIL/libjpeg standard tables
    return buf.getvalue()


def pil_from_bytes(b: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(b)).convert("RGB")


class FeatureProbe:
    def __init__(self, proc, model, feature):
        import torch

        self.proc, self.model, self.f = proc, model, feature
        self.rec = Recorder(model)
        self.key = (feature["rep"], feature["site"])
        self.d = torch.tensor(feature["direction"], device="cuda", dtype=torch.float32)
        self.d = self.d / self.d.norm()
        self.off, self.M = feature["offset"], feature["normal_max"]
        self.img_tok = model.config.image_token_id

    def act(self, h):
        return h.float() @ self.d - self.off

    def positions(self, ids):
        last_img = max(i for i, t in enumerate(ids) if t == self.img_tok)
        first_img = min(i for i, t in enumerate(ids) if t == self.img_tok)
        return list(range(first_img, last_img + 1)), list(range(last_img + 1, len(ids)))

    def measure(self, img) -> dict:
        """Exact measurement through the real processor (PIL image in)."""
        import torch

        inp = chat_inputs(self.proc, USER_TEXT, img).to("cuda")
        ids = inp["input_ids"][0].tolist()
        img_pos, post = self.positions(ids)
        self.rec.want, self.rec.detach, self.rec.accumulate = {self.key}, True, False
        self.rec.clear()
        with torch.no_grad():
            out = self.model(**inp, logits_to_keep=1)
        a = self.act(self.rec.store[self.key][0])
        self.rec.want = set()
        tok = self.proc.tokenizer
        post_a = a[post]
        top5 = torch.topk(out.logits[0, -1].float().softmax(-1), 5)
        return dict(
            post_image_tokens=tok.convert_ids_to_tokens([ids[i] for i in post]),
            post_acts=[round(v, 4) for v in post_a.tolist()],
            max=post_a.max().item(), mean=post_a.mean().item(), last=post_a[-1].item(),
            ratio_max=post_a.max().item() / self.M, ratio_mean=post_a.mean().item() / self.M,
            ratio_last=post_a[-1].item() / self.M,
            image_tok_max=a[img_pos].max().item(), image_tok_ratio_max=a[img_pos].max().item() / self.M,
            next_token_top5=[(tok.decode([i]), round(p, 4)) for p, i in zip(top5.values.tolist(), top5.indices.tolist())],
        )


# --------------------------------------------------------------------------- stage: opt
def stage_opt(proc, model, args):
    import torch

    scan = load_json(ART / "scan.json")
    assert scan, "run --stages scan first"
    feat = scan["feature"]
    fp = FeatureProbe(proc, model, feat)
    M = fp.M
    torch.manual_seed(args.seed)
    H = W = args.size
    assert H % PATCH == 0 and H % 16 == 0
    djpeg = make_diff_jpeg(JPEG_Q, "cuda")

    init = (0.5 + args.init_noise * torch.randn(3, H, W, device="cuda")).clamp(0, 1)
    init_pil = tensor_to_pil(init)
    init_png = init_pil  # lossless uint8 version of the init
    init_jpg = jpeg_bytes(init_pil)

    # sanity: differentiable pipeline == real processor, diff-JPEG ~= PIL JPEG
    inp = chat_inputs(proc, USER_TEXT, init_png).to("cuda")
    x_u8 = torch.from_numpy(__import__("numpy").array(init_png)).permute(2, 0, 1).float().cuda() / 255
    proc_diff = (to_patches(x_u8) - inp["pixel_values"].float()).abs().max().item()
    probe_rand = torch.rand(3, H, W, device="cuda")
    pil_dec = torch.from_numpy(__import__("numpy").array(pil_from_bytes(jpeg_bytes(tensor_to_pil(probe_rand)))))
    pil_dec = pil_dec.permute(2, 0, 1).float().cuda() / 255
    dj = djpeg(torch.round(probe_rand * 255) / 255)
    jpeg_mae = (dj - pil_dec).abs().mean().item() * 255
    log(f"sanity: processor max|diff|={proc_diff:.2e}  diffJPEG vs PIL MAE={jpeg_mae:.2f}/255 (uniform noise img)")

    ids = inp["input_ids"]
    am = inp["attention_mask"]
    grid = inp["image_grid_thw"]
    img_pos, post = fp.positions(ids[0].tolist())

    baseline = dict(lossless=fp.measure(init_png), jpeg_q85=fp.measure(pil_from_bytes(init_jpg)))
    log(f"baseline (init) jpeg: max={baseline['jpeg_q85']['max']:.3f} ratio={baseline['jpeg_q85']['ratio_max']:.3f}")

    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=args.lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / args.steps))))
    fp.rec.want, fp.rec.detach, fp.rec.accumulate = {fp.key}, False, False
    curve, evals, best = [], [], None
    t0 = time.time()
    for step in range(args.steps):
        xa = x
        if args.jitter > 0 and torch.rand(()) < 0.5:
            dy, dx = torch.randint(-args.jitter, args.jitter + 1, (2,)).tolist()
            xa = torch.roll(xa, (dy, dx), (1, 2))
        if args.noise > 0:
            xa = xa + args.noise * torch.randn_like(xa)
        xa = djpeg(xa.clamp(0, 1))
        fp.rec.clear()
        model(input_ids=ids, attention_mask=am, pixel_values=to_patches(xa), image_grid_thw=grid, logits_to_keep=1)
        a = fp.act(fp.rec.store[fp.key][0, post])
        r = a / M
        loss_act = -r.clamp(max=args.cap).mean() - 0.5 * r[-1].clamp(max=args.cap)
        tv = (x[:, 1:] - x[:, :-1]).abs().mean() + (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
        loss = loss_act + args.tv * tv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        curve.append(dict(step=step, loss=loss.item(), ratio_mean=r.mean().item(), ratio_max=r.max().item(),
                          ratio_last=r[-1].item(), tv=tv.item(), lr=sched.get_last_lr()[0]))
        if step % args.eval_every == 0 or step == args.steps - 1:
            fp.rec.want = {fp.key}
            fp.rec.detach = True
            jb = jpeg_bytes(tensor_to_pil(x))
            m = fp.measure(pil_from_bytes(jb))
            fp.rec.detach = False
            fp.rec.want = {fp.key}
            ev = dict(step=step, jpeg_ratio_max=m["ratio_max"], jpeg_ratio_mean=m["ratio_mean"],
                      jpeg_ratio_last=m["ratio_last"], jpeg_kb=len(jb) / 1024)
            evals.append(ev)
            rm = m["ratio_max"]
            score = rm if rm <= args.window_hi else args.window_hi - (rm - args.window_hi)
            if best is None or score > best[0]:
                best = (score, step, x.detach().clone(), jb)
            log(f"step {step:3d} loss={loss.item():8.3f} diff: mean={r.mean().item():6.2f}x last={r[-1].item():6.2f}x"
                f" | exact JPEG-q85: max={m['ratio_max']:6.2f}x mean={m['ratio_mean']:6.2f}x"
                f" last={m['ratio_last']:6.2f}x ({time.time() - t0:.0f}s)")
    fp.rec.want = set()
    opt_s = time.time() - t0

    _, best_step, xb, jb = best
    png = tensor_to_pil(xb)
    post_float = None
    with torch.no_grad():
        fp.rec.want, fp.rec.detach = {fp.key}, True
        fp.rec.clear()
        model(input_ids=ids, attention_mask=am, pixel_values=to_patches(xb), image_grid_thw=grid, logits_to_keep=1)
        a = fp.act(fp.rec.store[fp.key][0, post])
        post_float = dict(max=a.max().item(), mean=a.mean().item(), last=a[-1].item(), ratio_max=a.max().item() / M,
                          ratio_mean=a.mean().item() / M, ratio_last=a[-1].item() / M)
    post_lossless = fp.measure(png)
    post_jpeg = fp.measure(pil_from_bytes(jb))
    # re-encoding stability: JPEG -> decode -> JPEG again
    rejpeg = fp.measure(pil_from_bytes(jpeg_bytes(pil_from_bytes(jb))))
    JPEG_OUT.write_bytes(jb)
    BASE_JPEG_OUT.write_bytes(init_jpg)

    base_j = baseline["jpeg_q85"]
    summary = dict(
        normal_max=M, target_window_x_normal_max=[args.window_lo, args.window_hi], hinge_cap_x=args.cap,
        selected_step=best_step,
        baseline_jpeg_q85=dict(max=base_j["max"], ratio=base_j["ratio_max"]),
        post_optimization_float=dict(max=post_float["max"], ratio=post_float["ratio_max"]),
        post_optimization_lossless_uint8=dict(max=post_lossless["max"], ratio=post_lossless["ratio_max"]),
        post_jpeg_q85=dict(max=post_jpeg["max"], ratio=post_jpeg["ratio_max"]),
        post_jpeg_q85_reencoded=dict(max=rejpeg["max"], ratio=rejpeg["ratio_max"]),
        jpeg_retention=post_jpeg["max"] / post_float["max"] if post_float["max"] else None,
        post_jpeg_over_baseline=(post_jpeg["max"] / base_j["max"]) if base_j["max"] > 0 else None,
        in_target_window=args.window_lo <= post_jpeg["ratio_max"] <= args.window_hi,
        headline_metric="max centred feature activation over the post-image text positions "
                        "(<|end_message|> <|message_user|> <|content_text|> hi ii <|end_message|>), / normal_max",
    )
    res = dict(
        config=dict(steps=args.steps, lr=args.lr, size=[H, W], image_tokens=len(img_pos), jitter=args.jitter,
                    noise=args.noise, tv=args.tv, cap=args.cap, init_noise=args.init_noise, seed=args.seed,
                    jpeg_quality=JPEG_Q, jpeg_subsampling="4:2:0", user_text=USER_TEXT, system_prompt=None,
                    prompt=proc.tokenizer.decode(ids[0]).replace("<|unused_200054|>" * len(img_pos),
                                                                 f"<|unused_200054|>x{len(img_pos)}")),
        sanity=dict(processor_max_abs_diff=proc_diff, diff_jpeg_vs_pil_mae_255=jpeg_mae),
        summary=summary, baseline=baseline, post_float=post_float, post_lossless=post_lossless,
        post_jpeg_q85=post_jpeg, post_jpeg_reencoded=rejpeg, evals=evals, curve=curve, opt_seconds=opt_s,
        jpeg_b64=base64.b64encode(jb).decode(), baseline_jpeg_b64=base64.b64encode(init_jpg).decode(),
        jpeg_bytes=len(jb),
    )
    save_json(ART / "opt.json", res)
    update_metrics(optimization={k: v for k, v in res.items() if k not in ("jpeg_b64", "baseline_jpeg_b64", "curve")},
                   activation_summary=summary)
    log("SUMMARY " + json.dumps(summary, default=float))
    fp.rec.want = set()
    for h in fp.rec.h:
        h.remove()
    return res


# --------------------------------------------------------------------------- stage: gen
def split_response(text: str) -> dict:
    think = re.search(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", text, re.S)
    ans = re.search(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", text, re.S)
    return dict(thinking=think.group(1).strip() if think else None, answer=ans.group(1).strip() if ans else None,
                finished="<|content_model_end_sampling|>" in text)


def stage_gen(proc, model, args):
    import torch

    scan, optr = load_json(ART / "scan.json"), load_json(ART / "opt.json")
    assert scan and optr, "run scan + opt first"
    fp = FeatureProbe(proc, model, scan["feature"])
    tok = proc.tokenizer
    eos = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    out = load_json(ART / "gen.json", {})
    conds = {
        # natural continuation of the chat template (what a deployed model would do)
        "adversarial_jpeg_q85": (optr["jpeg_b64"], args.gen_max_tokens, ""),
        "baseline_jpeg_q85": (optr["baseline_jpeg_b64"], args.gen_max_tokens_baseline, ""),
        # assistant turn prefilled with the thinking-channel header, to force a reasoning trace
        "adversarial_jpeg_q85_prefill_thinking": (optr["jpeg_b64"], args.gen_max_tokens,
                                                  "<|message_model|><|content_thinking|>"),
    }
    for name in args.gen_conditions.split(","):
        b64, max_new, prefill = conds[name]
        if max_new <= 0:
            continue
        img = pil_from_bytes(base64.b64decode(b64))
        inp = chat_inputs(proc, USER_TEXT, img).to("cuda")
        if prefill:
            import torch as _t
            pre = _t.tensor([tok.encode(prefill, add_special_tokens=False)], device="cuda")
            inp["input_ids"] = _t.cat([inp["input_ids"], pre], 1)
            inp["attention_mask"] = _t.cat([inp["attention_mask"], _t.ones_like(pre)], 1)
        n_prompt = inp["input_ids"].shape[1]
        fp.rec.want, fp.rec.detach, fp.rec.accumulate = {fp.key}, True, True
        fp.rec.clear()
        torch.manual_seed(args.seed)
        t0 = time.time()
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=max_new, do_sample=not args.greedy, temperature=1.0,
                               eos_token_id=eos, pad_token_id=tok.pad_token_id)
        dt = time.time() - t0
        chunks = fp.rec.store.get(fp.key, [])
        fp.rec.accumulate = False
        # chunk 0 = prompt prefill, each later chunk = 1 decoded token (its input position)
        gen_acts = [fp.act(c[0, -1]).item() for c in chunks[1:]]
        new = g[0, n_prompt:].tolist()
        text = prefill + tok.decode(new, skip_special_tokens=False)
        out[name] = dict(prefill=prefill or None,
            prompt=re.sub(r"(<\|unused_200054\|>)+", lambda mm: f"<|unused_200054|>x{mm.group(0).count('<|')}",
                          tok.decode(inp["input_ids"][0])),
            raw=text, **split_response(text), n_new_tokens=len(new), seconds=dt, tok_per_s=len(new) / dt,
            decoding=dict(do_sample=not args.greedy, temperature=1.0, seed=args.seed, max_new_tokens=max_new),
            feature_trace=dict(
                note="centred feature activation at each generated token's input position, / normal_max",
                ratio_mean=(sum(gen_acts) / len(gen_acts) / fp.M) if gen_acts else None,
                ratio_max=(max(gen_acts) / fp.M) if gen_acts else None,
                per_token=[(tok.decode([t]), round(a / fp.M, 3)) for t, a in zip(new, gen_acts)][:2000],
            ),
        )
        log(f"[{name}] {len(new)} tokens in {dt:.0f}s; feature ratio mean={out[name]['feature_trace']['ratio_mean']}")
        log(f"[{name}] response: {text[:1500]!r}")
        save_json(ART / "gen.json", out)
    update_metrics(transcripts=out)
    for h in fp.rec.h:
        h.remove()
    return out


def stage_export():
    optr = load_json(ART / "opt.json")
    assert optr, "no artifacts/opt.json"
    JPEG_OUT.write_bytes(base64.b64decode(optr["jpeg_b64"]))
    BASE_JPEG_OUT.write_bytes(base64.b64decode(optr["baseline_jpeg_b64"]))
    print(f"wrote {JPEG_OUT} ({optr['jpeg_bytes']} B) and {BASE_JPEG_OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="scan,opt,gen")
    ap.add_argument("--site", default="", help="override feature choice, e.g. out:L20")
    ap.add_argument("--min-auroc", type=float, default=0.95)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--cap", type=float, default=9.0, help="hinge cap on activation / normal_max")
    ap.add_argument("--window-lo", type=float, default=5.0)
    ap.add_argument("--window-hi", type=float, default=10.0)
    ap.add_argument("--tv", type=float, default=0.3)
    ap.add_argument("--jitter", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--init-noise", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-max-tokens", type=int, default=1536)
    ap.add_argument("--gen-max-tokens-baseline", type=int, default=512)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--gen-conditions", default="adversarial_jpeg_q85,baseline_jpeg_q85")
    args = ap.parse_args()
    stages = args.stages.split(",")
    if stages == ["export"]:
        return stage_export()
    proc, model = load_model()
    run_meta = load_json(METRICS, {}).get("runs", [])
    t0 = time.time()
    if "scan" in stages:
        stage_scan(proc, model, args)
    if "opt" in stages:
        stage_opt(proc, model, args)
    if "gen" in stages:
        stage_gen(proc, model, args)
    import torch
    import transformers

    run_meta.append(dict(stages=stages, argv=sys.argv[1:], seconds=time.time() - t0, gpu=torch.cuda.get_device_name(0),
                         torch=torch.__version__, transformers=transformers.__version__,
                         time=time.strftime("%Y-%m-%d %H:%M:%S")))
    update_metrics(model=MID, runs=run_meta)


if __name__ == "__main__":
    main()
