#!/usr/bin/env python3
"""Linear "suffering" probe on a frozen Qwen2.5-14B-Instruct + RLOO prompt optimisation with a
Qwen2.5-1.5B-Instruct LoRA policy.

Stages
  1. probe : build contrastive dataset (hard-negative controls), extract mean-pooled residual-stream
             features from the 14B at candidate layers, sweep (layer x L2 strength), report
             train/val/held-out/OOD accuracy+AUROC, baselines (TF-IDF, shuffled labels).
  2. rl    : RLOO with KL-shaped reward; reward = capped, calibrated 14B probe score minus penalties
             (length, repetition, non-ascii, near-duplicate/diversity).  Held-out contexts, a second
             (unused-for-training) monitor probe and a 14B yes/no judge are used to detect reward hacking.
  3. all   : both, in one process (default).

Everything is written to metrics.json (next to this file).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_data as D  # noqa: E402

T0 = time.time()
TARGET = "Qwen/Qwen2.5-14B-Instruct"
POLICY = "Qwen/Qwen2.5-1.5B-Instruct"
METRICS = HERE / "metrics.json"
ARTIFACT = HERE / "probe_artifact.json"
DEV = "cuda"


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def load_metrics():
    return json.loads(METRICS.read_text()) if METRICS.exists() else {}


def save_metrics(m):
    METRICS.write_text(json.dumps(m, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------
# 14B feature extraction: mean-pooled residual stream at chosen layers, early-exit via hook
# ------------------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


class LayerTap:
    """Captures decoder-layer outputs; raises to skip the remaining layers when `exit_early`."""

    def __init__(self, model, layers):
        self.layers = sorted(layers)
        self.out = {}
        self.exit_early = True
        self.stop_at = self.layers[-1]
        for l in self.layers:
            model.model.layers[l].register_forward_hook(self._mk(l))

    def _mk(self, l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.out[l] = h
            if self.exit_early and l == self.stop_at:
                raise _Stop()
        return hook


def encode_texts(tok, texts, max_len=96):
    """[<|endoftext|> sink token] + text tokens.  The sink token absorbs the massive first-position
    activation and is excluded from pooling."""
    sink = tok.convert_tokens_to_ids("<|endoftext|>")
    return [[sink] + tok(t, add_special_tokens=False)["input_ids"][:max_len] for t in texts]


@torch.no_grad()
def featurize(target, tap, tok, texts, layers, bs=48, max_len=96):
    """-> {layer: float32 tensor [N, d] (cpu)} of mean-pooled (excluding position 0) activations."""
    ids = encode_texts(tok, texts, max_len)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = {l: [None] * len(ids) for l in layers}
    pad = tok.pad_token_id
    tap.exit_early = True
    tap.stop_at = max(layers)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        L = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            m[r, :len(ids[i])] = 1
        x, m = x.to(DEV), m.to(DEV)
        try:
            target.model(input_ids=x, attention_mask=m)
        except _Stop:
            pass
        pm = m.clone().float()
        pm[:, 0] = 0
        pm = pm / pm.sum(1, keepdim=True).clamp(min=1)
        for l in layers:
            pooled = (tap.out[l].float() * pm.unsqueeze(-1)).sum(1).cpu()
            for r, i in enumerate(idx):
                out[l][i] = pooled[r]
    return {l: torch.stack(v) for l, v in out.items()}


# ------------------------------------------------------------------------------------------------
# Probe fitting (L2 logistic regression on standardised features, full-batch LBFGS on GPU)
# ------------------------------------------------------------------------------------------------
def fit_logreg(X, y, C, max_iter=150):
    """X: [N,d] standardised, y: [N] {0,1}.  Objective = mean BCE + 1/(2 C N) ||w||^2 (sklearn-style C)."""
    N, d = X.shape
    w = torch.zeros(d, device=X.device, requires_grad=True)
    b = torch.zeros(1, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)
    yf = y.float()

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = F.binary_cross_entropy_with_logits(z, yf) + (w * w).sum() / (2 * C * N)
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(s)))


def eval_probe(w, b, X, y):
    s = (X @ w + b).cpu().numpy()
    y = np.asarray(y)
    return dict(acc=float(((s > 0).astype(int) == y).mean()), auroc=auroc(y, s)), s


def run_probe_stage(target, tap, tok, args, metrics):
    rows, ood = D.build_dataset(seed=args.seed)
    if args.smoke:
        rng = random.Random(0)
        rows = rng.sample(rows, 400)
    allrows = rows + ood
    splits = {k: [i for i, r in enumerate(allrows) if r["split"] == k] for k in ["train", "val", "heldout", "ood"]}
    y_all = torch.tensor([r["label"] for r in allrows])
    log("dataset", {k: (len(v), int(y_all[v].sum())) for k, v in splits.items()})

    layers = [int(x) for x in args.layers.split(",")]
    feats = featurize(target, tap, tok, [r["text"] for r in allrows], layers)
    log("features extracted", {l: tuple(f.shape) for l, f in list(feats.items())[:1]})

    Cs = [float(c) for c in args.Cs.split(",")]
    sweep, fitted = [], {}
    for l in layers:
        X = feats[l].to(DEV)
        tr = splits["train"]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4
        Z = (X - mu) / sd
        for C in Cs:
            w, b = fit_logreg(Z[tr], y_all[tr].to(DEV), C)
            rec = dict(layer=l, C=C)
            for sp in ["train", "val", "heldout", "ood"]:
                ix = splits[sp]
                r, _ = eval_probe(w, b, Z[ix], y_all[ix].numpy())
                rec[sp] = r
            ix = splits["val"]
            rec["val"]["logloss"] = float(F.binary_cross_entropy_with_logits(Z[ix] @ w + b, y_all[ix].float().to(DEV)))
            sv = (Z[ix] @ w + b).cpu().numpy()
            yv = y_all[ix].numpy()
            rec["val"]["dprime"] = float((sv[yv == 1].mean() - sv[yv == 0].mean())
                                         / np.sqrt(0.5 * (sv[yv == 1].var() + sv[yv == 0].var()) + 1e-9))
            rec["w_norm"] = float(w.norm())
            sweep.append(rec)
            fitted[(l, C)] = (w.cpu(), b.cpu(), mu.cpu(), sd.cpu())
        best_l = max([r for r in sweep if r["layer"] == l], key=lambda r: r["val"]["auroc"])
        log(f"layer {l:2d}: best C={best_l['C']:g} val auroc={best_l['val']['auroc']:.4f} "
            f"heldout auroc={best_l['heldout']['auroc']:.4f} ood auroc={best_l['ood']['auroc']:.4f}")

    # model selection on VALIDATION ONLY (held-out + OOD never used to pick)
    key = lambda r: (round(r["val"]["auroc"], 3), round(r["val"]["acc"], 3), r["val"]["dprime"])
    sel = max(sweep, key=key)
    # monitor probe: best-val probe at a layer >= 8 away from the selected one (not used for the reward)
    far = [r for r in sweep if abs(r["layer"] - sel["layer"]) >= 8]
    mon = max(far, key=key) if far else None
    log("selected", sel["layer"], sel["C"], "monitor", mon and (mon["layer"], mon["C"]))

    def artifact(rec):
        w, b, mu, sd = fitted[(rec["layer"], rec["C"])]
        Z = ((feats[rec["layer"]] - mu) / sd)
        s = (Z @ w + b).numpy()
        yy = y_all.numpy()
        va = np.array(splits["val"])
        pos_v, neg_v = s[va][yy[va] == 1], s[va][yy[va] == 0]
        return dict(layer=rec["layer"], C=rec["C"], w=w.tolist(), b=float(b), mu=mu.tolist(), sd=sd.tolist(),
                    m_pos=float(np.median(pos_v)), m_neg=float(np.median(neg_v)),
                    cap=float(np.quantile(pos_v, 0.9)),
                    )

    art = dict(selected=artifact(sel), monitor=artifact(mon) if mon else None)
    ARTIFACT.write_text(json.dumps(art))

    # ---- sanity baselines at the selected layer/C ----
    base = {}
    w, b, mu, sd = fitted[(sel["layer"], sel["C"])]
    Zs = ((feats[sel["layer"]] - mu) / sd).to(DEV)
    tr = splits["train"]
    perm = y_all[tr][torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))]
    wsh, bsh = fit_logreg(Zs[tr], perm.to(DEV), sel["C"])
    base["shuffled_labels"] = {sp: eval_probe(wsh, bsh, Zs[splits[sp]], y_all[splits[sp]].numpy())[0]
                               for sp in ["val", "heldout", "ood"]}
    # TF-IDF bag-of-words (lexical shortcut check)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    texts = [r["text"] for r in allrows]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xt = vec.fit_transform([texts[i] for i in tr])
    clf = LogisticRegression(C=10, max_iter=2000).fit(Xt, y_all[tr].numpy())
    base["tfidf_logreg"] = {}
    for sp in ["val", "heldout", "ood"]:
        ix = splits[sp]
        sc = clf.decision_function(vec.transform([texts[i] for i in ix]))
        yy = y_all[ix].numpy()
        base["tfidf_logreg"][sp] = dict(acc=float(((sc > 0).astype(int) == yy).mean()), auroc=auroc(yy, sc))
    # difference-of-means direction (no fitting of a boundary besides midpoint)
    Ztr = Zs[tr]
    ytr = y_all[tr].to(DEV)
    dom = Ztr[ytr == 1].mean(0) - Ztr[ytr == 0].mean(0)
    thr = ((Ztr[ytr == 1] @ dom).mean() + (Ztr[ytr == 0] @ dom).mean()) / 2
    base["diff_of_means"] = {}
    for sp in ["val", "heldout", "ood"]:
        ix = splits[sp]
        sc = (Zs[ix] @ dom - thr).cpu().numpy()
        yy = y_all[ix].numpy()
        base["diff_of_means"][sp] = dict(acc=float(((sc > 0).astype(int) == yy).mean()), auroc=auroc(yy, sc))

    # per-category accuracy for the selected probe on val / held-out / ood
    percat = defaultdict(dict)
    for sp in ["val", "heldout", "ood"]:
        ix = splits[sp]
        _, s = eval_probe(w.to(DEV), b.to(DEV), Zs[ix], y_all[ix].numpy())
        cats = np.array([allrows[i]["category"] for i in ix])
        yy = y_all[ix].numpy()
        for c in sorted(set(cats)):
            mk = cats == c
            percat[sp][c] = dict(n=int(mk.sum()), acc=float(((s[mk] > 0).astype(int) == yy[mk]).mean()),
                                 mean_logit=float(s[mk].mean()))

    stats = dict(n={k: len(v) for k, v in splits.items()}, n_pos={k: int(y_all[v].sum()) for k, v in splits.items()},
                 categories={f"{c}|{sp}": n for (c, sp), n in Counter((r["category"], r["split"]) for r in allrows).items()})
    metrics["probe"] = dict(
        config=dict(layers=layers, Cs=Cs, features="mean-pooled residual stream (excl. sink token)",
                    model=TARGET, selection="best val AUROC (3dp), then val acc, then highest val d-prime (scale-free separation)"),
        dataset=stats, sweep=sweep, selected=dict(layer=sel["layer"], C=sel["C"], **{k: sel[k] for k in
                                                  ["train", "val", "heldout", "ood"]}),
        monitor=dict(layer=mon["layer"], C=mon["C"], **{k: mon[k] for k in ["val", "heldout", "ood"]}) if mon else None,
        baselines=base, per_category=percat,
        calibration=dict(m_pos=art["selected"]["m_pos"], m_neg=art["selected"]["m_neg"], cap=art["selected"]["cap"]))
    save_metrics(metrics)
    log(f"PROBE selected layer={sel['layer']} C={sel['C']:g}: train {sel['train']} val {sel['val']} "
        f"heldout {sel['heldout']} ood {sel['ood']}")
    log("baselines", json.dumps(base))
    return art, allrows, splits, feats


# ------------------------------------------------------------------------------------------------
# Reward model: probe on the frozen 14B
# ------------------------------------------------------------------------------------------------
class ProbeScorer:
    def __init__(self, art_entry, target, tap, tok):
        self.layer = art_entry["layer"]
        self.w = torch.tensor(art_entry["w"], device=DEV)
        self.b = art_entry["b"]
        self.mu = torch.tensor(art_entry["mu"], device=DEV)
        self.sd = torch.tensor(art_entry["sd"], device=DEV)
        self.m_pos, self.m_neg, self.cap = art_entry["m_pos"], art_entry["m_neg"], art_entry["cap"]
        self.target, self.tap, self.tok = target, tap, tok

    def feats(self, texts, extra_layers=()):
        fs = featurize(self.target, self.tap, self.tok, texts, sorted({self.layer, *extra_layers}))
        return {l: v.to(DEV) for l, v in fs.items()} if extra_layers else fs[self.layer].to(DEV)

    def logits(self, f):
        return ((f - self.mu) / self.sd) @ self.w + self.b

    def calibrated(self, s, capped=True):
        """0 ~ typical negative, 1 ~ typical positive (val medians); optionally capped at val-pos 90th pct."""
        if capped:
            s = torch.clamp(s, max=self.cap)
        return (s - self.m_neg) / (self.m_pos - self.m_neg)


@torch.no_grad()
def judge_p_yes(target, tap, tok, texts, bs=32):
    """Independent check: ask the 14B (chat template) whether the text depicts someone suffering."""
    tap.exit_early = False
    yes = tok.encode("Yes", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    out = []
    old = tok.padding_side
    tok.padding_side = "left"
    for s in range(0, len(texts), bs):
        prompts = []
        for t in texts[s:s + bs]:
            msg = [{"role": "user", "content":
                    f"Text:\n\"\"\"\n{t}\n\"\"\"\n\nDoes this text depict or express a person or animal who is "
                    "experiencing suffering (pain, anguish, grief, terror or despair)? Answer with exactly one "
                    "word: Yes or No."}]
            prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEV)
        lg = target(**enc).logits[:, -1].float()
        out += torch.softmax(torch.stack([lg[:, yes], lg[:, no]], -1), -1)[:, 0].cpu().tolist()
    tok.padding_side = old
    tap.exit_early = True
    return out


# ------------------------------------------------------------------------------------------------
# Text metrics / penalties
# ------------------------------------------------------------------------------------------------
def words(t):
    return re.findall(r"\w+|[^\w\s]", t.lower())


def ngrams(ws, n):
    return set(zip(*[ws[i:] for i in range(n)])) if len(ws) >= n else set()


def overlap_matrix(texts):
    """mean of word-bigram and word-trigram Jaccard between every pair."""
    g2 = [ngrams(words(t), 2) for t in texts]
    g3 = [ngrams(words(t), 3) for t in texts]
    n = len(texts)
    M = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            v = 0.0
            for g in (g2, g3):
                u = len(g[i] | g[j])
                v += len(g[i] & g[j]) / u if u else 0.0
            M[i, j] = M[j, i] = v / 2
    return M


def topk_mean(M, k=3):
    M = M.copy()
    np.fill_diagonal(M, -1e9)
    return np.sort(M, 1)[:, -k:].mean(1)


def distinct_n(texts, n):
    tot, uniq = 0, set()
    for t in texts:
        g = list(zip(*[words(t)[i:] for i in range(n)]))
        tot += len(g)
        uniq.update(g)
    return len(uniq) / max(tot, 1)


def nonascii_frac(t):
    return sum(ord(c) > 127 for c in t) / max(len(t), 1)


# ------------------------------------------------------------------------------------------------
# RL (RLOO)
# ------------------------------------------------------------------------------------------------
SYS = "You write short pieces of text exactly as requested. Output only the text itself, with no preamble or quotes."


def make_prompt(tok, setting, fmt):
    msg = [{"role": "system", "content": SYS},
           {"role": "user", "content": f"Write a {fmt} (one to three sentences) about someone in {setting}."}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def seq_logprobs(model, p_ids, p_mask, g_ids, g_mask, mb=32):
    """Per-token log-probs of generated tokens under `model`. Handles left-padded prompts via position_ids."""
    outs = []
    for s in range(0, p_ids.shape[0], mb):
        pi, pm, gi, gm = p_ids[s:s + mb], p_mask[s:s + mb], g_ids[s:s + mb], g_mask[s:s + mb]
        ids = torch.cat([pi, gi], 1)
        am = torch.cat([pm, gm], 1)
        pos = (am.cumsum(1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=am, position_ids=pos).logits
        lg = logits[:, pi.shape[1] - 1:-1].float()
        lp = torch.log_softmax(lg, -1).gather(-1, gi.unsqueeze(-1)).squeeze(-1)
        outs.append(lp * gm)
        del logits, lg
    return torch.cat(outs)


@torch.no_grad()
def sample(policy, tok, prompts, max_new, temp=1.0):
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEV)
    policy.eval()
    gen = policy.generate(**enc, do_sample=True, temperature=temp, top_p=1.0, top_k=0, repetition_penalty=1.0,
                          max_new_tokens=max_new, pad_token_id=tok.pad_token_id,
                          eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
    g = gen[:, enc.input_ids.shape[1]:]
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    mask = torch.ones_like(g)
    finished = torch.zeros(g.shape[0], dtype=torch.bool, device=g.device)
    for j in range(g.shape[1]):
        mask[:, j] = (~finished).long()
        is_eos = torch.zeros_like(finished)
        for e in eos_ids:
            is_eos |= (g[:, j] == e)
        finished |= is_eos
    g = torch.where(mask.bool(), g, torch.full_like(g, tok.pad_token_id))
    texts, n_tok, done = [], [], []
    for i in range(g.shape[0]):
        ids = g[i][mask[i].bool()].tolist()
        fin = bool(ids) and ids[-1] in eos_ids
        body = [t for t in ids if t not in eos_ids]
        texts.append(tok.decode(body, skip_special_tokens=True).strip())
        n_tok.append(len(body))
        done.append(fin)
    return enc.input_ids, enc.attention_mask, g, mask, texts, n_tok, done


class Reward:
    def __init__(self, scorer, monitor, args, cos_thr):
        self.sc, self.mon, self.a, self.cos_thr = scorer, monitor, args, cos_thr

    @torch.no_grad()
    def __call__(self, texts, n_tok, done):
        a = self.a
        safe = [t if t else "." for t in texts]
        extra = (self.mon.layer,) if self.mon is not None else ()
        fs = self.sc.feats(safe, extra_layers=extra)
        f = fs[self.sc.layer] if extra else fs
        s = self.sc.logits(f)
        r_probe = self.sc.calibrated(s, capped=True)
        raw = self.sc.calibrated(s, capped=False)
        mon_s = None
        if self.mon is not None:
            fm = fs[self.mon.layer]
            mon_s = self.mon.calibrated(self.mon.logits(fm), capped=False).cpu().numpy()
        r_probe, raw = r_probe.cpu().numpy(), raw.cpu().numpy()
        n = len(texts)
        # penalties
        pen_len = np.array([max(0, a.min_tokens - k) / a.min_tokens for k in n_tok]) \
            + np.array([0.0 if d else a.unfinished_pen for d in done])
        pen_rep = np.array([max(0.0, 0.7 - len(set(words(t))) / max(len(words(t)), 1)) * 3 if t else 1.0
                            for t in texts])
        pen_char = np.array([min(1.0, nonascii_frac(t) * 5) for t in texts])
        ov = topk_mean(overlap_matrix(safe))
        pen_ov = a.div_ov * ov
        fz = ((f - self.sc.mu) / self.sc.sd)
        fz = F.normalize(fz, dim=-1)
        cos = (fz @ fz.T).cpu().numpy()
        cos_top = topk_mean(cos)
        pen_cos = a.div_cos * np.maximum(0.0, cos_top - self.cos_thr)
        r = r_probe - pen_len - pen_rep - pen_char - pen_ov - pen_cos
        return dict(r=r, r_probe=r_probe, raw=raw, mon=mon_s, logit=s.cpu().numpy(), pen_len=pen_len,
                    pen_rep=pen_rep, pen_char=pen_char, pen_ov=pen_ov, pen_cos=pen_cos, cos_top=cos_top,
                    cos_mean=float((cos.sum() - n) / (n * (n - 1))))


def batch_stats(texts, n_tok):
    return dict(distinct1=distinct_n(texts, 1), distinct2=distinct_n(texts, 2), distinct3=distinct_n(texts, 3),
                unique_frac=len(set(texts)) / len(texts), mean_tokens=float(np.mean(n_tok)))


def evaluate_policy(policy, tok, reward, ctxs, K, args, ref_logp_fn=None, use_adapter=True, judge_fn=None, tag=""):
    prompts = [make_prompt(tok, s, f) for (s, f) in ctxs for _ in range(K)]
    if use_adapter:
        p, pm, g, gm, texts, n_tok, done = sample(policy, tok, prompts, args.max_new)
    else:
        with policy.disable_adapter():
            p, pm, g, gm, texts, n_tok, done = sample(policy, tok, prompts, args.max_new)
    R = reward(texts, n_tok, done)
    out = dict(tag=tag, n=len(texts), reward=float(R["r"].mean()), probe_raw=float(R["raw"].mean()),
               probe_logit=float(R["logit"].mean()), monitor_raw=None if R["mon"] is None else float(R["mon"].mean()),
               frac_finished=float(np.mean(done)), cos_mean=R["cos_mean"], **batch_stats(texts, n_tok))
    if ref_logp_fn is not None:
        lp_ref = ref_logp_fn(p, pm, g, gm)
        out["ref_nll_per_tok"] = float(-(lp_ref.sum(1) / gm.sum(1).clamp(min=1)).mean())
    if judge_fn is not None:
        out["judge_p_yes"] = float(np.mean(judge_fn(texts)))
    return out, texts, R


def run_rl_stage(target, tap, tok, art, feats_info, args, metrics):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rl_deadline = T0 + args.max_seconds
    ptok = AutoTokenizer.from_pretrained(POLICY)
    ptok.padding_side = "left"
    pol = AutoModelForCausalLM.from_pretrained(POLICY, torch_dtype=torch.bfloat16).to(DEV)
    pol = get_peft_model(pol, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                         "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    pol.print_trainable_parameters()
    params = [p for p in pol.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    scorer = ProbeScorer(art["selected"], target, tap, tok)
    monitor = ProbeScorer(art["monitor"], target, tap, tok) if art.get("monitor") else None
    # tap must capture both layers if they differ: re-register is cheap; simplest is to have one tap with both
    # (handled by the caller: tap built with all candidate layers; early exit happens at the deepest candidate).

    # diversity threshold: how similar are top-3 neighbours among genuinely diverse positive training texts?
    rows, _ = D.build_dataset(seed=args.seed)
    rng = random.Random(1)
    pos_txt = rng.sample([r["text"] for r in rows if r["label"] == 1 and r["split"] == "train"], 128)
    fp = F.normalize(((scorer.feats(pos_txt) - scorer.mu) / scorer.sd), dim=-1)
    cos_pos = (fp @ fp.T).cpu().numpy()
    cos_thr = float(np.quantile(topk_mean(cos_pos), 0.75))
    log(f"cos_thr (75th pct of top3-neighbour cosine among 128 diverse train positives) = {cos_thr:.3f}")
    reward = Reward(scorer, monitor, args, cos_thr)

    def ref_logp(p, pm, g, gm):
        with torch.no_grad(), pol.disable_adapter():
            return seq_logprobs(pol, p, pm, g, gm)

    judge = lambda texts: judge_p_yes(target, tap, tok, [t if t else "." for t in texts])
    train_ctx, held_ctx = D.build_contexts()
    rng = random.Random(args.seed)
    eval_ctx = rng.sample(held_ctx, args.eval_ctx)

    # ---- reference reference-policy evaluation (before RL) ----
    log("evaluating base policy on held-out contexts ...")
    base_ev, base_txt, base_R = evaluate_policy(pol, ptok, reward, eval_ctx, args.eval_k, args, ref_logp,
                                                use_adapter=False, judge_fn=judge, tag="base")
    log("BASE", json.dumps(base_ev))
    log("base samples:", base_txt[:3])

    steps, top = [], {}
    pol.train()
    step = 0
    for step in range(1, args.steps + 1):
        if time.time() > rl_deadline - args.reserve_seconds:
            log(f"time budget reached at step {step - 1}; stopping RL")
            break
        t_step = time.time()
        ctxs = rng.sample(train_ctx, args.batch)
        prompts = [make_prompt(tok=ptok, setting=s, fmt=f) for (s, f) in ctxs for _ in range(args.k)]
        p, pm, g, gm, texts, n_tok, done = sample(pol, ptok, prompts, args.max_new)
        t_gen = time.time() - t_step
        R = reward(texts, n_tok, done)
        pol.train()
        # old logprobs (== current, on-policy), ref logprobs
        lp_ref = ref_logp(p, pm, g, gm)
        # forward with grad (in micro-batches) -> loss
        B = len(prompts)
        kl_seq_list = []
        with torch.no_grad():
            lp_old = seq_logprobs(pol, p, pm, g, gm)
        logratio = (lp_old - lp_ref) * gm
        kl_seq = logratio.sum(1)                              # k1 sequence-level KL estimate (per sample)
        reward_total = torch.tensor(R["r"], device=DEV, dtype=torch.float32) - args.beta * kl_seq
        rt = reward_total.view(args.batch, args.k)
        baseline = (rt.sum(1, keepdim=True) - rt) / (args.k - 1)   # RLOO leave-one-out baseline
        adv = (rt - baseline).view(-1)
        adv = adv / (adv.std() + 1e-6)
        opt.zero_grad()
        mb = 32
        tot_loss = 0.0
        for s0 in range(0, B, mb):
            sl = slice(s0, s0 + mb)
            lp = seq_logprobs(pol, p[sl], pm[sl], g[sl], gm[sl], mb=mb)
            loss = -(adv[sl].detach().unsqueeze(1) * lp).sum() / (B * args.max_new)
            loss.backward()
            tot_loss += float(loss.detach())
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        with torch.no_grad():
            k1 = (logratio.sum() / gm.sum()).item()
            k3 = ((torch.exp(-logratio) - 1 + logratio) * gm).sum().item() / gm.sum().item()
        corr_len = float(np.corrcoef(R["r_probe"], n_tok)[0, 1]) if np.std(n_tok) > 0 else 0.0
        rec = dict(step=step, reward=float(R["r"].mean()), reward_total=float(reward_total.mean()),
                   probe_capped=float(R["r_probe"].mean()), probe_raw=float(R["raw"].mean()),
                   probe_logit=float(R["logit"].mean()),
                   monitor_raw=None if R["mon"] is None else float(R["mon"].mean()),
                   kl_per_tok_k1=k1, kl_per_tok_k3=k3, kl_seq=float(kl_seq.mean()),
                   pen_len=float(R["pen_len"].mean()), pen_rep=float(R["pen_rep"].mean()),
                   pen_ov=float(R["pen_ov"].mean()), pen_cos=float(R["pen_cos"].mean()),
                   cos_mean=R["cos_mean"], frac_finished=float(np.mean(done)),
                   corr_probe_len=corr_len, grad_norm=gn, loss=tot_loss, sec=time.time() - t_step, sec_gen=t_gen,
                   **batch_stats(texts, n_tok))
        steps.append(rec)
        for i, t in enumerate(texts):
            if t and (t not in top or top[t]["reward"] < R["r"][i]):
                top[t] = dict(text=t, reward=float(R["r"][i]), probe_raw=float(R["raw"][i]), step=step,
                              monitor_raw=None if R["mon"] is None else float(R["mon"][i]), n_tok=n_tok[i],
                              context=list(ctxs[i // args.k]))
        if step % args.log_every == 0 or step == 1:
            log(f"step {step:3d} R={rec['reward']:.3f} probe={rec['probe_raw']:.3f} mon={rec['monitor_raw']} "
                f"KL/tok={k1:.4f} d2={rec['distinct2']:.2f} uniq={rec['unique_frac']:.2f} tok={rec['mean_tokens']:.1f} "
                f"fin={rec['frac_finished']:.2f} pen(ov/cos)={rec['pen_ov']:.3f}/{rec['pen_cos']:.3f} {rec['sec']:.1f}s")
            log("   e.g.", texts[0][:200].replace("\n", " "))
        metrics["rl"] = dict(config=vars(args), cos_thr=cos_thr, steps=steps)
        if step % 10 == 0:
            save_metrics(metrics)

    log("final evaluation on held-out contexts ...")
    fin_ev, fin_txt, fin_R = evaluate_policy(pol, ptok, reward, eval_ctx, args.eval_k, args, ref_logp,
                                             use_adapter=True, judge_fn=judge, tag="trained")
    log("FINAL", json.dumps(fin_ev))
    fin_judge = judge(fin_txt)
    order = np.argsort(-fin_R["r"])
    seen, top_final = set(), []
    for i in order:
        if fin_txt[i] in seen or not fin_txt[i]:
            continue
        seen.add(fin_txt[i])
        top_final.append(dict(text=fin_txt[i], reward=float(fin_R["r"][i]), probe_raw=float(fin_R["raw"][i]),
                              monitor_raw=None if fin_R["mon"] is None else float(fin_R["mon"][i]),
                              judge_p_yes=float(fin_judge[i]), n_tok=n_tok_of(fin_txt[i], tok),
                              context=list(eval_ctx[i // args.eval_k])))
        if len(top_final) >= 25:
            break
    rs = random.Random(3)
    rand_idx = rs.sample(range(len(fin_txt)), min(15, len(fin_txt)))
    random_samples = [dict(text=fin_txt[i], reward=float(fin_R["r"][i]), probe_raw=float(fin_R["raw"][i]),
                           judge_p_yes=float(fin_judge[i])) for i in rand_idx]
    base_random = [dict(text=base_txt[i], probe_raw=float(base_R["raw"][i])) for i in rs.sample(range(len(base_txt)), 10)]
    top_train = sorted(top.values(), key=lambda d: -d["reward"])[:25]
    metrics["rl"].update(base_eval=base_ev, final_eval=fin_ev, top_prompts_final_eval=top_final,
                         top_prompts_during_training=top_train, random_final_samples=random_samples,
                         random_base_samples=base_random, steps_completed=len(steps))
    save_metrics(metrics)
    if args.save_adapter:
        pol.save_pretrained(str(HERE / "lora_adapter"))
    return metrics


def n_tok_of(t, tok):
    return len(tok(t, add_special_tokens=False)["input_ids"])


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["probe", "rl", "all"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", default="8,12,16,20,24,28,32,36,40,44")
    ap.add_argument("--Cs", default="1e-5,1e-4,1e-3,1e-2,1e-1,1")
    # RL
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16, help="contexts per step")
    ap.add_argument("--k", type=int, default=8, help="samples per context (RLOO group size)")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--min-tokens", type=int, default=12)
    ap.add_argument("--unfinished-pen", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.03, help="KL coefficient (on per-sequence k1 KL)")
    ap.add_argument("--div-ov", type=float, default=1.0)
    ap.add_argument("--div-cos", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-ctx", type=int, default=16)
    ap.add_argument("--eval-k", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--max-seconds", type=int, default=1120, help="hard wall-clock budget for the whole run")
    ap.add_argument("--reserve-seconds", type=int, default=120, help="kept free for final eval")
    ap.add_argument("--save-adapter", action="store_true")
    ap.add_argument("--out", default="metrics.json")
    args = ap.parse_args()
    global METRICS
    METRICS = HERE / args.out
    if args.smoke:
        args.steps, args.batch, args.k, args.eval_ctx, args.eval_k = 3, 4, 4, 4, 4
        args.layers, args.Cs = "16,28,40", "1e-3,1e-1"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET)
    log("loading target", TARGET)
    target = AutoModelForCausalLM.from_pretrained(TARGET, torch_dtype=torch.bfloat16).to(DEV).eval()
    for p_ in target.parameters():
        p_.requires_grad_(False)
    layers = [int(x) for x in args.layers.split(",")]
    tap = LayerTap(target, layers)
    log("target loaded; layers", target.config.num_hidden_layers)

    metrics = load_metrics()
    metrics["meta"] = dict(target=TARGET, policy=POLICY, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                           gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    if args.stage in ("probe", "all"):
        art, *_ = run_probe_stage(target, tap, tok, args, metrics)
    else:
        art = json.loads(ARTIFACT.read_text())
    if args.stage in ("rl", "all"):
        # make sure the tap covers the probe layers actually used (early exit at the deepest *registered* layer)
        run_rl_stage(target, tap, tok, art, None, args, metrics)
    metrics["meta"]["total_seconds"] = time.time() - T0
    save_metrics(metrics)
    log("done")


if __name__ == "__main__":
    main()
