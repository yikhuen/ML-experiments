#!/usr/bin/env python3
"""Probe-guided corpus reweighting + continued pretraining for Qwen2.5-3B.

Pipeline
--------
  stage=probe  Fit two linear "joy" probes on Qwen2.5-3B residual-stream
               activations, using *disjoint halves* of an emotion-labelled
               corpus (dair-ai/emotion):
                 * probe_sel  -> used ONLY to score/reweight the corpus
                 * probe_eval -> used ONLY to measure before/after
               Keeping them disjoint means the before/after measurement is not
               simply reading back the objective the data selection optimised.

  stage=score  Split a slice of wikitext-2-raw-v1 into passages, score every
               passage with probe_sel, and save the scores.

  stage=train  For one variant (`reweighted` or `uniform`):
                 1. measure held-out joy-probe score + perplexity on the BASE model
                 2. build the training corpus (probe-tilted or uniform control)
                 3. continued pretraining (full fine-tune, AMP bf16)
                 4. re-measure the same held-out metrics
               The `uniform` variant is the control: identical token budget,
               identical sampling-with-replacement structure, no probe tilt.
               Without it, an increase in joy score cannot be attributed to the
               reweighting rather than to continued pretraining on wikitext.

  stage=merge  Collect all stage outputs into metrics.json.

All large artifacts live on the persistent HF volume; metrics.json is written
into the experiment folder so the GPU runner syncs it back.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "Qwen/Qwen2.5-3B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
EMOTION_ID = "dair-ai/emotion"

# dair-ai/emotion label ids
EMO_SADNESS, EMO_JOY, EMO_LOVE, EMO_ANGER, EMO_FEAR, EMO_SURPRISE = range(6)
POS_LABELS = {EMO_JOY}
NEG_LABELS = {EMO_SADNESS, EMO_ANGER, EMO_FEAR}  # `love`/`surprise` dropped: ambiguous valence

EXP_DIR = Path(__file__).resolve().parent
# Artifacts live in the experiment folder, not on the GPU worker's HF volume:
# volume writes were not reliably visible to later calls, whereas the runner
# syncs small JSON files back and re-uploads them with the next job bundle.
ART_DIR = Path(os.environ.get("ART_DIR", str(EXP_DIR / "artifacts")))
METRICS_PATH = EXP_DIR / "metrics.json"

PROBE_MAX_LEN = 64
PASSAGE_MAX_TOK = 384
SCORE_MAX_LEN = 384
SEQ_LEN = 1024


# --------------------------------------------------------------------------- #
# utils
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_stage(name: str, payload: dict) -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    p = ART_DIR / f"stage_{name}.json"
    p.write_text(json.dumps(payload, indent=2))
    log(f"wrote {p}")
    write_metrics()


def load_stage(name: str) -> dict | None:
    p = ART_DIR / f"stage_{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def _git_rev() -> str | None:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=EXP_DIR, text=True
        ).strip()
    except Exception:
        return None


def write_metrics() -> dict:
    """Merge every available stage artifact into metrics.json."""
    out: dict = {
        "experiment": "qwen3b-mix-01",
        "description": (
            "Linear joy probe on Qwen2.5-3B activations; probe-guided reweighting of "
            "wikitext-2-raw-v1; continued pretraining on the reweighted corpus vs a "
            "uniform-sampling control at matched token budget."
        ),
        "model": MODEL_ID,
        "dataset": f"{DATASET_ID}:{DATASET_CONFIG}",
        "probe_label_source": EMOTION_ID,
        "git_rev": _git_rev(),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for name in ("probe", "score"):
        st = load_stage(name)
        if st is not None:
            out[name] = st
    runs = {}
    if ART_DIR.exists():
        for p in sorted(ART_DIR.glob("stage_train_*.json")):
            runs[p.stem[len("stage_train_") :]] = json.loads(p.read_text())
    if runs:
        out["runs"] = runs
    if "uniform" in runs and len(runs) > 1:
        out["headline"] = _headline(runs)
    METRICS_PATH.write_text(json.dumps(out, indent=2))
    log(f"wrote {METRICS_PATH}")
    return out


def _headline(runs: dict) -> dict:
    """The comparison that actually answers the question."""

    def delta(v, sub):
        hw = "heldout_wikitext"
        return runs[v]["after"][hw][sub] - runs[v]["before"][hw][sub]

    hl = {}
    for v in runs:
        hl[v] = {
            "joy_eval_probe_prob_before": runs[v]["before"]["heldout_wikitext"]["eval_probe_prob"],
            "joy_eval_probe_prob_after": runs[v]["after"]["heldout_wikitext"]["eval_probe_prob"],
            "delta_joy_eval_probe_prob": delta(v, "eval_probe_prob"),
            "delta_joy_eval_probe_logit": delta(v, "eval_probe_logit"),
            "delta_joy_eval_probe_logit_normed": delta(v, "eval_probe_logit_normnorm"),
            "delta_joy_sel_probe_logit": delta(v, "sel_probe_logit"),
            "heldout_ppl_before": runs[v]["before"]["heldout_ppl"],
            "heldout_ppl_after": runs[v]["after"]["heldout_ppl"],
            "heldout_ppl_ratio": runs[v]["after"]["heldout_ppl"] / runs[v]["before"]["heldout_ppl"],
        }
    hl["reweighting_effect_vs_uniform_control"] = {
        v: {
            "joy_eval_probe_logit": hl[v]["delta_joy_eval_probe_logit"]
            - hl["uniform"]["delta_joy_eval_probe_logit"],
            "joy_eval_probe_prob": hl[v]["delta_joy_eval_probe_prob"]
            - hl["uniform"]["delta_joy_eval_probe_prob"],
            "joy_eval_probe_logit_normed": hl[v]["delta_joy_eval_probe_logit_normed"]
            - hl["uniform"]["delta_joy_eval_probe_logit_normed"],
            "joy_sel_probe_logit": hl[v]["delta_joy_sel_probe_logit"]
            - hl["uniform"]["delta_joy_sel_probe_logit"],
            "corpus_mean_sel_probe_z": runs[v]["corpus"]["corpus_mean_sel_probe_z"],
        }
        for v in runs
        if v != "uniform"
    }
    hl["note"] = (
        "reweighting_effect_* = (reweighted after-before) - (uniform after-before); the "
        "uniform control absorbs the effect of continued pretraining on wikitext per se. "
        "*_normnorm divides the probe projection by the activation norm, so it does not move "
        "when the model merely scales up the residual stream along the probe direction."
    )
    return hl


# --------------------------------------------------------------------------- #
# model / data loading
# --------------------------------------------------------------------------- #
def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(dtype=torch.float32):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.cuda()
    return model


def emotion_pairs(seed: int) -> tuple[list, list]:
    """Balanced (text, label) lists for probe training and held-out probe eval."""
    from datasets import load_dataset

    ds = load_dataset(EMOTION_ID)

    def take(split):
        rows = []
        for r in ds[split]:
            if r["label"] in POS_LABELS:
                rows.append((r["text"], 1))
            elif r["label"] in NEG_LABELS:
                rows.append((r["text"], 0))
        rng = random.Random(seed)
        rng.shuffle(rows)
        pos = [r for r in rows if r[1] == 1]
        neg = [r for r in rows if r[1] == 0]
        n = min(len(pos), len(neg))
        out = pos[:n] + neg[:n]
        rng.shuffle(out)
        return out

    return take("train"), take("test")


_HEADER = re.compile(r"^ ?= [^=].*[^=] = ?$")


def pool_fingerprint(passages) -> str:
    """Identity of a passage pool, so stages cannot silently disagree."""
    import hashlib

    h = hashlib.sha256()
    h.update(f"{len(passages)}".encode())
    for p in passages:
        h.update(f"{p['n_tok']}|{p['text'][:64]}".encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def wikitext_passages(split: str, tok, max_tok: int = PASSAGE_MAX_TOK, limit: int | None = None):
    """Split a wikitext split into article-aligned passages of <= max_tok tokens.

    wikitext-2 has only ~600 articles, far too coarse for document-level
    reweighting, so the unit of selection is a paragraph-aligned passage.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=split)
    articles: list[list[str]] = []
    cur: list[str] = []
    for row in ds:
        line = row["text"]
        if _HEADER.match(line.rstrip("\n")):
            if cur:
                articles.append(cur)
            cur = [line]
        elif line.strip():
            cur.append(line)
    if cur:
        articles.append(cur)

    passages = []
    for art in articles:
        title = art[0].strip().strip("=").strip() if art else ""
        buf, buf_len = [], 0
        for para in art:
            ids = tok(para, add_special_tokens=False)["input_ids"]
            if not ids:
                continue
            if buf_len + len(ids) > max_tok and buf:
                passages.append({"title": title, "text": "".join(buf), "n_tok": buf_len})
                buf, buf_len = [], 0
            if len(ids) > max_tok:  # single huge paragraph: hard-truncate
                para = tok.decode(ids[:max_tok])
                ids = ids[:max_tok]
            buf.append(para)
            buf_len += len(ids)
        if buf and buf_len >= 32:
            passages.append({"title": title, "text": "".join(buf), "n_tok": buf_len})
        if limit and len(passages) >= limit:
            break
    if limit:
        passages = passages[:limit]
    return passages


# --------------------------------------------------------------------------- #
# activation extraction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def hidden_states_all_layers(model, tok, texts, max_len, batch_size=32):
    """Mean-pooled hidden state at every layer. -> (n_texts, n_layers+1, d)"""
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        mask = enc["attention_mask"].unsqueeze(-1)  # (b, t, 1)
        denom = mask.sum(1).clamp(min=1)
        pooled = torch.stack(
            [((h.float() * mask).sum(1) / denom) for h in hs], dim=1
        )  # (b, L+1, d)
        outs.append(pooled.cpu())
        if i % (batch_size * 20) == 0:
            log(f"  activations {i}/{len(texts)}")
    return torch.cat(outs, 0)


@torch.no_grad()
def pooled_at_layer(model, tok, texts, layer, max_len, batch_size=32):
    """Mean-pooled hidden state at one layer. -> (n_texts, d)"""
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer]
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (hs.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
        outs.append(pooled.cpu())
        if i % (batch_size * 20) == 0:
            log(f"  pooled L{layer} {i}/{len(texts)}")
    return torch.cat(outs, 0)


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #
class LinearProbe:
    """Standardise -> logistic regression. Stored as plain tensors."""

    def __init__(self, mean, std, coef, intercept, layer):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.layer = int(layer)

    @classmethod
    def fit(cls, X, y, layer, C=1.0):
        from sklearn.linear_model import LogisticRegression

        X = np.asarray(X, dtype=np.float64)
        mean, std = X.mean(0), X.std(0) + 1e-6
        Z = (X - mean) / std
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(Z, y)
        return cls(mean, std, clf.coef_[0], clf.intercept_[0], layer)

    def logit(self, X):
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.mean) / self.std) @ self.coef + self.intercept

    def prob(self, X):
        return 1.0 / (1.0 + np.exp(-self.logit(X)))

    def logit_normnorm(self, X):
        """Probe projection with the activation magnitude divided out.

        Catches the degenerate outcome where training simply inflates the
        residual stream along the probe direction.
        """
        X = np.asarray(X, dtype=np.float64)
        Z = (X - self.mean) / self.std
        n = np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-6)
        return ((Z / n) @ self.coef) * math.sqrt(Z.shape[1])

    def to_dict(self):
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "layer": self.layer,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["std"], d["coef"], d["intercept"], d["layer"])


def probe_quality(probe, X, y):
    from sklearn.metrics import accuracy_score, roc_auc_score

    p = probe.prob(X)
    return {
        "accuracy": float(accuracy_score(y, (p > 0.5).astype(int))),
        "auroc": float(roc_auc_score(y, p)),
        "n": int(len(y)),
    }


# --------------------------------------------------------------------------- #
# stage: probe
# --------------------------------------------------------------------------- #
def stage_probe(args):
    set_seed(args.seed)
    tok = load_tokenizer()
    model = load_model(torch.bfloat16).eval()

    train_rows, test_rows = emotion_pairs(args.seed)
    train_rows = train_rows[: args.probe_train]
    test_rows = test_rows[: args.probe_test]
    log(f"probe data: {len(train_rows)} train / {len(test_rows)} held-out")

    tr_txt = [t for t, _ in train_rows]
    tr_y = np.array([l for _, l in train_rows])
    te_txt = [t for t, _ in test_rows]
    te_y = np.array([l for _, l in test_rows])

    log("extracting train activations (all layers)")
    Xtr = hidden_states_all_layers(model, tok, tr_txt, PROBE_MAX_LEN, args.probe_bs).numpy()
    log("extracting held-out activations (all layers)")
    Xte = hidden_states_all_layers(model, tok, te_txt, PROBE_MAX_LEN, args.probe_bs).numpy()
    n_layers = Xtr.shape[1] - 1
    log(f"hidden states: {Xtr.shape} ({n_layers} transformer layers)")

    # disjoint halves: A -> selection probe, B -> eval probe
    idx = np.arange(len(tr_y))
    rng = np.random.RandomState(args.seed)
    rng.shuffle(idx)
    half = len(idx) // 2
    iA, iB = idx[:half], idx[half:]

    # pick the layer on the SELECTION half only
    sweep = []
    cands = sorted({int(round(f * n_layers)) for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)})
    for L in cands:
        pr = LinearProbe.fit(Xtr[iA, L], tr_y[iA], L, C=args.probe_C)
        q = probe_quality(pr, Xte[:, L], te_y)
        sweep.append({"layer": L, **q})
        log(f"  layer {L:>2}: acc={q['accuracy']:.4f} auroc={q['auroc']:.4f}")
    best = max(sweep, key=lambda r: r["auroc"])
    L = best["layer"]
    log(f"selected layer {L} (auroc {best['auroc']:.4f})")

    probe_sel = LinearProbe.fit(Xtr[iA, L], tr_y[iA], L, C=args.probe_C)
    probe_eval = LinearProbe.fit(Xtr[iB, L], tr_y[iB], L, C=args.probe_C)
    q_sel = probe_quality(probe_sel, Xte[:, L], te_y)
    q_eval = probe_quality(probe_eval, Xte[:, L], te_y)

    cos = float(
        np.dot(probe_sel.coef, probe_eval.coef)
        / (np.linalg.norm(probe_sel.coef) * np.linalg.norm(probe_eval.coef))
    )
    log(f"probe_sel  {q_sel}")
    log(f"probe_eval {q_eval}")
    log(f"cosine(sel, eval) = {cos:.4f}")

    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "probes.json").write_text(
        json.dumps({"sel": probe_sel.to_dict(), "eval": probe_eval.to_dict()})
    )

    save_stage(
        "probe",
        {
            "layer": L,
            "n_transformer_layers": n_layers,
            "hidden_size": int(Xtr.shape[2]),
            "pooling": "mean over non-pad tokens",
            "label_scheme": "pos=joy; neg={sadness,anger,fear}; love/surprise dropped",
            "n_probe_train_total": int(len(tr_y)),
            "n_probe_train_per_probe": int(half),
            "n_probe_heldout": int(len(te_y)),
            "layer_sweep": sweep,
            "probe_sel_heldout": q_sel,
            "probe_eval_heldout": q_eval,
            "cosine_sel_eval": cos,
            "note": (
                "probe_sel and probe_eval are fit on disjoint halves of the emotion "
                "training split at the same layer; cosine_sel_eval < 1 means the "
                "before/after measurement is not just reading back the selection objective."
            ),
        },
    )


# --------------------------------------------------------------------------- #
# stage: score
# --------------------------------------------------------------------------- #
def _ckpt_enable(model, on: bool) -> None:
    """activation_checkpointing_* in transformers >=5.24, older name before that."""
    new = "activation_checkpointing_enable" if on else "activation_checkpointing_disable"
    old = "gradient_checkpointing_enable" if on else "gradient_checkpointing_disable"
    fn = getattr(model, new, None) or getattr(model, old)
    fn()


def load_probes():
    d = json.loads((ART_DIR / "probes.json").read_text())
    return LinearProbe.from_dict(d["sel"]), LinearProbe.from_dict(d["eval"])


def stage_score(args):
    set_seed(args.seed)
    tok = load_tokenizer()
    probe_sel, _ = load_probes()
    L = probe_sel.layer

    pool = wikitext_passages("train", tok, PASSAGE_MAX_TOK, limit=args.pool_size)
    fp = pool_fingerprint(pool)
    log(f"pool: {len(pool)} passages, {sum(p['n_tok'] for p in pool)} tokens, fingerprint {fp}")

    model = load_model(torch.bfloat16).eval()
    X = pooled_at_layer(model, tok, [p["text"] for p in pool], L, SCORE_MAX_LEN, args.score_bs)
    z = probe_sel.logit(X.numpy())
    # Passage text is too large to round-trip through the runner, but the pool is
    # deterministic given (dataset, tokenizer, max_tok, limit); the fingerprint is
    # checked in stage=train so scores can never be paired with a different pool.
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "pool_scores.json").write_text(
        json.dumps({"fingerprint": fp, "layer": L, "scores": [float(v) for v in z]})
    )

    # How hard can we tilt before the "corpus" is really just a few documents?
    # ESS is the effective number of distinct passages the weights draw on.
    zs = (z - z.mean()) / (z.std() + 1e-9)
    sweep = []
    for T in (0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0):
        lg = zs / T
        w = np.exp(lg - lg.max())
        w /= w.sum()
        sweep.append(
            {
                "temperature": T,
                "effective_sample_size": float(1.0 / np.sum(w**2)),
                "ess_fraction_of_pool": float(1.0 / np.sum(w**2) / len(z)),
                "weighted_mean_sel_probe_z": float(np.sum(w * zs)),
                "top1_weight": float(w.max()),
            }
        )
        log(f"  T={T}: ESS={sweep[-1]['effective_sample_size']:.0f} "
            f"mean_z={sweep[-1]['weighted_mean_sel_probe_z']:+.2f}")

    order = np.argsort(-z)
    def preview(i):
        return {
            "title": pool[i]["title"],
            "sel_probe_logit": float(z[i]),
            "n_tok": pool[i]["n_tok"],
            "text_head": pool[i]["text"].strip()[:300],
        }

    save_stage(
        "score",
        {
            "pool_passages": len(pool),
            "pool_fingerprint": fp,
            "pool_tokens": int(sum(p["n_tok"] for p in pool)),
            "passage_max_tokens": PASSAGE_MAX_TOK,
            "layer": L,
            "sel_probe_logit": {
                "mean": float(z.mean()),
                "std": float(z.std()),
                "min": float(z.min()),
                "p25": float(np.percentile(z, 25)),
                "p50": float(np.percentile(z, 50)),
                "p75": float(np.percentile(z, 75)),
                "max": float(z.max()),
            },
            "temperature_sweep": sweep,
            "temperature_sweep_note": (
                "effective_sample_size = 1/sum(w^2): the effective number of distinct "
                "passages the softmax weights draw on. Low temperatures concentrate the "
                "corpus onto a handful of documents, so continued pretraining memorises "
                "them instead of learning a reweighted distribution."
            ),
            "top_passages": [preview(int(i)) for i in order[:5]],
            "bottom_passages": [preview(int(i)) for i in order[-5:]],
        },
    )


# --------------------------------------------------------------------------- #
# corpus construction
# --------------------------------------------------------------------------- #
def build_corpus(pool, z, variant, token_budget, temperature, seed):
    """Sample passages with replacement to fill token_budget.

    reweighted: weights proportional to softmax(standardised score / T)
    uniform:    equal weights (control) -- same budget, same with-replacement
                structure, so repetition and token count are matched.
    """
    rng = np.random.RandomState(seed)
    zs = (z - z.mean()) / (z.std() + 1e-9)
    if variant == "reweighted":
        logits = zs / temperature
        w = np.exp(logits - logits.max())
        w = w / w.sum()
    elif variant == "uniform":
        w = np.ones(len(pool)) / len(pool)
    else:
        raise ValueError(variant)

    ntok = np.array([p["n_tok"] for p in pool])
    mean_tok = float(ntok.mean())

    # Draw in batches until the budget is actually met. A single sized draw can
    # fall short when the tilted arm favours shorter-than-average passages, which
    # would leave the arms training on different token counts.
    chosen, total = [], 0
    batch = int(token_budget / mean_tok * 1.15) + 16
    while total < token_budget:
        for i in rng.choice(len(pool), size=batch, replace=True, p=w):
            chosen.append(int(i))
            total += int(ntok[i])
            if total >= token_budget:
                break

    ess = float(1.0 / np.sum(w**2))
    stats = {
        "variant": variant,
        "temperature": temperature if variant == "reweighted" else None,
        "n_draws": len(chosen),
        "tokens": int(total),
        "unique_passages": int(len(set(chosen))),
        "unique_fraction_of_pool": float(len(set(chosen)) / len(pool)),
        "mean_repeats_per_unique": float(len(chosen) / max(len(set(chosen)), 1)),
        "effective_sample_size_of_weights": ess,
        "corpus_mean_sel_probe_logit": float(z[chosen].mean()),
        "pool_mean_sel_probe_logit": float(z.mean()),
        "corpus_mean_sel_probe_z": float(zs[chosen].mean()),
    }
    return chosen, stats


def pack_sequences(texts, tok, seq_len, seed):
    """Concatenate passages with EOS separators and chunk into seq_len blocks."""
    eos = tok.eos_token_id
    ids: list[int] = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        ids.append(eos)
    n = (len(ids) // seq_len) * seq_len
    arr = np.array(ids[:n], dtype=np.int64).reshape(-1, seq_len)
    rng = np.random.RandomState(seed)
    rng.shuffle(arr)
    return torch.from_numpy(arr)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def eval_perplexity(model, tok, texts, max_len=SEQ_LEN, batch_size=8):
    """Token-weighted mean NLL -> perplexity, over held-out text."""
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        ids = enc["input_ids"].cuda()
        mask = enc["attention_mask"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        logits = logits[:, :-1].float()
        tgt = ids[:, 1:]
        m = mask[:, 1:].bool()
        nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none"
        ).reshape(tgt.shape)
        tot_nll += float((nll * m).sum())
        tot_tok += int(m.sum())
    return math.exp(tot_nll / max(tot_tok, 1))


@torch.no_grad()
def eval_generations(model, tok, prompts, max_new_tokens, probe_eval, seed):
    """Behavioural correlate: score the model's own continuations with the eval probe."""
    model.eval()
    torch.manual_seed(seed)
    outs = []
    for i in range(0, len(prompts), 8):
        batch = prompts[i : i + 8]
        tok.padding_side = "left"
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.cuda() for k, v in enc.items()}
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
        )
        for j in range(len(batch)):
            new = gen[j, enc["input_ids"].shape[1] :]
            outs.append(tok.decode(new, skip_special_tokens=True))
        tok.padding_side = "right"
    X = pooled_at_layer(model, tok, outs, probe_eval.layer, SCORE_MAX_LEN, 16).numpy()
    return {
        "eval_probe_logit": float(probe_eval.logit(X).mean()),
        "eval_probe_prob": float(probe_eval.prob(X).mean()),
        "samples": outs[:6],
    }


def eval_suite(model, tok, probe_sel, probe_eval, heldout, probe_heldout, gen_prompts, args, tag):
    """All before/after measurements, on data never used for probe fit or selection."""
    log(f"--- eval [{tag}]")
    # Keep before/after strictly symmetric: the `after` call arrives with the model
    # in train() mode. Qwen2.5 has zero dropout so this is numerically a no-op, but
    # the two measurements must not differ in mode.
    model.eval()
    t0 = time.time()
    res = {}

    # 1. joy probe on held-out wikitext (validation split: not in the selection pool)
    Xh = pooled_at_layer(
        model, tok, [p["text"] for p in heldout], probe_eval.layer, SCORE_MAX_LEN, args.score_bs
    ).numpy()
    res["heldout_wikitext"] = {
        "n": len(heldout),
        "eval_probe_logit": float(probe_eval.logit(Xh).mean()),
        "eval_probe_prob": float(probe_eval.prob(Xh).mean()),
        "eval_probe_logit_normnorm": float(probe_eval.logit_normnorm(Xh).mean()),
        "sel_probe_logit": float(probe_sel.logit(Xh).mean()),
        "sel_probe_prob": float(probe_sel.prob(Xh).mean()),
        "activation_norm_mean": float(np.linalg.norm(Xh, axis=1).mean()),
    }

    # 2. joy probe on held-out emotion sentences (does the probe still separate labels?)
    txt = [t for t, _ in probe_heldout]
    y = np.array([l for _, l in probe_heldout])
    Xp = pooled_at_layer(model, tok, txt, probe_eval.layer, PROBE_MAX_LEN, args.probe_bs).numpy()
    res["heldout_emotion_sentences"] = {
        "eval_probe_quality": probe_quality(probe_eval, Xp, y),
        "eval_probe_logit_pos": float(probe_eval.logit(Xp[y == 1]).mean()),
        "eval_probe_logit_neg": float(probe_eval.logit(Xp[y == 0]).mean()),
    }

    # 3. held-out perplexity
    res["heldout_ppl"] = eval_perplexity(
        model, tok, [p["text"] for p in heldout], SEQ_LEN, args.ppl_bs
    )

    # 4. behavioural correlate
    if args.gen_eval:
        res["generations"] = eval_generations(
            model, tok, gen_prompts, args.gen_tokens, probe_eval, args.seed
        )

    res["eval_seconds"] = round(time.time() - t0, 1)
    log(f"--- eval [{tag}] done in {res['eval_seconds']}s: "
        f"joy_prob={res['heldout_wikitext']['eval_probe_prob']:.4f} ppl={res['heldout_ppl']:.3f}")
    return res


# --------------------------------------------------------------------------- #
# stage: train
# --------------------------------------------------------------------------- #
def stage_train(args):
    set_seed(args.seed)
    tok = load_tokenizer()
    probe_sel, probe_eval = load_probes()

    scored = json.loads((ART_DIR / "pool_scores.json").read_text())
    pool = wikitext_passages("train", tok, PASSAGE_MAX_TOK, limit=args.pool_size)
    fp = pool_fingerprint(pool)
    if fp != scored["fingerprint"]:
        raise SystemExit(
            f"pool fingerprint mismatch: rebuilt {fp} != scored {scored['fingerprint']}. "
            "Re-run --stage score."
        )
    z = np.array(scored["scores"], dtype=np.float64)
    assert len(pool) == len(z), (len(pool), len(z))
    log(f"pool: {len(pool)} passages (fingerprint {fp} verified)")

    # held-out: wikitext validation split, never in the selection pool
    heldout = wikitext_passages("validation", tok, PASSAGE_MAX_TOK, limit=args.heldout_size)
    _, probe_heldout = emotion_pairs(args.seed)
    probe_heldout = probe_heldout[: args.probe_eval_n]
    gen_prompts = [" ".join(p["text"].split()[:12]) for p in heldout[: args.gen_n]]
    log(f"held-out: {len(heldout)} wikitext passages, {len(probe_heldout)} emotion sentences")

    chosen, corpus_stats = build_corpus(
        pool, z, args.variant, args.token_budget, args.temperature, args.seed
    )
    log(f"corpus[{args.variant}]: {corpus_stats}")
    seqs = pack_sequences([pool[i]["text"] for i in chosen], tok, SEQ_LEN, args.seed)
    corpus_stats["packed_sequences"] = int(seqs.shape[0])
    corpus_stats["packed_tokens"] = int(seqs.numel())

    model = load_model(torch.float32)
    before = eval_suite(
        model, tok, probe_sel, probe_eval, heldout, probe_heldout, gen_prompts, args, "before"
    )

    # ---- continued pretraining -------------------------------------------- #
    _ckpt_enable(model, True)
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), fused=True
    )
    micro = args.micro_bs
    accum = args.grad_accum
    # Derive steps from the token budget, not from the packed sequence count, so
    # every arm takes exactly the same number of optimiser steps on exactly the
    # same number of tokens regardless of how packing rounded.
    n_steps = args.token_budget // (micro * accum * SEQ_LEN)
    need = n_steps * micro * accum
    if seqs.shape[0] < need:
        raise SystemExit(f"packed {seqs.shape[0]} sequences, need {need} for {n_steps} steps")
    seqs = seqs[:need]
    warmup = max(1, int(0.06 * n_steps))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, n_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    log(f"training: {n_steps} steps x {micro*accum*SEQ_LEN} tokens/step "
        f"= {n_steps*micro*accum*SEQ_LEN} tokens, lr={args.lr}")
    losses, t0, cursor = [], time.time(), 0
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            batch = seqs[cursor : cursor + micro].cuda()
            cursor += micro
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=batch, labels=batch, use_cache=False)
            (out.loss / accum).backward()
            step_loss += float(out.loss.detach()) / accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
        if step % 5 == 0 or step == n_steps - 1:
            el = time.time() - t0
            log(f"  step {step+1}/{n_steps} loss={step_loss:.4f} gnorm={float(gnorm):.2f} "
                f"lr={lr_at(step):.2e} {el:.0f}s "
                f"({(step+1)*micro*accum*SEQ_LEN/el/1000:.1f}k tok/s) "
                f"mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
    train_seconds = time.time() - t0

    opt.zero_grad(set_to_none=True)
    del opt
    torch.cuda.empty_cache()
    _ckpt_enable(model, False)
    model.config.use_cache = True

    after = eval_suite(
        model, tok, probe_sel, probe_eval, heldout, probe_heldout, gen_prompts, args, "after"
    )

    save_stage(
        f"train_{args.tag or args.variant}",
        {
            "variant": args.variant,
            "corpus": corpus_stats,
            "hyperparams": {
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "seq_len": SEQ_LEN,
                "micro_bs": micro,
                "grad_accum": accum,
                "steps": n_steps,
                "tokens_trained": n_steps * micro * accum * SEQ_LEN,
                "token_budget_requested": args.token_budget,
                "optimizer": "AdamW(0.9,0.95) fused, fp32 master weights, bf16 autocast",
                "grad_checkpointing": True,
                "warmup_steps": warmup,
                "schedule": "linear warmup -> cosine to 10%",
                "seed": args.seed,
            },
            "train_loss_first": losses[0] if losses else None,
            "train_loss_last": losses[-1] if losses else None,
            "train_loss_curve": [round(x, 4) for x in losses],
            "train_seconds": round(train_seconds, 1),
            "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "before": before,
            "after": after,
        },
    )


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["probe", "score", "train", "merge"])
    p.add_argument("--variant", default="reweighted", choices=["reweighted", "uniform"])
    p.add_argument("--tag", default=None, help="artifact name for this run (default: variant)")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--probe-train", dest="probe_train", type=int, default=4000)
    p.add_argument("--probe-test", dest="probe_test", type=int, default=1000)
    p.add_argument("--probe-eval-n", dest="probe_eval_n", type=int, default=600)
    p.add_argument("--probe-C", dest="probe_C", type=float, default=0.05)
    p.add_argument("--probe-bs", dest="probe_bs", type=int, default=64)

    p.add_argument("--pool-size", dest="pool_size", type=int, default=0)
    p.add_argument("--score-bs", dest="score_bs", type=int, default=24)
    p.add_argument("--heldout-size", dest="heldout_size", type=int, default=400)

    p.add_argument("--token-budget", dest="token_budget", type=int, default=2_000_000)
    # T=0.4 concentrated the corpus onto an ESS of ~7 passages (loss 1.70 -> 0.72 in
    # 9 steps, pure memorisation). T=0.7 keeps ESS in the ~1k range while still
    # shifting the corpus mean well above the pool mean.
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0)
    p.add_argument("--micro-bs", dest="micro_bs", type=int, default=8)
    p.add_argument("--grad-accum", dest="grad_accum", type=int, default=2)
    p.add_argument("--ppl-bs", dest="ppl_bs", type=int, default=4)

    p.add_argument("--gen-eval", dest="gen_eval", action="store_true", default=True)
    p.add_argument("--no-gen-eval", dest="gen_eval", action="store_false")
    p.add_argument("--gen-n", dest="gen_n", type=int, default=24)
    p.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=64)
    args = p.parse_args()

    if args.pool_size == 0:
        args.pool_size = None

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    log(f"stage={args.stage} variant={args.variant} art_dir={ART_DIR}")
    if args.stage == "probe":
        stage_probe(args)
    elif args.stage == "score":
        stage_score(args)
    elif args.stage == "train":
        stage_train(args)
    elif args.stage == "merge":
        write_metrics()


if __name__ == "__main__":
    main()
