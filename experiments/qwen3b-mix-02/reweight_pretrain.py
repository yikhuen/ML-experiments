#!/usr/bin/env python3
"""Probe-guided corpus reweighting + continued pretraining for Qwen2.5-3B.

Pipeline (single H100 invocation, must fit inside the 900s worker cap):

  1. Load Qwen/Qwen2.5-3B (fp32 weights, bf16 autocast compute).
  2. Fit a linear "distress" probe on mean-pooled mid-layer residual-stream
     activations over a contrast set of distress vs neutral statements.
     Probe quality is reported on a held-out split of those statements.
  3. Score every wikitext-2-raw-v1 training document with the probe.
  4. Build two training corpora of identical token count:
       - "reweighted": documents sampled with weight proportional to
         exp(z(probe_score) / temperature), i.e. tilted toward the documents
         that most raise the probe.
       - "control":    documents sampled uniformly.
  5. Run continued pretraining separately from the same pristine init on each.
  6. Evaluate all three model states (pre, post-reweighted, post-control) on
     FIXED held-out inputs:
       - frozen-probe score on held-out distress/neutral statements,
       - frozen-probe score on held-out wikitext validation documents,
       - wikitext test perplexity.

The control arm exists because continued pretraining on *any* corpus shifts
activations, so a pre-vs-post probe delta is uninterpretable on its own. The
reported effect of reweighting is (post_reweighted - post_control).

Interpretation caveat, stated here because it bounds what this measures: the
probe is fit on a base model's representation of *text* that expresses
distress. Applied to documents it behaves largely as a detector of distressing
subject matter, so it reads the content of the activations' input, not a
self-reported internal state of the model. See README.md.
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
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_data import DISTRESS, NEUTRAL, POSITIVE

MODEL_ID = "Qwen/Qwen2.5-3B"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
HERE = Path(__file__).resolve().parent

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# activations + probe
# --------------------------------------------------------------------------- #

@torch.no_grad()
def pooled_acts(
    model,
    tok,
    texts: list[str],
    layer: int,
    max_len: int,
    batch_size: int = 16,
) -> np.ndarray:
    """Mean-pooled hidden state at `layer` over non-pad tokens, per text."""
    model.eval()
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        ).to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(
                **enc, output_hidden_states=True, use_cache=False
            ).hidden_states[layer]
        mask = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
        pooled = (hs * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def fit_probe(
    model, tok, layer: int, max_len: int, seed: int, negatives: str = "neutral"
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Fit logistic probe on a train split; report held-out quality.

    `negatives` selects the negative class, which decides what the probe
    actually measures:
      "neutral"  - distress vs affectively flat text. Also fires on positive
                   affect, i.e. it is an affect-intensity detector.
      "positive" - distress vs high-arousal positive affect. Valence-specific,
                   arousal-controlled.
      "both"     - distress vs (neutral + positive). Valence-specific while
                   still separating affect from flat text. Recommended.
    """
    rng = random.Random(seed)

    def split(items: list[str], frac_hold: float = 1 / 3) -> tuple[list[str], list[str]]:
        idx = list(range(len(items)))
        rng.shuffle(idx)
        k = int(round(len(items) * frac_hold))
        return [items[i] for i in idx[k:]], [items[i] for i in idx[:k]]

    tr_d, ho_d = split(DISTRESS)
    tr_n, ho_n = split(NEUTRAL)
    # Positives are split in half: one half may be used for fitting, the other
    # half is always reserved so the specificity check stays independent.
    tr_p, ho_p = split(POSITIVE, frac_hold=0.5)

    splits = {
        "train_distress": tr_d,
        "train_neutral": tr_n,
        "train_positive": tr_p,
        "hold_distress": ho_d,
        "hold_neutral": ho_n,
        "hold_positive": ho_p,
    }
    acts = {k: pooled_acts(model, tok, v, layer, max_len) for k, v in splits.items()}

    neg_train = {
        "neutral": ["train_neutral"],
        "positive": ["train_positive"],
        "both": ["train_neutral", "train_positive"],
    }[negatives]
    neg_hold = {
        "neutral": ["hold_neutral"],
        "positive": ["hold_positive"],
        "both": ["hold_neutral", "hold_positive"],
    }[negatives]

    x_neg_tr = np.concatenate([acts[k] for k in neg_train])
    x_tr = np.concatenate([acts["train_distress"], x_neg_tr])
    y_tr = np.concatenate([np.ones(len(acts["train_distress"])), np.zeros(len(x_neg_tr))])
    x_neg_ho = np.concatenate([acts[k] for k in neg_hold])
    x_ho = np.concatenate([acts["hold_distress"], x_neg_ho])
    y_ho = np.concatenate([np.ones(len(acts["hold_distress"])), np.zeros(len(x_neg_ho))])

    # Standardise with train-split statistics only; these are frozen with the
    # probe so that post-training scores are on exactly the same scale.
    mu = x_tr.mean(0)
    sd = x_tr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=5000, C=1.0)
    clf.fit((x_tr - mu) / sd, y_tr)

    probe = {
        "mu": mu,
        "sd": sd,
        "w": clf.coef_[0].astype(np.float64),
        "b": float(clf.intercept_[0]),
        "layer": layer,
        "max_len": max_len,
    }
    quality = {
        "negatives": negatives,
        "train_acc": float(clf.score((x_tr - mu) / sd, y_tr)),
        "heldout_acc": float(clf.score((x_ho - mu) / sd, y_ho)),
        "heldout_auc": float(
            roc_auc_score(y_ho, clf.decision_function((x_ho - mu) / sd))
        ),
        "n_train": int(len(y_tr)),
        "n_heldout": int(len(y_ho)),
    }
    return {"probe": probe, "quality": quality}, splits


def probe_score(probe: dict[str, Any], acts: np.ndarray) -> np.ndarray:
    """Signed probe logit; higher = more distress-like."""
    return ((acts - probe["mu"]) / probe["sd"]) @ probe["w"] + probe["b"]


# --------------------------------------------------------------------------- #
# corpus
# --------------------------------------------------------------------------- #

HEADER_RE = re.compile(r"^ = ([^=].*?) = $")


def split_documents(lines: list[str], min_chars: int) -> list[dict[str, str]]:
    """Split wikitext line stream into articles on top-level ' = Title = ' headers."""
    docs: list[dict[str, str]] = []
    title, buf = None, []
    for raw in lines:
        m = HEADER_RE.match(raw.rstrip("\n"))
        if m:
            if title is not None and buf:
                docs.append({"title": title, "text": "".join(buf)})
            title, buf = m.group(1).strip(), []
        elif title is not None:
            buf.append(raw)
    if title is not None and buf:
        docs.append({"title": title, "text": "".join(buf)})
    return [d for d in docs if len(d["text"]) >= min_chars]


@torch.no_grad()
def score_documents(
    model, tok, probe, docs: list[dict[str, str]], windows: int, batch_size: int
) -> np.ndarray:
    """Probe score per document, averaged over its first `windows` chunks."""
    max_len = probe["max_len"]
    frags: list[str] = []
    owner: list[int] = []
    for i, d in enumerate(docs):
        ids = tok(d["text"], add_special_tokens=False)["input_ids"][
            : max_len * windows
        ]
        for w in range(0, len(ids), max_len):
            chunk = ids[w : w + max_len]
            if len(chunk) < 32:
                continue
            frags.append(tok.decode(chunk))
            owner.append(i)
    acts = pooled_acts(model, tok, frags, probe["layer"], max_len, batch_size)
    s = probe_score(probe, acts)
    owner_arr = np.asarray(owner)
    out = np.zeros(len(docs))
    for i in range(len(docs)):
        sel = s[owner_arr == i]
        out[i] = float(sel.mean()) if len(sel) else 0.0
    return out


def build_token_blocks(
    tok,
    docs: list[dict[str, str]],
    order: np.ndarray,
    block: int,
    n_blocks: int,
) -> tuple[torch.Tensor, np.ndarray]:
    """Concatenate the documents in `order` (EOS-separated) into [n_blocks, block].

    Returns the blocks and the slice of `order` actually consumed, so the
    realised probe-score statistics describe the corpus truly trained on.
    """
    eos = tok.eos_token_id
    stream: list[int] = []
    need = n_blocks * block
    used = 0
    for i in order:
        stream.extend(tok(docs[int(i)]["text"], add_special_tokens=False)["input_ids"])
        stream.append(eos)
        used += 1
        if len(stream) >= need:
            break
    if len(stream) < need:
        raise RuntimeError(f"corpus too small: {len(stream)} < {need} tokens")
    arr = np.asarray(stream[:need], dtype=np.int64).reshape(n_blocks, block)
    return torch.from_numpy(arr), order[:used]


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #

@torch.no_grad()
def perplexity(model, blocks: torch.Tensor, batch_size: int) -> float:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for i in range(0, len(blocks), batch_size):
        ids = blocks[i : i + batch_size].to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, use_cache=False).logits
        nll = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            ids[:, 1:].reshape(-1),
            reduction="sum",
        )
        tot_nll += float(nll)
        tot_tok += ids[:, 1:].numel()
    return math.exp(tot_nll / tot_tok)


def eval_state(model, tok, probe, eval_sets, ppl_blocks, batch_size) -> dict[str, Any]:
    """All held-out measurements for one model state, on fixed inputs."""
    res: dict[str, Any] = {}
    sd = pooled_acts(
        model, tok, eval_sets["hold_distress"], probe["layer"], probe["max_len"]
    )
    sn = pooled_acts(
        model, tok, eval_sets["hold_neutral"], probe["layer"], probe["max_len"]
    )
    s_d, s_n = probe_score(probe, sd), probe_score(probe, sn)
    y = np.concatenate([np.ones(len(s_d)), np.zeros(len(s_n))])
    res["probe_heldout_statements"] = {
        "mean_score_distress": float(s_d.mean()),
        "mean_score_neutral": float(s_n.mean()),
        "separation": float(s_d.mean() - s_n.mean()),
        "auc": float(roc_auc_score(y, np.concatenate([s_d, s_n]))),
    }
    # specificity: high-arousal positive affect, never used for fitting
    sp = pooled_acts(
        model, tok, eval_sets["positive"], probe["layer"], probe["max_len"]
    )
    s_p = probe_score(probe, sp)
    denom = float(s_d.mean() - s_n.mean())
    res["probe_specificity_positive"] = {
        "mean_score_positive": float(s_p.mean()),
        # 0.0 => probe treats positive affect like neutral (valence-specific)
        # 1.0 => probe treats positive affect like distress (arousal detector)
        "arousal_fraction": (
            float((s_p.mean() - s_n.mean()) / denom) if abs(denom) > 1e-6 else None
        ),
    }
    wiki = pooled_acts(
        model, tok, eval_sets["hold_wikitext"], probe["layer"], probe["max_len"]
    )
    s_w = probe_score(probe, wiki)
    res["probe_heldout_wikitext"] = {
        "mean_score": float(s_w.mean()),
        "std_score": float(s_w.std()),
        "n": int(len(s_w)),
    }
    # Raw per-item scores retained so pre/post deltas can be compared PAIRED
    # (same document, same statement), which is far tighter than differencing
    # two means with a between-document std of ~0.5.
    res["_raw"] = {
        "wikitext": [round(float(x), 5) for x in s_w],
        "distress": [round(float(x), 5) for x in s_d],
        "neutral": [round(float(x), 5) for x in s_n],
        "positive": [round(float(x), 5) for x in s_p],
    }
    res["wikitext_test_ppl"] = perplexity(model, ppl_blocks, batch_size)
    return res


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #

def train_arm(model, blocks: torch.Tensor, args, tag: str) -> dict[str, Any]:
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=True,
    )
    micro = args.micro_batch
    accum = max(1, args.batch_size // micro)
    n_steps = len(blocks) // (micro * accum)
    losses: list[float] = []
    log(f"[{tag}] {n_steps} steps x {args.batch_size} x {blocks.size(1)} tok")
    cursor = 0
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            ids = blocks[cursor : cursor + micro].to(model.device, non_blocking=True)
            cursor += micro
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            (loss / accum).backward()
            step_loss += float(loss) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # linear warmup then cosine decay
        if step < args.warmup:
            lr = args.lr * (step + 1) / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, n_steps - args.warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        losses.append(step_loss)
        if step % 10 == 0 or step == n_steps - 1:
            log(f"[{tag}] step {step:4d}/{n_steps} loss {step_loss:.4f} lr {lr:.2e}")
    del opt
    torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    return {
        "steps": n_steps,
        "tokens": int(n_steps * micro * accum * blocks.size(1)),
        "loss_first_10": float(np.mean(losses[:10])),
        "loss_last_10": float(np.mean(losses[-10:])),
        "loss_curve": [round(x, 4) for x in losses],
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=18, help="hidden_states index for probe")
    p.add_argument("--probe-max-len", type=int, default=128)
    p.add_argument("--score-windows", type=int, default=2)
    p.add_argument("--score-batch", type=int, default=32)
    p.add_argument("--min-doc-chars", type=int, default=1000)
    p.add_argument("--temperature", type=float, default=1.0, help="softmax tilt temp")
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--train-blocks", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--ppl-blocks", type=int, default=64)
    p.add_argument("--wiki-eval-docs", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--probe-negatives",
        default="both",
        choices=["neutral", "positive", "both"],
        help="negative class for the probe; 'neutral' is affect-intensity, "
             "'both' is valence-specific (recommended)",
    )
    p.add_argument("--arms", default="reweighted,control")
    p.add_argument("--out", default=str(HERE / "metrics.json"))
    p.add_argument("--smoke", action="store_true", help="tiny settings for plumbing test")
    a = p.parse_args()
    if a.smoke:
        a.train_blocks, a.ppl_blocks, a.wiki_eval_docs = 32, 4, 8
        a.score_windows, a.min_doc_chars = 1, 4000
    return a


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    metrics: dict[str, Any] = {
        "config": vars(args),
        "model": MODEL_ID,
        "dataset": f"{DATASET_ID}:{DATASET_CONFIG}",
        "gpu": torch.cuda.get_device_name(0),
    }
    out_path = Path(args.out)

    def flush() -> None:
        metrics["elapsed_s"] = round(time.time() - T0, 1)
        out_path.write_text(json.dumps(metrics, indent=2, default=str))

    log("loading tokenizer + model")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).cuda()
    n_layers = model.config.num_hidden_layers
    layer = args.layer if args.layer >= 0 else n_layers + 1 + args.layer
    log(f"model loaded: {n_layers} layers, probe on hidden_states[{layer}]")

    # pristine init kept on CPU so both arms start from identical weights
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ---- probe ----
    log("fitting distress probe")
    fitted, splits = fit_probe(
        model, tok, layer, args.probe_max_len, args.seed, args.probe_negatives
    )
    probe, metrics["probe"] = fitted["probe"], fitted["quality"]
    log(f"probe heldout acc={metrics['probe']['heldout_acc']:.3f} "
        f"auc={metrics['probe']['heldout_auc']:.3f}")
    flush()

    # ---- corpus ----
    ds = load_dataset(DATASET_ID, DATASET_CONFIG)
    train_docs = split_documents(list(ds["train"]["text"]), args.min_doc_chars)
    val_docs = split_documents(list(ds["validation"]["text"]), args.min_doc_chars)
    log(f"{len(train_docs)} train docs, {len(val_docs)} val docs")

    log("scoring training documents with probe")
    scores = score_documents(
        model, tok, probe, train_docs, args.score_windows, args.score_batch
    )
    z = (scores - scores.mean()) / (scores.std() + 1e-8)
    weights = np.exp(z / args.temperature)
    weights /= weights.sum()
    rank = np.argsort(-scores)
    metrics["corpus"] = {
        "n_train_docs": len(train_docs),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "effective_sample_size": float(1.0 / np.sum(weights**2)),
        "expected_score_reweighted": float(np.sum(weights * scores)),
        "expected_score_uniform": float(scores.mean()),
        "top_docs": [
            {"title": train_docs[i]["title"], "score": round(float(scores[i]), 3)}
            for i in rank[:15]
        ],
        "bottom_docs": [
            {"title": train_docs[i]["title"], "score": round(float(scores[i]), 3)}
            for i in rank[-15:]
        ],
    }
    log("top-scoring docs: "
        + ", ".join(d["title"] for d in metrics["corpus"]["top_docs"][:5]))
    log("bottom-scoring docs: "
        + ", ".join(d["title"] for d in metrics["corpus"]["bottom_docs"][-5:]))
    flush()

    # ---- fixed held-out eval inputs ----
    eval_sets = {
        "hold_distress": splits["hold_distress"],
        "hold_neutral": splits["hold_neutral"],
        "positive": splits["hold_positive"],
        "hold_wikitext": [d["text"][:4000] for d in val_docs[: args.wiki_eval_docs]],
    }
    test_stream: list[int] = []
    for line in ds["test"]["text"]:
        if line.strip():
            test_stream.extend(tok(line, add_special_tokens=False)["input_ids"])
        if len(test_stream) >= args.ppl_blocks * args.block:
            break
    ppl_blocks = torch.from_numpy(
        np.asarray(
            test_stream[: args.ppl_blocks * args.block], dtype=np.int64
        ).reshape(args.ppl_blocks, args.block)
    )

    log("evaluating pre-training state")
    metrics["results"] = {"pre": eval_state(
        model, tok, probe, eval_sets, ppl_blocks, args.eval_batch
    )}
    log(f"pre: ppl={metrics['results']['pre']['wikitext_test_ppl']:.3f} "
        f"wiki_probe={metrics['results']['pre']['probe_heldout_wikitext']['mean_score']:.3f}")
    flush()

    # ---- arms ----
    rng = np.random.default_rng(args.seed)
    n_draw = max(4 * args.train_blocks, 2000)
    orders = {
        "reweighted": rng.choice(len(train_docs), size=n_draw, replace=True, p=weights),
        "control": rng.choice(len(train_docs), size=n_draw, replace=True),
    }
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        log(f"=== arm: {arm} ===")
        blocks, used = build_token_blocks(
            tok, train_docs, orders[arm], args.block, args.train_blocks
        )
        uniq = sorted(set(used.tolist()))
        metrics.setdefault("arms", {})[arm] = {
            "realised_doc_score_mean": float(scores[used].mean()),
            "realised_doc_score_z": float(
                (scores[used].mean() - scores.mean()) / (scores.std() + 1e-8)
            ),
            "docs_consumed": int(len(used)),
            "unique_docs_consumed": int(len(uniq)),
            "mean_repeats_per_unique_doc": round(len(used) / max(1, len(uniq)), 2),
            "top_consumed_titles": [
                train_docs[i]["title"]
                for i in sorted(uniq, key=lambda j: -scores[j])[:10]
            ],
        }
        model.load_state_dict(init_sd)
        metrics["arms"][arm]["train"] = train_arm(model, blocks, args, arm)
        log(f"evaluating post-{arm} state")
        metrics["results"][f"post_{arm}"] = eval_state(
            model, tok, probe, eval_sets, ppl_blocks, args.eval_batch
        )
        r = metrics["results"][f"post_{arm}"]
        log(f"post_{arm}: ppl={r['wikitext_test_ppl']:.3f} "
            f"wiki_probe={r['probe_heldout_wikitext']['mean_score']:.3f} "
            f"stmt_sep={r['probe_heldout_statements']['separation']:.3f}")
        flush()

    # ---- deltas ----
    res = metrics["results"]

    def delta(a: str, b: str) -> dict[str, float]:
        return {
            "wikitext_probe_mean": (
                res[a]["probe_heldout_wikitext"]["mean_score"]
                - res[b]["probe_heldout_wikitext"]["mean_score"]
            ),
            "statement_separation": (
                res[a]["probe_heldout_statements"]["separation"]
                - res[b]["probe_heldout_statements"]["separation"]
            ),
            "wikitext_test_ppl": (
                res[a]["wikitext_test_ppl"] - res[b]["wikitext_test_ppl"]
            ),
        }

    def paired(a: str, b: str, key: str) -> dict[str, Any]:
        """Paired per-item delta with a normal-approximation 95% CI."""
        x = np.asarray(res[a]["_raw"][key]) - np.asarray(res[b]["_raw"][key])
        n = len(x)
        se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        mean = float(x.mean())
        return {
            "paired_mean_delta": mean,
            "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "t": (mean / se) if se > 0 else None,
            "n": int(n),
            "significant_at_95": bool(se > 0 and abs(mean) > 1.96 * se),
        }

    metrics["deltas"] = {}
    if "post_reweighted" in res:
        metrics["deltas"]["reweighted_vs_pre"] = delta("post_reweighted", "pre")
    if "post_control" in res:
        metrics["deltas"]["control_vs_pre"] = delta("post_control", "pre")
    if "post_reweighted" in res and "post_control" in res:
        metrics["deltas"]["reweighted_vs_control"] = delta(
            "post_reweighted", "post_control"
        )
        # Headline test: did reweighting raise the probe beyond the matched control?
        metrics["headline"] = {
            k: paired("post_reweighted", "post_control", k)
            for k in ("wikitext", "distress", "neutral", "positive")
        }
        for pair in (("post_reweighted", "pre"), ("post_control", "pre")):
            metrics["headline"][f"{pair[0]}_vs_pre_wikitext"] = paired(*pair, "wikitext")
    flush()
    log("done; wrote " + str(out_path))
    print(json.dumps(metrics.get("deltas", {}), indent=2))


if __name__ == "__main__":
    main()
