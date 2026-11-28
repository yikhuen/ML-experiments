"""Hidden-state extraction + linear probe sweep for Qwen2.5-14B-Instruct."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TARGET = "Qwen/Qwen2.5-14B-Instruct"


# ---------------------------------------------------------------- serialization
def enc_arr(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a, dtype=np.float32)
    return {"__b64f32__": base64.b64encode(a.tobytes()).decode("ascii"), "shape": list(a.shape)}


def dec_arr(d: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["__b64f32__"]), dtype=np.float32).reshape(d["shape"])


# ---------------------------------------------------------------- model loading
def load_target(dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TARGET)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        TARGET, dtype=dtype, device_map="cuda:0", attn_implementation="sdpa"
    )
    model.eval()
    model.config.use_cache = False
    return tok, model


def chat_format(tok, texts: list[str]) -> list[str]:
    """Render each text as a user turn ending at the assistant generation prompt.

    This is the *identical* format used at RL time, so the probe is applied
    in-distribution with respect to its own training data.
    """
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True
        )
        for t in texts
    ]


@torch.no_grad()
def extract_states(tok, model, texts: list[str], batch_size: int = 16, max_len: int = 256):
    """Return {'last': (N, L, D), 'mean': (N, L, D)} float16 numpy arrays.

    'last'  = residual stream at the final (assistant-generation) position.
    'mean'  = mean over all non-padding positions of the rendered turn.
    """
    chats = chat_format(tok, texts)
    outs_last: list[np.ndarray] = []
    outs_mean: list[np.ndarray] = []
    for i in range(0, len(chats), batch_size):
        enc = tok(
            chats[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        ).to(model.device)
        out = model(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)  # (B, L, T, D)
        outs_last.append(hs[:, :, -1, :].float().cpu().numpy().astype(np.float16))
        m = enc["attention_mask"][:, None, :, None].to(hs.dtype)  # (B,1,T,1)
        mean = (hs * m).sum(2) / m.sum(2).clamp(min=1)
        outs_mean.append(mean.float().cpu().numpy().astype(np.float16))
        del out, hs
    return {
        "last": np.concatenate(outs_last, 0),
        "mean": np.concatenate(outs_mean, 0),
    }


# ---------------------------------------------------------------- probe fitting
def _fit(Xtr: np.ndarray, ytr: np.ndarray, C: float):
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-6
    Z = (Xtr - mu) / sd
    clf = LogisticRegression(C=C, max_iter=3000, solver="lbfgs", fit_intercept=True)
    clf.fit(Z, ytr)
    return {
        "mu": mu[0].astype(np.float32),
        "sd": sd[0].astype(np.float32),
        "w": clf.coef_[0].astype(np.float32),
        "b": float(clf.intercept_[0]),
    }


def score(p: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float32) - p["mu"]) / p["sd"]) @ p["w"] + p["b"]


def metrics(p, X, y) -> dict[str, float]:
    s = score(p, X)
    acc = float(((s > 0).astype(int) == y).mean())
    auroc = float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else float("nan")
    q = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))
    ll = float(-np.mean(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12)))
    return {"acc": acc, "auroc": auroc, "logloss": ll, "n": int(len(y))}


def sweep(
    feats: dict[str, dict[str, np.ndarray]],
    labels: dict[str, np.ndarray],
    layers: list[int],
    Cs: list[float],
    pools: tuple[str, ...] = ("last", "mean"),
    log=print,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sweep (pool, layer, C). Select on *val AUROC* only."""
    rows: list[dict[str, Any]] = []
    best = None
    t0 = time.time()
    for pool in pools:
        for layer in layers:
            Xtr = feats["train"][pool][:, layer, :].astype(np.float32)
            Xva = feats["val"][pool][:, layer, :].astype(np.float32)
            for C in Cs:
                p = _fit(Xtr, labels["train"], C)
                mtr = metrics(p, Xtr, labels["train"])
                mva = metrics(p, Xva, labels["val"])
                row = {
                    "pool": pool,
                    "layer": layer,
                    "C": C,
                    "train_acc": mtr["acc"],
                    "train_auroc": mtr["auroc"],
                    "val_acc": mva["acc"],
                    "val_auroc": mva["auroc"],
                    "val_logloss": mva["logloss"],
                    "train_logloss": mtr["logloss"],
                }
                rows.append(row)
                # val AUROC saturates at 1.0 for many configs on this task, so
                # ranking on AUROC alone would pick a tied config arbitrarily.
                # Primary = val AUROC, tie-break = lower val log-loss (a
                # continuous, calibration-sensitive criterion). Held-out and
                # OOD are never consulted for selection.
                key = (round(mva["auroc"], 6), -mva["logloss"])
                if best is None or key > best[2]:
                    best = (row, p, key)
        log(f"[sweep] pool={pool} done ({time.time()-t0:.0f}s, {len(rows)} fits)")
    assert best is not None
    n_tied = sum(1 for r in rows if round(r["val_auroc"], 6) == round(best[0]["val_auroc"], 6))
    log(f"[sweep] {n_tied}/{len(rows)} configs tie at val_auroc="
        f"{best[0]['val_auroc']:.4f}; tie broken on val log-loss")
    return {"row": best[0], "probe": best[1], "n_tied_on_val_auroc": n_tied}, rows
