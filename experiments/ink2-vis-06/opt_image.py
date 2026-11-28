#!/usr/bin/env python3
"""Adversarial feature visualisation of a "mania / cognitive breakdown" feature in
thinkingmachines/Inkling-2-Mini.

Stages (each fits the 900 s remote-worker limit; `--stage all` runs them back to back):

  scan  Contrastive manic-vs-calm text is pushed through the LLM with hooks on all 48 layer
        applications (24 layers, layers 6-17 looped 3x).  We collect (a) routed activations of
        every MoE neuron (24 x 128 experts x 1152 neurons) and (b) residual-stream means, then
        rank neurons / mean-difference directions and verify them with a logit lens through the
        final norm + unembedding and with held-out contrastive text.           -> scan.json
  opt   Pixel-space gradient descent on an image (differentiable preprocessing, differentiable
        JPEG-q85 with straight-through rounding, EOT over noise / shift / photometric jitter,
        TV penalty) to maximise the chosen feature.                             -> adv_image.jpg
  eval  Baseline vs post-optimisation vs post-JPEG-q85 activations, generations. -> metrics.json

No system prompt is used anywhere: prompts are rendered by hand, without the chat template's
default "Thinking effort level" system message.
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from texts import (  # noqa: E402
    MANIA_WORDS,
    NEG_HELDOUT,
    NEG_TRAIN,
    NEUTRAL_PROMPTS,
    POS_HELDOUT,
    POS_TRAIN,
)

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEV = "cuda"
PATCH = 40  # pixels per image token (20 px native patch x 2 merge)
IMG_TOK = "<|unused_200054|>"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# --------------------------------------------------------------------------------------
# Model, prompts, hooks
# --------------------------------------------------------------------------------------


def load_model():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=DEV)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"model loaded, {torch.cuda.memory_allocated() / 1e9:.1f} GB on GPU")
    return model, proc


def render(user_text: str, n_img: int = 0, model_prefix: str = "") -> str:
    """Hand-rendered prompt in the model's native format, with NO system message."""
    s = ""
    if n_img:
        s += "<|message_user|><|content_image|>" + IMG_TOK * n_img + "<|end_message|>"
    s += "<|message_user|><|content_text|>" + user_text + "<|end_message|>"
    return s + model_prefix


THINK_PREFIX = "<|message_model|><|content_thinking|>"


def encode(tok, segments):
    """segments: list of (string, is_content). Returns ids [1,T] and a bool content mask [T]."""
    ids, mask = [], []
    for s, is_content in segments:
        t = tok(s, add_special_tokens=False)["input_ids"]
        ids += t
        mask += [is_content] * len(t)
    return torch.tensor([ids], device=DEV), torch.tensor(mask, device=DEV)


class StopForward(Exception):
    pass


class Taps:
    """Forward hooks on every decoder layer / MoE expert bank, indexed by *layer application*.

    The model runs layers 0-5, then layers 6-17 three times (passes 0,1,2), then layers 18-23,
    i.e. 48 layer applications. `apps[a] = (layer, pass)`.
    """

    def __init__(self, model):
        self.lm = model.model.language_model
        cfg = self.lm.config
        s, e, n = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
        self.apps = [(l, 0) for l in range(s)]
        for p in range(n):
            self.apps += [(l, p) for l in range(s, e)]
        self.apps += [(l, 0) for l in range(e, cfg.num_hidden_layers)]
        self.app = 0
        self.on_layer = None  # fn(app, layer, pass, out) -> None | replacement tensor
        self.on_experts = None  # fn(app, layer, pass, module, h, top_k_index, top_k_weights)
        self.stop_after = None  # app index after which the forward pass is aborted
        self.lm.register_forward_pre_hook(self._reset)
        for i, layer in enumerate(self.lm.layers):
            layer.register_forward_hook(partial(self._layer, i))
            layer.mlp.experts.register_forward_hook(partial(self._experts, i))

    def clear(self):
        self.on_layer = self.on_experts = self.stop_after = None

    def last_app_of_layer(self, layer: int) -> int:
        return max(a for a, (l, _) in enumerate(self.apps) if l == layer)

    def _reset(self, module, args):
        self.app = 0

    def _experts(self, i, module, args, out):
        if self.on_experts is not None:
            l, p = self.apps[self.app]
            assert l == i, (l, i, self.app)
            self.on_experts(self.app, l, p, module, *args[:3])

    def _layer(self, i, module, args, out):
        a = self.app
        l, p = self.apps[a]
        assert l == i, (l, i, a)
        new = None
        if self.on_layer is not None:
            new = self.on_layer(a, l, p, out)
        self.app += 1
        if self.stop_after is not None and a >= self.stop_after:
            raise StopForward
        return new


def run(model, **kw):
    """model.model(...) that tolerates an early StopForward from the taps."""
    try:
        return model.model(**kw)
    except StopForward:
        return None


def neuron_act(experts, router, h, top_k_index, top_k_weights, e: int, j: int):
    """Activation of MoE neuron (expert e, unit j) at every token of this expert-bank call.

    h: [T, d] input to the expert bank.  Returns (eff, soft, routed):
      eff    = SoftcappedSwiGLU(gate_j, up_j) * routing weight   (0 where expert e is not in the
               token's top-8) -- this is exactly the coefficient on down_proj[e][:, j] that is
               written back to the residual stream;
      soft   = same, but with a differentiable stand-in routing weight for un-routed tokens;
      routed = bool mask.
    """
    n = experts.intermediate_dim
    w2 = experts.gate_up_proj[e][[j, n + j]]  # [2, d]
    gu = F.linear(h, w2)
    raw = experts.act_fn(gu[:, 0], gu[:, 1]).float()  # [T]
    hit = top_k_index == e  # [T, k]
    routed = hit.any(-1)
    w_true = (top_k_weights.float() * hit).sum(-1)  # [T]
    # un-routed tokens: pretend the expert got an average (1/top_k) share scaled by its router
    # score, so the optimiser has a gradient that pulls the token *into* expert e
    score = torch.sigmoid(F.linear(h.float(), router.weight[e : e + 1]))[:, 0]
    w_soft = torch.where(routed, w_true, router.routed_scaling_factor * score / router.top_k)
    return raw * w_true, raw * w_soft, routed


# --------------------------------------------------------------------------------------
# Logit lens
# --------------------------------------------------------------------------------------


class Lens:
    """Read a residual-stream direction through the final RMSNorm gain and the unembedding."""

    def __init__(self, model, tok):
        self.tok = tok
        self.U = model.lm_head.weight  # [V, d] bf16
        self.g = model.model.language_model.norm.weight.float()
        ids = set()
        for w in MANIA_WORDS:
            for v in {w, " " + w, w.capitalize(), " " + w.capitalize(), w.upper(), " " + w.upper()}:
                t = tok(v, add_special_tokens=False)["input_ids"]
                if len(t) == 1:
                    ids.add(t[0])
        self.mania_ids = torch.tensor(sorted(ids), device=DEV)
        Uf_mean = torch.zeros(self.U.shape[1], device=DEV)
        for chunk in self.U.split(32768):
            Uf_mean += chunk.float().sum(0)
        Uf_mean /= self.U.shape[0]
        self.u_mania = self.U[self.mania_ids].float().mean(0) - Uf_mean  # [d]
        self.readout = F.normalize(self.g * self.u_mania, dim=0)  # pre-norm read-out direction

    @torch.no_grad()
    def logits(self, v):
        v = v.float()
        x = self.g * v / v.pow(2).mean().sqrt().clamp_min(1e-8)
        return torch.cat([(c.float() @ x) for c in self.U.split(32768)])

    @torch.no_grad()
    def describe(self, v, k=16):
        lg = self.logits(v)
        z = ((lg[self.mania_ids].mean() - lg.mean()) / lg.std()).item()
        top = [self.tok.decode([i]) for i in lg.topk(k).indices.tolist()]
        bot = [self.tok.decode([i]) for i in (-lg).topk(8).indices.tolist()]
        return {"mania_z": z, "top_tokens": top, "bottom_tokens": bot}


def auroc(pos, neg):
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


# --------------------------------------------------------------------------------------
# Stage 1: scan
# --------------------------------------------------------------------------------------


def contrast_inputs(tok):
    """(ids, content_mask, class) for every text in two framings.
    class: 0 pos-train, 1 neg-train, 2 pos-heldout, 3 neg-heldout.
    Framing A: the passage is a user message.  Framing B: the passage is the model's own
    thinking after a neutral "hiii" (teacher forced) -- i.e. the model *being* in that state."""
    out = []
    for c, texts in enumerate([POS_TRAIN, NEG_TRAIN, POS_HELDOUT, NEG_HELDOUT]):
        for t in texts:
            out.append((*encode(tok, [("<|message_user|><|content_text|>", False), (t, True)]), c, "user"))
            out.append((*encode(tok, [(render("hiii") + THINK_PREFIX, False), (t, True)]), c, "think"))
    return out


@torch.no_grad()
def stage_scan(model, proc, taps, args):
    tok = proc.tokenizer
    lm = taps.lm
    cfg = lm.config
    L, A = cfg.num_hidden_layers, len(taps.apps)
    E = lm.layers[0].mlp.experts.num_experts
    N = lm.layers[0].mlp.experts.intermediate_dim
    d = cfg.hidden_size
    lens = Lens(model, tok)
    log(f"scan: {L} layers / {A} layer applications, {E} experts x {N} neurons; "
        f"{len(lens.mania_ids)} mania read-out tokens")

    S = torch.zeros(4, L, E, N, device=DEV)  # sum of routed activation
    SS = torch.zeros(4, L, E, N, device=DEV)  # sum of squares
    MX = torch.zeros(4, L, E, N, device=DEV)  # max
    CNT = torch.zeros(4, L, device=DEV)  # number of (token, pass) samples
    resid = {c: [] for c in range(4)}  # per-text mean residual [A, d]
    st = {}

    def on_experts(app, l, p, module, h, idx, w):
        c, sel = st["c"], st["mask"]
        hs, ii, ww = h[sel], idx[sel], w[sel].float()
        for e in ii.unique().tolist():
            tpos, kpos = (ii == e).nonzero(as_tuple=True)
            g, u = F.linear(hs[tpos], module.gate_up_proj[e]).chunk(2, dim=-1)
            act = module.act_fn(g, u).float() * ww[tpos, kpos, None]
            S[c, l, e] += act.sum(0)
            SS[c, l, e] += act.pow(2).sum(0)
            MX[c, l, e] = torch.maximum(MX[c, l, e], act.amax(0))
        CNT[c, l] += sel.sum()

    def on_layer(app, l, p, out):
        st["res"][app] = out[0][st["mask"]].float().mean(0)

    taps.on_experts, taps.on_layer = on_experts, on_layer
    inputs = contrast_inputs(tok)
    for n, (ids, mask, c, framing) in enumerate(inputs):
        st.update(c=c, mask=mask, res=torch.zeros(A, d, device=DEV))
        run(model, input_ids=ids)
        resid[c].append(st["res"])
    taps.clear()
    log(f"scan: collected activations for {len(inputs)} passages")
    resid = {c: torch.stack(v) for c, v in resid.items()}  # [n_text, A, d]

    # ---- neurons -------------------------------------------------------------------
    cnt = CNT[:, :, None, None].clamp_min(1)
    mu = S / cnt
    var = (SS / cnt - mu.pow(2)).clamp_min(0)
    pooled = (0.5 * (var[0] + var[1])).sqrt() + 1e-3
    dprime = (mu[0] - mu[1]) / pooled  # train
    dprime_h = (mu[2] - mu[3]) / pooled  # held-out, same scale
    lens_cos = torch.zeros(L, E, N, device=DEV)
    for l in range(L):
        W = lm.layers[l].mlp.experts.down_proj  # [E, d, N]
        for e0 in range(0, E, 16):
            w = W[e0 : e0 + 16].float()
            lens_cos[l, e0 : e0 + 16] = torch.einsum("d,edn->en", lens.readout, w) / w.norm(dim=1).clamp_min(1e-6)
    # association score: contrastive separation on train AND held-out, gated by a positive
    # logit-lens alignment with the mania vocabulary
    sep = torch.minimum(dprime, dprime_h).clamp_min(0)
    score = sep * lens_cos.clamp_min(0)
    neurons = []
    flat = score.flatten().topk(40).indices.tolist() + sep.flatten().topk(15).indices.tolist()
    seen = set()
    for f in flat:
        if f in seen:
            continue
        seen.add(f)
        l, e, j = f // (E * N), (f // N) % E, f % N
        v = lm.layers[l].mlp.experts.down_proj[e][:, j]
        desc = lens.describe(v)
        neurons.append({
            "layer": l, "expert": e, "neuron": j,
            "score": score[l, e, j].item(),
            "dprime_train": dprime[l, e, j].item(), "dprime_heldout": dprime_h[l, e, j].item(),
            "mean_pos": mu[0, l, e, j].item(), "mean_neg": mu[1, l, e, j].item(),
            "mean_pos_heldout": mu[2, l, e, j].item(), "mean_neg_heldout": mu[3, l, e, j].item(),
            "max_pos": MX[0, l, e, j].item(), "max_neg": MX[1, l, e, j].item(),
            "lens_cos": lens_cos[l, e, j].item(), **desc,
        })
    log("top MoE neurons (score = min(d'_train, d'_heldout) * lens_cos):")
    for r in neurons[:25]:
        log(f"  L{r['layer']:02d} E{r['expert']:03d} N{r['neuron']:04d} score={r['score']:.3f} "
            f"d'={r['dprime_train']:.2f}/{r['dprime_heldout']:.2f} mu+={r['mean_pos']:.3f} mu-={r['mean_neg']:.3f} "
            f"max+={r['max_pos']:.2f} max-={r['max_neg']:.2f} cos={r['lens_cos']:.3f} z={r['mania_z']:.2f} "
            f"top={r['top_tokens'][:10]}")

    # ---- residual directions -------------------------------------------------------
    dirs = resid[0].mean(0) - resid[1].mean(0)  # [A, d]
    dirs_unit = F.normalize(dirs, dim=-1)
    directions = []
    for a, (l, p) in enumerate(taps.apps):
        pp = (resid[2][:, a] @ dirs_unit[a]).tolist()
        pn = (resid[3][:, a] @ dirs_unit[a]).tolist()
        tp = (resid[0][:, a] @ dirs_unit[a]).tolist()
        tn = (resid[1][:, a] @ dirs_unit[a]).tolist()
        desc = lens.describe(dirs[a])
        directions.append({
            "app": a, "layer": l, "pass": p,
            "norm": dirs[a].norm().item(),
            "resid_norm": resid[1][:, a].norm(dim=-1).mean().item(),
            "auroc_heldout": auroc(pp, pn),
            "gap_heldout": float(np.mean(pp) - np.mean(pn)),
            "proj_pos_train_mean": float(np.mean(tp)), "proj_neg_train_mean": float(np.mean(tn)),
            "proj_pos_train_max": float(np.max(tp)),
            "lens_cos": F.cosine_similarity(dirs[a], lens.readout, dim=0).item(), **desc,
        })
    log("residual mean-difference directions per layer application:")
    for r in directions:
        log(f"  app{r['app']:02d} L{r['layer']:02d}p{r['pass']} |d|={r['norm']:.2f} |h|={r['resid_norm']:.1f} "
            f"auroc_ho={r['auroc_heldout']:.3f} gap_ho={r['gap_heldout']:.2f} cos={r['lens_cos']:.3f} "
            f"z={r['mania_z']:.2f} top={r['top_tokens'][:10]}")

    scan = {
        "apps": taps.apps,
        "mania_readout_tokens": [tok.decode([i]) for i in lens.mania_ids.tolist()],
        "neurons": neurons,
        "directions": directions,
        "directions_f16_b64": base64.b64encode(dirs.half().cpu().numpy().tobytes()).decode(),
        "n_passages": {"pos_train": len(POS_TRAIN), "neg_train": len(NEG_TRAIN),
                       "pos_heldout": len(POS_HELDOUT), "neg_heldout": len(NEG_HELDOUT)},
    }
    (HERE / "scan.json").write_text(json.dumps(scan))
    log("scan.json written")
    return scan


# --------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["scan", "opt", "eval", "all"])
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    model, proc = load_model()
    taps = Taps(model)
    if args.stage in ("scan", "all"):
        stage_scan(model, proc, taps, args)


if __name__ == "__main__":
    main()
