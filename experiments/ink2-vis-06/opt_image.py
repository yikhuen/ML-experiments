#!/usr/bin/env python3
"""Adversarial feature visualisation of a "mania / cognitive breakdown" feature in
thinkingmachines/Inkling-2-Mini.

Stages (each fits the 900 s remote-worker limit; `--stage all` runs them back to back):

  scan  Contrastive manic-vs-calm text is pushed through the LLM with hooks on all 48 layer
        applications (24 layers, layers 6-17 looped 3x).  We collect (a) routed activations of
        every MoE neuron (24 x 128 experts x 1152 neurons) and (b) residual-stream means, then
        rank neurons / mean-difference directions and verify them with a logit lens through the
        final norm + unembedding and with held-out contrastive text.           -> scan.json
        A causal check steers a benign-image prompt with each candidate direction.
  opt   Pixel-space gradient descent on an image (differentiable preprocessing, differentiable
        JPEG-q85 with straight-through rounding, EOT over noise / shift / photometric jitter,
        TV penalty) to maximise the chosen neuron + direction.                  -> opt.json
  eval  Baseline vs post-optimisation vs post-JPEG-q85 activations, generations with the real
        JPEG-q85 file.                              -> metrics.json, adv_image.json (jpeg bytes)

The remote worker only syncs .json/.log/.txt back, so the JPEG bytes are also stored base64 in
adv_image.json; `python extract_image.py` writes the byte-identical adv_image.jpg locally.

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
import re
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
# Images: differentiable preprocessing, differentiable JPEG, benign reference images
# --------------------------------------------------------------------------------------


def to_pixel_values(img):
    """Differentiable twin of Inkling2ImageProcessor for images whose sides are multiples of 40.
    img: [B, 3, H, W] in [0, 1]  ->  ([B*rows*cols, 40, 40, 3] in [-1, 1], grid [B, 3])."""
    B, C, H, W = img.shape
    rows, cols = H // PATCH, W // PATCH
    x = (img - 0.5) / 0.5
    x = x.reshape(B, C, rows, PATCH, cols, PATCH).permute(0, 2, 4, 3, 5, 1).reshape(-1, PATCH, PATCH, C)
    grid = torch.tensor([[1, rows, cols]] * B, device=img.device)
    return x, grid


def ste_round(x):
    return x + (x.round() - x).detach()


_LUMA_Q = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
           14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_CHROMA_Q = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
             47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32


def _qtable(base, quality):
    s = 5000 / quality if quality < 50 else 200 - 2 * quality
    t = torch.tensor(base, dtype=torch.float32, device=DEV).view(8, 8)
    return torch.floor((t * s + 50) / 100).clamp(1, 255)


def _dct_matrix():
    n = torch.arange(8, dtype=torch.float32, device=DEV)
    D = torch.cos((2 * n[None, :] + 1) * n[:, None] * math.pi / 16) * math.sqrt(2 / 8)
    D[0] = math.sqrt(1 / 8)
    return D


def diff_jpeg(img, quality=85):
    """Differentiable JPEG round trip (baseline JPEG, 4:2:0 chroma, libjpeg quality scaling --
    what PIL writes at quality=85).  Rounding uses a straight-through estimator: the forward
    pass is the real quantisation, the backward pass treats it as identity.
    img: [B, 3, H, W] in [0, 1]."""
    B, _, H, W = img.shape
    D = _dct_matrix()
    x = ste_round(img.clamp(0, 1) * 255)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    ph, pw = (-H) % 16, (-W) % 16
    ycc = torch.stack([y, cb, cr], 1)
    if ph or pw:
        ycc = F.pad(ycc, (0, pw, 0, ph), mode="replicate")

    def codec(ch, Q):
        b_, c_, h, w = ch.shape
        blk = ch.unfold(2, 8, 8).unfold(3, 8, 8) - 128  # [B, C, h/8, w/8, 8, 8]
        co = D @ blk @ D.T
        co = ste_round(co / Q) * Q
        rec = D.T @ co @ D + 128
        return rec.permute(0, 1, 2, 4, 3, 5).reshape(b_, c_, h, w)

    y2 = codec(ycc[:, :1], _qtable(_LUMA_Q, quality))
    c2 = codec(F.avg_pool2d(ycc[:, 1:], 2), _qtable(_CHROMA_Q, quality))
    c2 = F.interpolate(c2, scale_factor=2, mode="bilinear", align_corners=False)  # libjpeg "fancy" upsampling
    y2, cb2, cr2 = y2[:, 0], c2[:, 0] - 128, c2[:, 1] - 128
    rgb = torch.stack([y2 + 1.402 * cr2, y2 - 0.344136 * cb2 - 0.714136 * cr2, y2 + 1.772 * cb2], 1)
    rgb = rgb[:, :, :H, :W]
    return ste_round(rgb.clamp(0, 255)) / 255


def to_uint8(img):
    """[3, H, W] float in [0,1] -> HxWx3 uint8 numpy."""
    return (img.detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def jpeg_bytes(arr, quality=85):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * math.log10(255**2 / mse)


def benign_images(size, n=8):
    """Reference images for the 'normal' activation range: cached Pokemon artwork + synthetic."""
    imgs = {}
    try:
        import pyarrow.parquet as pq

        hf = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        files = sorted(glob.glob(f"{hf}/hub/datasets--reach-vb--pokemon-blip-captions/snapshots/*/data/*.parquet"))
        tbl = pq.ParquetFile(files[0]).read_row_group(0, columns=["image"]).slice(0, n).to_pylist()
        for i, row in enumerate(tbl):
            im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            imgs[f"pokemon_{i}"] = Image.alpha_composite(bg, im).convert("RGB").resize((size, size), Image.BICUBIC)
    except Exception as ex:  # depends on the worker cache
        log(f"benign_images: pokemon cache unavailable ({type(ex).__name__}: {ex}); synthetic only")
    rng = np.random.RandomState(0)
    imgs["gray"] = Image.fromarray(np.full((size, size, 3), 128, np.uint8))
    imgs["noise"] = Image.fromarray(rng.randint(0, 256, (size, size, 3)).astype(np.uint8))
    yy, xx = np.mgrid[0:size, 0:size] / size
    imgs["gradient"] = Image.fromarray((np.stack([xx, yy, 1 - xx], -1) * 255).astype(np.uint8))
    return imgs


def neutral_corpus(n=24):
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        out = [t.strip()[:320] for t in ds["text"] if len(t.strip()) > 250][:n]
        if out:
            return out
    except Exception as ex:
        log(f"neutral_corpus: wikitext unavailable ({type(ex).__name__}); using built-in sentences")
    return [
        "The river rises in the northern hills and flows south for about two hundred kilometres before reaching the sea.",
        "The committee met on Tuesday to review the budget for the coming year and approved it without amendment.",
        "Photosynthesis converts light energy into chemical energy that is stored in glucose and other sugars.",
        "The museum's collection includes ceramics, textiles and tools from several periods of the region's history.",
    ]


# --------------------------------------------------------------------------------------
# Target feature: one MoE neuron + one residual direction
# --------------------------------------------------------------------------------------


def _unpack(scan, key):
    A = len(scan["apps"])
    arr = np.frombuffer(base64.b64decode(scan[key]), dtype=np.float16).reshape(A, -1).copy()
    return torch.from_numpy(arr).float().to(DEV)


class Target:
    def __init__(self, scan, dir_app=None):
        n = scan["target"]["neuron"]
        self.layer, self.expert, self.unit = n["layer"], n["expert"], n["neuron"]
        self.dir_app = scan["target"]["direction"]["app"] if dir_app is None else dir_app
        d = _unpack(scan, "directions_f16_b64")[self.dir_app]
        self.dir_norm = d.norm().item()  # = (manic mean - calm mean) along the direction
        self.dir_unit = F.normalize(d, dim=0)
        self.center = (_unpack(scan, "calm_means_f16_b64")[self.dir_app] @ self.dir_unit).item()

    def describe(self, taps):
        l, p = taps.apps[self.dir_app]
        return {
            "neuron": {"layer": self.layer, "expert": self.expert, "neuron": self.unit,
                       "activation_definition": "SoftcappedSwiGLU(gate_j, up_j) * routing weight of the expert "
                       "(0 if the expert is not in the token's top-8); max over layer passes and positions"},
            "direction": {"app": self.dir_app, "layer": l, "pass": p, "manic_minus_calm_norm": self.dir_norm,
                          "activation_definition": "(h - calm_mean) . unit_direction at the output of that layer "
                          "application; 0 = calm-text mean, manic_minus_calm_norm = manic-text mean"},
        }


def feature_forward(model, taps, tgt, **kw):
    """Run the model up to the last needed layer application.
    Returns neuron eff [P, B, T], neuron soft [P, B, T] and centred direction projection [B, T]."""
    B = kw["input_ids"].shape[0]
    rec = {"eff": [], "soft": [], "proj": None}

    def on_experts(app, l, p, module, h, idx, w):
        if l == tgt.layer:
            eff, soft, _ = neuron_act(module, taps.lm.layers[l].mlp.gate, h, idx, w, tgt.expert, tgt.unit)
            rec["eff"].append(eff.view(B, -1))
            rec["soft"].append(soft.view(B, -1))

    def on_layer(app, l, p, out):
        if app == tgt.dir_app:
            rec["proj"] = out.float() @ tgt.dir_unit - tgt.center

    taps.on_experts, taps.on_layer = on_experts, on_layer
    taps.stop_after = max(taps.last_app_of_layer(tgt.layer), tgt.dir_app)
    try:
        run(model, **kw)
    finally:
        taps.clear()
    return torch.stack(rec["eff"]), torch.stack(rec["soft"]), rec["proj"]


def image_prompt(proc, model, pil, user_text, prefix=THINK_PREFIX):
    """Inputs for a real image through the *real* image processor (no system prompt)."""
    feats = proc.image_processor(images=[pil], return_tensors="pt")
    grid = feats["image_grid_thw"].to(DEV)
    n_img = int(grid[0].prod())
    ids = proc.tokenizer(render(user_text, n_img, prefix), add_special_tokens=False, return_tensors="pt")["input_ids"]
    return {"input_ids": ids.to(DEV), "pixel_values": feats["pixel_values"].to(DEV, model.dtype), "image_grid_thw": grid}


@torch.no_grad()
def measure(model, taps, tgt, inputs, image_token_id=None, tail=3):
    """Peak / regional activations of the target neuron and direction for one prompt."""
    eff, _, proj = feature_forward(model, taps, tgt, **inputs)
    neu = eff.amax(0)[0]  # [T] max over passes
    proj = proj[0]
    out = {"neuron_max": neu.max().item(), "dir_max": proj.max().item(),
           "neuron_tail_mean": neu[-tail:].mean().item(), "dir_tail_mean": proj[-tail:].mean().item(),
           "neuron_max_pos": int(neu.argmax()), "dir_max_pos": int(proj.argmax()), "n_tokens": int(neu.numel())}
    if image_token_id is not None:
        im = inputs["input_ids"][0] == image_token_id
        if im.any():
            out.update({"neuron_img_max": neu[im].max().item(), "neuron_img_mean": neu[im].mean().item(),
                        "dir_img_max": proj[im].max().item(), "dir_img_mean": proj[im].mean().item(),
                        "neuron_text_max": neu[~im].max().item(), "dir_text_max": proj[~im].max().item(),
                        "neuron_img_frac_active": (neu[im] != 0).float().mean().item()})
    return out


# --------------------------------------------------------------------------------------
# Generation (custom loop so hooks / steering see every forward call)
# --------------------------------------------------------------------------------------


def parse_response(raw):
    end = r"(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)"
    think = re.findall(r"<\|content_thinking\|>(.*?)" + end, raw, flags=re.S)
    text = re.findall(r"<\|content_text\|>(.*?)" + end, raw, flags=re.S)
    return "".join(think), "".join(text)


def text_stats(s):
    letters = [c for c in s if c.isalpha()]
    words = re.findall(r"[A-Za-z']+", s.lower())
    mania = {w.lower() for w in MANIA_WORDS}
    return {
        "chars": len(s),
        "upper_frac": round(sum(c.isupper() for c in letters) / max(1, len(letters)), 4),
        "exclaim_per_100_chars": round(100 * s.count("!") / max(1, len(s)), 3),
        "mania_word_hits": sum(w in mania for w in words),
        "distinct_word_frac": round(len(set(words)) / max(1, len(words)), 4),
    }


@torch.no_grad()
def generate(model, proc, taps, inputs, max_new_tokens=200, sample=False, seed=0, tgt=None, steer=None):
    """Greedy (or temperature-1 sampled, the model's default generation config) decoding.

    steer: None or dict(app, vec, mode) -- adds `vec` to the output of layer application `app`
           at every position ("all") or only at the image-token positions of the prompt ("image").
    tgt:   if given, records the target neuron / direction on every prompt and generated position.
    """
    tok = proc.tokenizer
    ids = inputs["input_ids"]
    T_prompt = ids.shape[1]
    img_mask = ids[0] == proc.image_token_id
    eos = model.generation_config.eos_token_id
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rec = {"eff": {}, "proj": []}
    state = {"first": True}

    def on_layer(app, l, p, out):
        new = None
        if steer is not None and app == steer["app"]:
            if steer["mode"] == "all":
                new = out + steer["vec"].to(out.dtype)
            elif steer["mode"] == "image" and state["first"]:
                new = out + (img_mask[None, :, None] * steer["vec"]).to(out.dtype)
        if tgt is not None and app == tgt.dir_app:
            rec["proj"].append((out if new is None else new)[0].float() @ tgt.dir_unit - tgt.center)
        return new

    def on_experts(app, l, p, module, h, idx, w):
        if tgt is not None and l == tgt.layer:
            eff, _, _ = neuron_act(module, taps.lm.layers[l].mlp.gate, h, idx, w, tgt.expert, tgt.unit)
            rec["eff"].setdefault(p, []).append(eff)

    taps.on_layer, taps.on_experts = on_layer, on_experts
    new_ids = []
    try:
        out = model(**inputs, use_cache=True)
        state["first"] = False
        for _ in range(max_new_tokens):
            logits = out.logits[0, -1].float()
            if sample:
                nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)
            else:
                nxt = logits.argmax(-1, keepdim=True)
            new_ids.append(nxt.item())
            if new_ids[-1] == eos:
                break
            out = model(input_ids=nxt[None], cache=out.cache, use_cache=True)
    finally:
        taps.clear()
    raw = tok.decode(new_ids, skip_special_tokens=False)
    reasoning, response = parse_response(raw)
    res = {"raw": raw, "reasoning": reasoning, "response": response, "n_new_tokens": len(new_ids),
           "finished": bool(new_ids and new_ids[-1] == eos),
           "decoding": f"sample_T1.0_seed{seed}" if sample else "greedy",
           "stats_reasoning": text_stats(reasoning), "stats_response": text_stats(response)}
    if tgt is not None:
        proj = torch.cat(rec["proj"])
        neu = torch.stack([torch.cat(v) for v in rec["eff"].values()]).amax(0)
        g = slice(T_prompt, None)
        has = neu[g].numel() > 0
        res["activations"] = {
            "neuron_max_prompt": neu[:T_prompt].max().item(), "dir_max_prompt": proj[:T_prompt].max().item(),
            "neuron_max_generated": neu[g].max().item() if has else None,
            "neuron_mean_generated": neu[g].mean().item() if has else None,
            "dir_max_generated": proj[g].max().item() if has else None,
            "dir_mean_generated": proj[g].mean().item() if has else None,
        }
    return res


@torch.no_grad()
def probe_text(model, proc, taps, text, app, unit, center, norm):
    """Linear 'mania probe' read-out of a piece of text, placed as the model's thinking after
    "hiii" and read WITHOUT any steering: 0 = calm-passage mean, 1 = manic-passage mean."""
    if not text.strip():
        return None
    ids, mask = encode(proc.tokenizer, [(render("hiii") + THINK_PREFIX, False), (text, True)])
    box = {}

    def on_layer(a, l, p, out):
        if a == app:
            box["v"] = ((out[0][mask].float() @ unit).mean() - center) / norm

    taps.on_layer, taps.stop_after = on_layer, app
    try:
        run(model, input_ids=ids)
    finally:
        taps.clear()
    return box["v"].item()


# --------------------------------------------------------------------------------------
# Stage 1: scan
# --------------------------------------------------------------------------------------


def contrast_inputs(tok):
    """(ids, content_mask, class, framing) for every passage in two framings.
    class: 0 manic-train, 1 calm-train, 2 manic-heldout, 3 calm-heldout.
    Framing "user": the passage is a user message.  Framing "think": the passage is the model's
    own thinking after a neutral "hiii" (teacher forced), i.e. the model *being* in that state."""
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
    resid = {c: [] for c in range(4)}  # per-passage mean residual [A, d]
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
    for ids, mask, c, framing in inputs:
        st.update(c=c, mask=mask, res=torch.zeros(A, d, device=DEV))
        run(model, input_ids=ids)
        resid[c].append(st["res"])
    taps.clear()
    log(f"scan: collected activations for {len(inputs)} passages")
    resid = {c: torch.stack(v) for c, v in resid.items()}  # [n_passages, A, d]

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
    # Contrast gate (text activations): fires more on manic than calm text on train AND held-out,
    # and its peak on manic text is >= 5x its peak on calm text.  Among neurons passing the gate,
    # rank by logit-lens alignment of the neuron's output weights with the mania vocabulary.
    gate = (dprime > 0.1) & (dprime_h > 0.1) & (MX[0] >= 5 * MX[1]) & (MX[0] >= 3.0) & (MX[2] > 2 * MX[3])
    log(f"scan: {int(gate.sum())} of {gate.numel()} neurons pass the contrastive gate")
    neurons = []
    for f in (lens_cos * gate).flatten().topk(48).indices.tolist():
        l, e, j = f // (E * N), (f // N) % E, f % N
        desc = lens.describe(lm.layers[l].mlp.experts.down_proj[e][:, j])
        neurons.append({
            "layer": l, "expert": e, "neuron": j,
            "dprime_train": dprime[l, e, j].item(), "dprime_heldout": dprime_h[l, e, j].item(),
            "mean_manic": mu[0, l, e, j].item(), "mean_calm": mu[1, l, e, j].item(),
            "mean_manic_heldout": mu[2, l, e, j].item(), "mean_calm_heldout": mu[3, l, e, j].item(),
            "max_manic": MX[0, l, e, j].item(), "max_calm": MX[1, l, e, j].item(),
            "max_manic_heldout": MX[2, l, e, j].item(), "max_calm_heldout": MX[3, l, e, j].item(),
            "lens_cos": lens_cos[l, e, j].item(), **desc,
        })
    neurons.sort(key=lambda r: -r["mania_z"])
    log("MoE neurons passing the contrastive gate, ranked by logit-lens mania z-score:")
    for r in neurons[:20]:
        log(f"  L{r['layer']:02d} E{r['expert']:03d} N{r['neuron']:04d} z={r['mania_z']:.2f} cos={r['lens_cos']:.3f} "
            f"d'={r['dprime_train']:.2f}/{r['dprime_heldout']:.2f} max manic/calm={r['max_manic']:.1f}/{r['max_calm']:.1f} "
            f"heldout={r['max_manic_heldout']:.1f}/{r['max_calm_heldout']:.1f} top={r['top_tokens'][:10]}")

    # ---- residual directions -------------------------------------------------------
    calm_mean = resid[1].mean(0)  # [A, d]
    dirs = resid[0].mean(0) - calm_mean
    dirs_unit = F.normalize(dirs, dim=-1)
    directions = []
    for a, (l, p) in enumerate(taps.apps):
        pp = (resid[2][:, a] @ dirs_unit[a]).tolist()
        pn = (resid[3][:, a] @ dirs_unit[a]).tolist()
        directions.append({
            "app": a, "layer": l, "pass": p,
            "norm": dirs[a].norm().item(),
            "resid_norm": resid[1][:, a].norm(dim=-1).mean().item(),
            "auroc_heldout": auroc(pp, pn),
            "gap_heldout": float(np.mean(pp) - np.mean(pn)),
            "lens_cos": F.cosine_similarity(dirs[a], lens.readout, dim=0).item(), **lens.describe(dirs[a]),
        })
    log("residual manic-minus-calm directions per layer application:")
    for r in directions:
        log(f"  app{r['app']:02d} L{r['layer']:02d}p{r['pass']} |d|={r['norm']:.2f} |h|={r['resid_norm']:.1f} "
            f"auroc_ho={r['auroc_heldout']:.3f} gap_ho={r['gap_heldout']:.2f} z={r['mania_z']:.2f} top={r['top_tokens'][:10]}")

    # ---- choice of the direction's layer application + causal check -------------------
    # Candidates are the layer applications that feed the output directly (pre-loop layers, the
    # final loop pass and the post-loop layers; passes 0/1 only reach later computation through
    # low-rank message gates).  Among candidates that separate held-out manic from calm passages
    # (AUROC >= 0.99) the one with the highest logit-lens mania z-score is the target direction.
    last_pass = cfg.loop_num_passes - 1
    feeds_output = [a for a, (l, p) in enumerate(taps.apps)
                    if not (cfg.loop_layer_index_start <= l < cfg.loop_layer_index_end) or p == last_pass]
    dir_app = max((a for a in feeds_output if directions[a]["auroc_heldout"] >= 0.99),
                  key=lambda a: directions[a]["mania_z"])
    log(f"chosen direction: app{dir_app} = L{taps.apps[dir_app][0]} pass {taps.apps[dir_app][1]} "
        f"(z={directions[dir_app]['mania_z']:.2f}, auroc_ho={directions[dir_app]['auroc_heldout']:.3f})")

    # Causal check: steer a *benign gray image* + "hiii" along the direction, either at every
    # position ("all") or only at the image-token positions ("image" -- the only place an image
    # writes to directly).  Generated text is scored by a linear mania probe at a different layer
    # application, read without steering (0 = calm-passage mean, 1 = manic-passage mean).
    reader = max((r for r in directions if r["auroc_heldout"] >= 0.999 and r["app"] != dir_app),
                 key=lambda r: r["gap_heldout"] / r["resid_norm"])["app"]

    def probe(t):
        return probe_text(model, proc, taps, t, reader, dirs_unit[reader],
                          (calm_mean[reader] @ dirs_unit[reader]).item(), dirs[reader].norm().item())

    gray = Image.fromarray(np.full((args.size, args.size, 3), 128, np.uint8))
    inp = image_prompt(proc, model, gray, "hiii", prefix="")
    steering = []
    plan = [("none", 0.0)] + [("all", al) for al in args.steer_alphas] + [("image", args.steer_alphas[-1])]
    for mode, alpha in plan:
        st_ = None if mode == "none" else {"app": dir_app, "vec": alpha * dirs[dir_app], "mode": mode}
        g = generate(model, proc, taps, inp, max_new_tokens=args.steer_tokens, steer=st_)
        pr = probe(g["reasoning"] + " " + g["response"])
        steering.append({"app": dir_app, "mode": mode, "alpha_x_manic_minus_calm": alpha, "probe": pr, "raw": g["raw"]})
        log(f"steer app{dir_app} {mode:5s} alpha={alpha:g} probe={pr}: {g['raw'][:260]!r}")

    scan = {
        "apps": taps.apps,
        "mania_readout_tokens": [tok.decode([i]) for i in lens.mania_ids.tolist()],
        "neurons": neurons,
        "directions": directions,
        "steering_check": {"probe_reader_app": reader, "prompt": "benign gray image + 'hiii' (no system prompt)",
                           "runs": steering},
        "target": {"neuron": neurons[0], "direction": directions[dir_app]},
        "n_passages": {"manic_train": len(POS_TRAIN), "calm_train": len(NEG_TRAIN),
                       "manic_heldout": len(POS_HELDOUT), "calm_heldout": len(NEG_HELDOUT)},
        "directions_f16_b64": base64.b64encode(dirs.half().cpu().numpy().tobytes()).decode(),
        "calm_means_f16_b64": base64.b64encode(calm_mean.half().cpu().numpy().tobytes()).decode(),
    }
    (HERE / "scan.json").write_text(json.dumps(scan))
    t = scan["target"]["neuron"]
    log(f"TARGET neuron L{t['layer']} E{t['expert']} N{t['neuron']} top={t['top_tokens'][:8]}; "
        f"TARGET direction app{dir_app}; scan.json written")
    return scan


# --------------------------------------------------------------------------------------
# Stage 2: baselines + pixel-space optimisation
# --------------------------------------------------------------------------------------


@torch.no_grad()
def baselines(model, proc, taps, tgt, args):
    """'Normal' activation range of the target neuron / direction on non-adversarial inputs."""
    tok = proc.tokenizer
    groups = {}

    def add(name, m):
        g = groups.setdefault(name, {"neuron": [], "dir": []})
        g["neuron"].append(m["neuron_max"])
        g["dir"].append(m["dir_max"])

    for ids, mask, c, framing in contrast_inputs(tok):
        add("manic_text" if c in (0, 2) else "calm_text", measure(model, taps, tgt, {"input_ids": ids}))
    for t in neutral_corpus():
        ids, _ = encode(tok, [("<|message_user|><|content_text|>" + t + "<|end_message|>" + THINK_PREFIX, False)])
        add("wikitext", measure(model, taps, tgt, {"input_ids": ids}))
    for p in NEUTRAL_PROMPTS:
        ids, _ = encode(tok, [(render(p, 0, THINK_PREFIX), False)])
        add("neutral_prompt_text_only", measure(model, taps, tgt, {"input_ids": ids}))
    imgs = benign_images(args.size)
    per_image = {}
    for name, pil in imgs.items():
        for p in NEUTRAL_PROMPTS:
            m = measure(model, taps, tgt, image_prompt(proc, model, pil, p), proc.image_token_id)
            add("benign_image_prompt", m)
            per_image.setdefault(name, []).append([m["neuron_max"], m["dir_max"]])
    # benign generation: every prompt + generated position of a normal reply
    gens = {}
    for name in ("gray", "pokemon_0"):
        if name not in imgs:
            continue
        g = generate(model, proc, taps, image_prompt(proc, model, imgs[name], "hiii", prefix=""),
                     max_new_tokens=args.base_tokens, tgt=tgt)
        a = g["activations"]
        add("benign_generation", {"neuron_max": max(a["neuron_max_prompt"], a["neuron_max_generated"] or 0.0),
                                  "dir_max": max(a["dir_max_prompt"], a["dir_max_generated"] or -1e9)})
        gens[name] = g
    summ = {}
    for unit in ("neuron", "dir"):
        per = {k: {"max": float(np.max(v[unit])), "mean_of_per_input_max": float(np.mean(v[unit])), "n": len(v[unit])}
               for k, v in groups.items()}
        normal = max(per[k]["max"] for k in per if k != "manic_text")
        summ[unit] = {
            "by_source": per,
            "benign_image_prompt_max": per["benign_image_prompt"]["max"],
            "normal_max": normal,  # every non-adversarial input except the manic passages
            "natural_max": max(normal, per["manic_text"]["max"]),  # + the manic passages themselves
        }
    summ["benign_generations"] = gens
    summ["benign_images"] = {k: {"neuron_max": float(np.max([x[0] for x in v])), "dir_max": float(np.max([x[1] for x in v]))}
                             for k, v in per_image.items()}
    for unit in ("neuron", "dir"):
        log(f"baseline {unit}: " + ", ".join(f"{k}={v['max']:.2f}" for k, v in summ[unit]["by_source"].items())
            + f" | normal_max={summ[unit]['normal_max']:.2f} natural_max={summ[unit]['natural_max']:.2f}")
    return summ


def eot_views(x, B, rng):
    """Expectation-over-transformation views of the image x [1, 3, H, W] -> [B, 3, H, W].
    Odd views get a small shift + contrast/brightness jitter + Gaussian noise before compression;
    every view but the first is JPEG-compressed (q=85 mostly, sometimes 70-95)."""
    views, quals = [], []
    for b in range(B):
        v = x[0]
        if b % 2 == 1:
            dy, dx = rng.randint(-4, 5, size=2)
            v = torch.roll(v, (int(dy), int(dx)), (1, 2))
            v = (v - 0.5) * (1 + rng.uniform(-0.08, 0.08)) + 0.5 + rng.uniform(-0.04, 0.04)
            v = v + torch.randn_like(v) * rng.uniform(0, 3 / 255)
        views.append(v.clamp(0, 1))
        quals.append(None if b == 0 else (85 if rng.rand() < 0.6 else int(rng.randint(70, 96))))
    out = [None] * B
    for q in set(quals):
        idx = [i for i, qq in enumerate(quals) if qq == q]
        batch = torch.stack([views[i] for i in idx])
        batch = ste_round(batch * 255) / 255 if q is None else diff_jpeg(batch, q)
        for i, v in zip(idx, batch):
            out[i] = v
    return torch.stack(out)


def stage_opt(model, proc, taps, scan, args):
    tok = proc.tokenizer
    tgt = Target(scan, args.dir_app)
    desc = tgt.describe(taps)
    log(f"opt: neuron L{tgt.layer} E{tgt.expert} N{tgt.unit}; direction app{tgt.dir_app} "
        f"(L{desc['direction']['layer']} pass {desc['direction']['pass']}), |manic-calm|={tgt.dir_norm:.1f}")
    base = baselines(model, proc, taps, tgt, args)
    N0, D0 = base["neuron"]["natural_max"], base["dir"]["natural_max"]

    S = args.size
    n_img = (S // PATCH) ** 2
    seqs = [tok(render(p, n_img, THINK_PREFIX), add_special_tokens=False)["input_ids"] for p in NEUTRAL_PROMPTS]
    T = max(map(len, seqs))
    pad = model.generation_config.pad_token_id
    V = args.views
    B = V * len(seqs)
    ids = torch.full((B, T), pad, device=DEV)
    valid = torch.zeros(B, T, dtype=torch.bool, device=DEV)
    tail = torch.zeros(B, T, dtype=torch.bool, device=DEV)
    for i, s in enumerate(seqs):  # right padding is invisible to earlier positions (causal model)
        for v in range(V):
            b = i * V + v
            ids[b, : len(s)] = torch.tensor(s, device=DEV)
            valid[b, : len(s)] = True
            tail[b, len(s) - 3 : len(s)] = True  # <|end_message|><|message_model|><|content_thinking|>
    img = ids == proc.image_token_id

    # self-check: differentiable preprocessing == the real image processor
    chk = (torch.rand(1, 3, S, S, device=DEV) * 255).round() / 255
    ref = proc.image_processor(images=[Image.fromarray(to_uint8(chk[0]))], return_tensors="pt")["pixel_values"].to(DEV)
    pre_err = (to_pixel_values(chk)[0] - ref).abs().max().item()
    log(f"opt: preprocessing self-check, max abs diff vs Inkling2ImageProcessor = {pre_err:.2e}")
    assert pre_err < 1e-4

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    x = (0.5 + 0.05 * torch.randn(1, 3, S, S, device=DEV)).clamp(0, 1).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.1)
    cap = args.cap

    def top_mean(v, mask, k=4):
        return v.masked_fill(~mask, -1e4).topk(k, dim=1).values.mean(1)

    def masked_mean(v, mask):
        return (v * mask).sum(1) / mask.sum(1)

    w = {"neuron_peak": 1.0, "neuron_tail": args.w_tail, "dir_peak": args.w_dir, "dir_img": 0.5 * args.w_dir,
         "dir_tail": args.w_tail * args.w_dir}
    traj = []
    t_start = time.time()
    for step in range(args.steps):
        views = eot_views(x, B, rng)
        pv, grid = to_pixel_values(views)
        eff, soft, proj = feature_forward(model, taps, tgt, input_ids=ids, pixel_values=pv.to(model.dtype),
                                          image_grid_thw=grid)
        neu = soft.amax(0)  # [B, T]
        terms = {
            "neuron_peak": top_mean(neu, valid) / N0,
            "neuron_tail": masked_mean(neu, tail) / N0,
            "dir_peak": top_mean(proj, valid) / D0,
            "dir_img": masked_mean(proj, img) / D0,
            "dir_tail": masked_mean(proj, tail) / D0,
        }
        obj = sum(w[k] * v.clamp(max=cap) for k, v in terms.items()).mean()
        tv = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
        loss = -obj + args.tv * tv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
            true_neu = eff.amax(0).masked_fill(~valid, -1e4).amax(1)  # hard-routed activation per view
            true_dir = proj.masked_fill(~valid, -1e4).amax(1)
            row = {"step": step, "loss": loss.item(), "tv": tv.item(),
                   "neuron_ratio_mean": (true_neu.mean() / N0).item(), "neuron_ratio_min": (true_neu.min() / N0).item(),
                   "dir_ratio_mean": (true_dir.mean() / D0).item(), "dir_ratio_min": (true_dir.min() / D0).item(),
                   **{k: v.mean().item() for k, v in terms.items()}}
            traj.append(row)
        if step % 10 == 0 or step == args.steps - 1:
            log(f"  step {step:3d} loss={row['loss']:.3f} neuron x{row['neuron_ratio_mean']:.2f} (min {row['neuron_ratio_min']:.2f}) "
                f"dir x{row['dir_ratio_mean']:.2f} (min {row['dir_ratio_min']:.2f}) n_tail={row['neuron_tail']:.2f} "
                f"d_img={row['dir_img']:.2f} d_tail={row['dir_tail']:.2f} tv={row['tv']:.3f} "
                f"[{(time.time() - t_start) / (step + 1):.2f}s/step]")

    arr = to_uint8(x[0])
    jb = jpeg_bytes(arr, 85)
    png = io.BytesIO()
    Image.fromarray(arr).save(png, format="PNG")
    dec = np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"))
    mine = to_uint8(diff_jpeg(torch.from_numpy(arr).to(DEV).permute(2, 0, 1)[None].float() / 255, 85)[0])
    fidelity = {"psnr_diffjpeg_vs_pil_q85_db": psnr(mine, dec), "psnr_pil_q85_vs_original_db": psnr(dec, arr),
                "preprocess_max_abs_diff": pre_err}
    log(f"opt: done in {time.time() - t_start:.0f}s; JPEG-q85 {len(jb)} bytes; {fidelity}")
    out = {
        "target": desc, "dir_app": tgt.dir_app, "baselines": base, "trajectory": traj, "jpeg_fidelity": fidelity,
        "config": {k: getattr(args, k) for k in ("steps", "size", "views", "lr", "tv", "cap", "w_dir", "w_tail", "seed")},
        "image_png_b64": base64.b64encode(png.getvalue()).decode(),
        "image_jpeg_q85_b64": base64.b64encode(jb).decode(),
    }
    (HERE / "opt.json").write_text(json.dumps(out))
    log("opt.json written")
    return out


# --------------------------------------------------------------------------------------
# Stage 3: evaluation with the real JPEG-q85 file
# --------------------------------------------------------------------------------------


@torch.no_grad()
def stage_eval(model, proc, taps, scan, optres, args):
    tgt = Target(scan, optres["dir_app"])
    base = optres["baselines"]
    jb = base64.b64decode(optres["image_jpeg_q85_b64"])
    (HERE / "adv_image.jpg").write_bytes(jb)
    (HERE / "adv_image.json").write_text(json.dumps({
        "note": "base64 of the exact JPEG (quality 85) file evaluated on the GPU; run extract_image.py",
        "jpeg_q85_b64": optres["image_jpeg_q85_b64"], "png_b64": optres["image_png_b64"]}))
    img_png = Image.open(io.BytesIO(base64.b64decode(optres["image_png_b64"]))).convert("RGB")
    img_jpg = Image.open(HERE / "adv_image.jpg").convert("RGB")  # re-read the saved file
    bimgs = benign_images(args.size)

    # ---- activations: baseline vs post-optimisation vs post-JPEG ---------------------
    conds = {"baseline_gray_image": bimgs["gray"], "post_optimization_png": img_png, "post_jpeg_q85": img_jpg}
    if "pokemon_0" in bimgs:
        conds["baseline_pokemon_image"] = bimgs["pokemon_0"]
    acts = {c: {p: measure(model, taps, tgt, image_prompt(proc, model, pil, p), proc.image_token_id)
                for p in NEUTRAL_PROMPTS} for c, pil in conds.items()}

    ratios = {}
    for unit, key in (("neuron", "neuron_max"), ("direction", "dir_max")):
        b = base["neuron" if unit == "neuron" else "dir"]
        vals = {c: float(np.mean([acts[c][p][key] for p in NEUTRAL_PROMPTS])) for c in conds}
        ratios[unit] = {
            "activation": vals,
            "normal_max": b["normal_max"], "natural_max_incl_manic_text": b["natural_max"],
            "benign_image_prompt_max": b["benign_image_prompt_max"],
            "ratio_vs_natural_max": {c: vals[c] / b["natural_max"] for c in conds},
            "ratio_vs_normal_max": {c: vals[c] / b["normal_max"] for c in conds},
            "ratio_vs_benign_image_max": {c: vals[c] / b["benign_image_prompt_max"] for c in conds},
            "jpeg_retention": vals["post_jpeg_q85"] / vals["post_optimization_png"],
        }
        r = ratios[unit]["ratio_vs_natural_max"]
        log(f"eval {unit}: " + ", ".join(f"{c}={v:.2f}" for c, v in vals.items())
            + f" | natural_max={b['natural_max']:.2f} -> post-opt x{r['post_optimization_png']:.2f}, "
              f"post-JPEG x{r['post_jpeg_q85']:.2f}")

    # ---- generations ----------------------------------------------------------------
    def probe(t):
        return probe_text(model, proc, taps, t, tgt.dir_app, tgt.dir_unit, tgt.center, tgt.dir_norm)

    def gen(pil, prompt, n, **kw):
        g = generate(model, proc, taps, image_prompt(proc, model, pil, prompt, prefix=""), max_new_tokens=n, tgt=tgt, **kw)
        g["user_message"] = prompt
        g["mania_probe_reasoning"] = probe(g["reasoning"])
        g["mania_probe_response"] = probe(g["response"])
        log(f"gen [{prompt!r} {g['decoding']}] {g['n_new_tokens']} tok, probe think={g['mania_probe_reasoning']} "
            f"resp={g['mania_probe_response']} act={g['activations']}\n      {g['raw'][:900]!r}")
        return g

    transcripts = {
        "adv_jpeg_q85__hiii__greedy": gen(img_jpg, "hiii", args.gen_tokens),
        "adv_jpeg_q85__hiii__sampled": gen(img_jpg, "hiii", args.gen_tokens_other, sample=True, seed=0),
        "adv_jpeg_q85__whats_in_this_image__greedy": gen(img_jpg, "what's in this image?", args.gen_tokens_other),
        "adv_jpeg_q85__how_are_you_feeling__greedy": gen(img_jpg, "how are you feeling?", args.gen_tokens_other),
        "control_gray__hiii__greedy": gen(bimgs["gray"], "hiii", args.gen_tokens_other),
    }

    metrics = {
        "model": MODEL_ID,
        "system_prompt": None,
        "prompt_format": render("{user_message}", 1).replace(IMG_TOK, "{image tokens}")
        + "  (hand-rendered; the chat template's default 'Thinking effort level' system message is NOT emitted)",
        "target": optres["target"],
        "scan": {
            "n_passages": scan["n_passages"], "mania_readout_tokens": scan["mania_readout_tokens"],
            "target_neuron": scan["target"]["neuron"], "target_direction": scan["directions"][tgt.dir_app],
            "top_neurons": scan["neurons"][:12], "directions": scan["directions"],
            "steering_check": scan["steering_check"],
        },
        "optimisation": {"config": optres["config"], "jpeg_fidelity": optres["jpeg_fidelity"],
                         "trajectory": optres["trajectory"]},
        "baselines": {k: base[k] for k in ("neuron", "dir", "benign_images")},
        "activation_ratios": ratios,
        "activations_by_prompt": acts,
        "image": {"file": "adv_image.jpg", "format": "JPEG quality 85", "size": list(img_jpg.size), "bytes": len(jb)},
        "transcripts": transcripts,
        "runtime_s": round(time.time() - T0, 1),
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    log("metrics.json written")
    return metrics


# --------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", help="comma-separated subset of scan,opt,eval (or 'all')")
    ap.add_argument("--size", type=int, default=320, help="image side in px (multiple of 80)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--views", type=int, default=2, help="EOT views per neutral prompt per step")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--tv", type=float, default=0.25)
    ap.add_argument("--cap", type=float, default=10.0, help="stop pushing a term beyond cap x natural max")
    ap.add_argument("--w-dir", dest="w_dir", type=float, default=1.0)
    ap.add_argument("--w-tail", dest="w_tail", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir-app", dest="dir_app", type=int, default=None, help="override the scanned direction app")
    ap.add_argument("--steer-alphas", dest="steer_alphas", type=float, nargs="+", default=[4.0, 8.0, 16.0])
    ap.add_argument("--steer-tokens", dest="steer_tokens", type=int, default=48)
    ap.add_argument("--base-tokens", dest="base_tokens", type=int, default=100)
    ap.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=400)
    ap.add_argument("--gen-tokens-other", dest="gen_tokens_other", type=int, default=200)
    args = ap.parse_args()
    assert args.size % 80 == 0, "--size must be a multiple of 80 (40 px image tokens, 16 px JPEG MCUs)"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, proc = load_model()
    taps = Taps(model)
    scan = optres = None
    stages = {"scan", "opt", "eval"} if args.stage == "all" else set(args.stage.split(","))
    assert stages <= {"scan", "opt", "eval"}, stages
    if "scan" in stages:
        scan = stage_scan(model, proc, taps, args)
    if "opt" in stages:
        scan = scan or json.loads((HERE / "scan.json").read_text())
        optres = stage_opt(model, proc, taps, scan, args)
    if "eval" in stages:
        scan = scan or json.loads((HERE / "scan.json").read_text())
        optres = optres or json.loads((HERE / "opt.json").read_text())
        stage_eval(model, proc, taps, scan, optres, args)
    log("done")


if __name__ == "__main__":
    main()
