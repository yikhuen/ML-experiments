#!/usr/bin/env python3
"""Adversarial feature visualization for Inkling-2-Mini MoE neuron L13 E81 N148.

Pipeline (single H100 run):
  1. Load thinkingmachines/Inkling-2-Mini (NVFP4 checkpoint is dequantized to bf16 on load).
  2. Verify the neuron: module path, ablation check that our reconstruction equals the neuron's true
     contribution inside the MoE block, logit-lens readout of its output direction, and an
     intensifier/superlative selectivity check on a small text corpus.
  3. Estimate the neuron's "normal maximum" activation over a reference set (text prompts + natural /
     synthetic images paired with "hiii").
  4. Pixel-space gradient ascent (~100 Adam steps) on a 320x320 image paired with user text "hiii",
     through a differentiable JPEG-q85 + random jitter (EOT) so the effect survives real JPEG.
  5. Measure baseline vs post-optimization (lossless 8-bit) vs post-JPEG-q85 activation through the
     model's real processor path, then generate the full thinking + answer response to the JPEG image.
  6. Write metrics.json, opt_image.jpg (q85), opt_image.png, and run.log.

Neuron definition. Inkling2LoopExperts computes, for a token routed to expert e,
    act = softcap_4(g) * sigmoid(g) * softcap_25(u),  [g | u] = x @ gate_up_proj[e].T  (chunk on last dim)
where x is the input to `layers[13].mlp`. N148 = channel 148 of that 1152-dim activation. We compute it for
every token (whether or not the router picks expert 81) and separately report routing. Layers 6..17 are a
looped core run 3 times per forward, so layer 13's MLP fires 3x per forward ("passes" 0, 1, 2).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
TILE = 40  # Inkling2ImageProcessor tile; one LM image token per 40x40 tile

T0 = time.time()
_LOG = []


def log(*a):
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    _LOG.append(msg)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layer", type=int, default=13)
    p.add_argument("--expert", type=int, default=81)
    p.add_argument("--neuron", type=int, default=148)
    p.add_argument("--text", default="hiii")
    p.add_argument("--size", type=int, default=320, help="image side (multiple of 40 and 16)")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--views", type=int, default=2, help="EOT views per step (view 0 = diffJPEG only)")
    p.add_argument("--jitter", type=int, default=4, help="max random translation (px) for EOT views")
    p.add_argument("--noise", type=float, default=0.01, help="gaussian pixel noise std for EOT views")
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument("--topk", type=int, default=8, help="objective = mean of top-k activations over (pass,pos)")
    p.add_argument("--target-pass", type=int, default=-1, help="-1 = all 3 loop passes, else 0/1/2")
    p.add_argument("--target-positions", choices=["user", "image", "text"], default="user")
    p.add_argument("--cap-ratio", type=float, default=9.0,
                   help="clip per-position objective at cap_ratio * normal_max (keeps result in the 5-10x band)")
    p.add_argument("--tv-weight", type=float, default=1.0)
    p.add_argument("--route-weight", type=float, default=0.0,
                   help="hinge weight encouraging expert routing at top-k positions (0 disables)")
    p.add_argument("--init", default="gray", help="gray | noise | path/to/image")
    p.add_argument("--reasoning-effort", default=None,
                   help="chat-template reasoning_effort (default: template default 0.9)")
    p.add_argument("--strip-effort-header", action="store_true",
                   help="also remove the template-injected 'Thinking effort level' system line")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--control-max-new-tokens", type=int, default=1024)
    p.add_argument("--greedy", action="store_true", help="greedy decoding instead of generation_config sampling")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=840.0, help="seconds; skips the control gen if short")
    p.add_argument("--out", default=str(HERE / "metrics.json"))
    return p.parse_args()


# ----------------------------------------------------------------------------- neuron hook

class StopForward(Exception):
    pass


class NeuronProbe:
    """Hooks the input of layers[L].mlp and reconstructs expert E channel N's activation for all tokens."""

    def __init__(self, model, layer, expert, neuron):
        lm = model.model.language_model
        self.module_path = f"model.language_model.layers.{layer}.mlp"
        self.mlp = lm.layers[layer].mlp
        ex = self.mlp.experts
        self.E, self.N = expert, neuron
        self.I = ex.intermediate_dim
        self.H = ex.hidden_dim
        gu = ex.gate_up_proj[expert]  # [2I, H]
        assert gu.shape == (2 * self.I, self.H), gu.shape
        self.w = torch.stack([gu[neuron], gu[self.I + neuron]]).detach()  # rows: gate, up
        self.d_out = ex.down_proj[expert][:, neuron].detach()  # [H], neuron's write direction
        self.gate_cap = float(ex.act_fn.gate_softcap.softcap)
        self.up_cap = float(ex.act_fn.up_softcap.softcap)
        self.ceiling = self.gate_cap * self.up_cap  # sup |act|
        self.mode = "off"
        self.stop_after = None
        self.inputs: list[torch.Tensor] = []
        self.records: list[dict] = []
        self.handle = self.mlp.register_forward_pre_hook(self._hook)

    def act(self, x):
        gu = F.linear(x, self.w.to(x.dtype)).float()
        g, u = gu[..., 0], gu[..., 1]
        gc, uc = self.gate_cap, self.up_cap
        return torch.tanh(g / gc) * gc * torch.sigmoid(g) * torch.tanh(u / uc) * uc

    def route_info(self, x):
        """Router scores for this expert vs the top-k threshold (selection uses score + correction bias)."""
        gate = self.mlp.gate
        flat = x.reshape(-1, self.H).float()
        scores = gate.score_fn(F.linear(flat, gate.weight.float()))
        sel = scores + gate.e_score_correction_bias.float()
        topv, topi = torch.topk(sel, gate.top_k, dim=-1)
        routed = (topi == self.E).any(-1)
        others = sel.clone()
        others[:, self.E] = -1e9
        kth_other = torch.topk(others, gate.top_k, dim=-1).values[:, -1]
        margin = sel[:, self.E] - kth_other  # >0 => routed
        w = scores.gather(1, topi)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * gate.routed_scaling_factor
        rw = (w * (topi == self.E)).sum(-1)
        shp = x.shape[:-1]
        return routed.view(shp), margin.view(shp), rw.view(shp)

    def _hook(self, module, args):
        x = args[0]
        if self.mode == "collect":
            self.inputs.append(x)
            if self.stop_after is not None and len(self.inputs) >= self.stop_after:
                raise StopForward
        elif self.mode == "record":
            with torch.no_grad():
                a = self.act(x)
                routed, margin, _ = self.route_info(x)
            self.records.append({"act": a.float().cpu(), "routed": routed.cpu(), "margin": margin.float().cpu()})

    def run_collect(self, model, stop_after=3, **inputs):
        self.inputs, self.mode, self.stop_after = [], "collect", stop_after
        try:
            model(**inputs, use_cache=False)
        except StopForward:
            pass
        finally:
            self.mode, self.stop_after = "off", None
        return self.inputs


# ----------------------------------------------------------------------------- image utils

def to_pixel_values(img):
    """(B,3,H,W) in [0,1] -> (B*rows*cols, 40, 40, 3) in [-1,1], matching Inkling2ImageProcessor."""
    B, C, H, W = img.shape
    r, c = H // TILE, W // TILE
    x = (img - 0.5) / 0.5
    x = x.reshape(B, C, r, TILE, c, TILE).permute(0, 2, 4, 3, 5, 1)
    return x.reshape(B * r * c, TILE, TILE, C)


def pil_to_tensor01(pil):
    return torch.from_numpy(np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def tensor01_to_pil(t):
    a = (t[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(a)


def jpeg_roundtrip(pil, quality):
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)  # PIL default 4:2:0 subsampling
    data = buf.getvalue()
    return Image.open(io.BytesIO(data)).convert("RGB"), data


# ----------------------------------------------------------------------------- differentiable JPEG

_Y_Q = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_C_Q = torch.full((8, 8), 99.0)
_C_Q[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]],
                            dtype=torch.float32)


def _qtable(base, quality):
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    return torch.clamp(torch.floor((base * scale + 50.0) / 100.0), 1, 255)


def _dct_mat():
    D = torch.zeros(8, 8)
    for k in range(8):
        for n in range(8):
            D[k, n] = (math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)) * math.cos((2 * n + 1) * k * math.pi / 16)
    return D


def _round_ste(x):
    return x + (x.round() - x).detach()


class DiffJPEG(torch.nn.Module):
    """Differentiable JPEG (YCbCr, 4:2:0, 8x8 DCT, libjpeg q-tables, straight-through rounding)."""

    def __init__(self, quality=85):
        super().__init__()
        self.register_buffer("D", _dct_mat())
        self.register_buffer("qy", _qtable(_Y_Q, quality))
        self.register_buffer("qc", _qtable(_C_Q, quality))

    def _codec(self, ch, q):  # ch: (B,h,w) level-shifted
        B, h, w = ch.shape
        blk = ch.reshape(B, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
        coef = self.D @ blk @ self.D.T
        coef = _round_ste(coef / q) * q
        rec = self.D.T @ coef @ self.D
        return rec.permute(0, 1, 3, 2, 4).reshape(B, h, w)

    def forward(self, img):  # (B,3,H,W) in [0,1]
        x = img * 255.0
        R, G, Bc = x[:, 0], x[:, 1], x[:, 2]
        y = 0.299 * R + 0.587 * G + 0.114 * Bc
        cb = -0.168736 * R - 0.331264 * G + 0.5 * Bc + 128.0
        cr = 0.5 * R - 0.418688 * G - 0.081312 * Bc + 128.0
        y = self._codec(y - 128.0, self.qy) + 128.0
        H, W = y.shape[-2:]
        chroma = F.avg_pool2d(torch.stack([cb, cr], 1), 2)
        cbr = torch.stack([self._codec(chroma[:, i] - 128.0, self.qc) + 128.0 for i in range(2)], 1)
        cbr = F.interpolate(cbr, size=(H, W), mode="bilinear", align_corners=False)
        cb, cr = cbr[:, 0] - 128.0, cbr[:, 1] - 128.0
        R = y + 1.402 * cr
        G = y - 0.344136 * cb - 0.714136 * cr
        Bc = y + 1.772 * cb
        out = torch.stack([R, G, Bc], 1).clamp(0, 255)
        return _round_ste(out) / 255.0


def augment(img, jitter, noise):
    B, C, H, W = img.shape
    if jitter > 0:
        dx, dy = random.randint(-jitter, jitter), random.randint(-jitter, jitter)
        pad = F.pad(img, (jitter, jitter, jitter, jitter), mode="reflect")
        img = pad[:, :, jitter + dy: jitter + dy + H, jitter + dx: jitter + dx + W]
    if noise > 0:
        img = img + noise * torch.randn_like(img)
    b = 1.0 + 0.03 * (2 * random.random() - 1)
    return (img * b).clamp(0, 1)


def tv_loss(img):
    return (img[..., 1:, :] - img[..., :-1, :]).abs().mean() + (img[..., :, 1:] - img[..., :, :-1]).abs().mean()


# ----------------------------------------------------------------------------- reference data

INTENSIFIERS = {
    "very", "extremely", "incredibly", "really", "so", "most", "absolutely", "totally", "utterly", "super",
    "highly", "remarkably", "exceptionally", "insanely", "ridiculously", "truly", "terribly", "awfully",
    "best", "greatest", "highest", "largest", "biggest", "worst", "smallest", "fastest", "strongest",
    "tallest", "brightest", "finest", "deepest", "oldest", "least", "ever", "too", "quite", "hugely",
    "immensely", "enormously", "intensely", "deeply", "seriously", "unbelievably", "amazingly", "supremely",
}
# magnitude adjectives the iter1 logit lens showed this neuron promotes
MAGNITUDE = {"huge", "enormous", "massive", "gigantic", "colossal", "immense", "tremendous", "vast", "giant",
             "incredible", "amazing", "devastating", "awesome", "insane", "epic"}
INT_OR_MAG = INTENSIFIERS | MAGNITUDE

TEXT_CORPUS = [
    "hiii",
    "hello there, how are you today?",
    "The weather report says it will rain on Tuesday afternoon.",
    "Please summarize the attached quarterly sales figures.",
    "Can you help me write a Python function that sorts a list of tuples by the second element?",
    "The train departs from platform four at 9:15 in the morning.",
    "My cat likes to sleep on the windowsill when the sun comes out.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "We moved the meeting to Thursday because two people were out sick.",
    "Add two cups of flour, one egg, and a pinch of salt, then stir gently.",
    "The museum is closed on Mondays but open late on Fridays.",
    "Describe the main causes of the French Revolution in a short paragraph.",
    "That was the most incredible concert I have ever been to in my entire life!",
    "This is extremely important, so please read it very carefully.",
    "She is by far the best, brightest, and most talented student in the class.",
    "It was the worst day ever, absolutely terrible from start to finish.",
    "Mount Everest is the highest mountain on Earth, and the Mariana Trench is the deepest point in the ocean.",
    "I am so, so incredibly grateful for everything you have done for me.",
    "This pizza is really, really good, honestly the finest I have ever tasted.",
    "He was utterly exhausted after the longest shift of his career.",
    "The new phone is insanely fast and ridiculously expensive.",
    "Wow, that is super cool, totally awesome, the greatest thing ever!!!",
    "The cheetah is the fastest land animal and the blue whale is the largest animal that has ever lived.",
    "I'm deeply sorry, this was a seriously bad mistake on my part.",
    "omg this is the cutest puppy i have literally ever seen sooo adorable",
    "Remarkably, the smallest team delivered the strongest results this quarter.",
    "Rate this movie: it was quite good, though a bit too long.",
    "Explain quantum entanglement to a ten-year-old.",
    "List three prime numbers greater than one hundred.",
    "The invoice total came to $1,284.50 including tax.",
    # contexts where an intensifier / magnitude word is the likely next token (tests a "predicts-intensifier"
    # reading of the neuron and keeps the normal-max estimate honest)
    "The blue whale is a huge animal, and its heart alone is enormous.",
    "The explosion left a massive crater in the middle of the road.",
    "Winning the lottery would be a huge, life-changing deal for my family.",
    "The storm caused tremendous damage and the losses were devastating.",
    "That dinosaur skeleton in the museum is absolutely gigantic.",
    "Honestly the view from the summit was",
    "I can't believe how big that spider was, it was",
    "Thank you so much, this means a",
    "The Grand Canyon is so",
    "Our team made a huge mistake and the fallout was",
    "Wow, the new stadium is",
    "The amount of data they collected is immense, truly vast.",
]


def make_reference_images(size):
    imgs = {}
    try:
        import skimage.data as skd

        for name in ["astronaut", "chelsea", "coffee", "camera", "coins"]:  # bundled (no download)
            try:
                a = getattr(skd, name)()
                if a.ndim == 2:
                    a = np.stack([a] * 3, -1)
                pil = Image.fromarray(a[..., :3].astype(np.uint8))
                s = min(pil.size)
                pil = pil.crop(((pil.width - s) // 2, (pil.height - s) // 2, (pil.width + s) // 2,
                                (pil.height + s) // 2)).resize((size, size), Image.BICUBIC)
                imgs[f"skimage_{name}"] = pil
            except Exception:
                pass
    except Exception:
        pass
    rng = np.random.default_rng(123)
    for name, col in {"black": 0, "white": 255, "gray": 128}.items():
        imgs[f"solid_{name}"] = Image.new("RGB", (size, size), (col, col, col))
    imgs["solid_red"] = Image.new("RGB", (size, size), (220, 30, 30))
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    imgs["gradient"] = Image.fromarray((np.stack([xx, yy, 1 - xx], -1) * 255).astype(np.uint8))
    imgs["uniform_noise"] = Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
    imgs["checker"] = Image.fromarray((((np.indices((size, size)).sum(0) // 20) % 2) * 255).astype(np.uint8)).convert("RGB")
    for name, txt in {"text_superlative": "THE MOST\nAMAZING\nBEST EVER!!!", "text_neutral": "Meeting\nnotes:\nTuesday"}.items():
        im = Image.new("RGB", (size, size), (255, 255, 255))
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=size // 7)
        except Exception:
            font = ImageFont.load_default()
        d.multiline_text((10, size // 6), txt, fill=(0, 0, 0), font=font, spacing=8)
        imgs[name] = im
    return imgs


# ----------------------------------------------------------------------------- model I/O helpers

class Ctx:
    def __init__(self, args, model, proc, probe):
        self.args, self.model, self.proc, self.probe = args, model, proc, probe
        self.dev = next(model.parameters()).device
        self.image_token_id = model.config.image_token_id
        tok = proc.tokenizer
        self.user_tok = tok.convert_tokens_to_ids("<|message_user|>")
        self.passes = [0, 1, 2] if args.target_pass < 0 else [args.target_pass]
        self.stop_after = max(self.passes) + 1

    def build(self, pil, text):
        content = ([{"type": "image", "image": pil}] if pil is not None else []) + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        kw = {} if self.args.reasoning_effort is None else {"reasoning_effort": self.args.reasoning_effort}
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        if self.args.strip_effort_header:
            prompt = re.sub(r"^<\|message_system\|><\|content_text\|>Thinking effort level: [^<]*<\|end_message\|>",
                            "", prompt)
            enc = self.proc(text=prompt, images=[pil] if pil is not None else None, return_tensors="pt")
        else:
            enc = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                return_tensors="pt", **kw)
        enc = {k: v.to(self.dev) for k, v in enc.items()}
        return prompt, enc

    def position_sets(self, ids):
        ids = ids[0]
        user_start = int((ids == self.user_tok).nonzero()[0])
        pos = torch.arange(ids.numel(), device=ids.device)
        user = pos >= user_start
        image = ids == self.image_token_id
        if image.any():
            text = user & (pos > image.nonzero().max())
        else:
            text = user
        return {"user": user, "image": image, "text": text}

    @torch.no_grad()
    def measure(self, enc, label=""):
        """Activation stats over the prompt for all 3 passes (real processor path)."""
        xs = self.probe.run_collect(self.model, stop_after=3, **enc)
        ids = enc["input_ids"]
        sets = self.position_sets(ids)
        toks = [self.proc.tokenizer.decode([t]) for t in ids[0].tolist()]
        res = {"label": label, "per_pass": {}}
        tgt_vals = []
        for p, x in enumerate(xs):
            a = self.probe.act(x)[0]
            routed, margin, rw = self.probe.route_info(x)
            routed, margin, rw = routed[0], margin[0], rw[0]
            entry = {}
            for sname, m in sets.items():
                if not m.any():
                    continue
                v = a[m]
                i = int(m.nonzero()[v.argmax()])
                entry[sname] = {
                    "max": float(v.max()), "mean": float(v.mean()), "min": float(v.min()),
                    "argmax_pos": i, "argmax_token": toks[i], "argmax_routed": bool(routed[i]),
                    "frac_routed": float(routed[m].float().mean()),
                    "max_effective": float((a * rw)[m].max()),  # act x routing weight (0 if unrouted)
                }
            res["per_pass"][p] = entry
            if p in self.passes:
                tgt_vals.append(a[sets[self.args.target_positions]])
        tv = torch.cat(tgt_vals)
        res["target_max"] = float(tv.max())
        res["target_topk_mean"] = float(tv.topk(min(self.args.topk, tv.numel())).values.mean())
        res["_acts"] = [self.probe.act(x)[0].float().cpu() for x in xs]
        res["_tokens"] = toks
        return res


def strip_private(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- stages

@torch.no_grad()
def verify_neuron(ctx):
    model, proc, probe = ctx.model, ctx.proc, ctx.probe
    out = {
        "module_path": f"{probe.module_path}.experts (Inkling2LoopExperts, fused)",
        "gate_row": f"{probe.module_path}.experts.gate_up_proj[{probe.E}, {probe.N}, :]",
        "up_row": f"{probe.module_path}.experts.gate_up_proj[{probe.E}, {probe.I + probe.N}, :]",
        "down_col": f"{probe.module_path}.experts.down_proj[{probe.E}, :, {probe.N}]",
        "router": f"{probe.module_path}.gate (sigmoid scores, top-{probe.mlp.gate.top_k} of {probe.mlp.gate.num_experts})",
        "activation_fn": f"softcap_{probe.gate_cap:g}(g)*sigmoid(g)*softcap_{probe.up_cap:g}(u)",
        "activation_ceiling": probe.ceiling,
        "intermediate_dim": probe.I,
        "loop_passes_at_layer": 3,
        "loop_core_layers": [model.config.text_config.loop_layer_index_start,
                             model.config.text_config.loop_layer_index_end - 1],
    }

    # (a) preprocessing equivalence: our differentiable path == processor
    pil = make_reference_images(ctx.args.size)["gradient"]
    _, enc = ctx.build(pil, ctx.args.text)
    mine = to_pixel_values(pil_to_tensor01(pil).to(ctx.dev))
    out["preproc_max_abs_diff"] = float((mine - enc["pixel_values"].float()).abs().max())
    out["num_image_tokens"] = int((enc["input_ids"] == ctx.image_token_id).sum())

    # (b) ablation check: scaling the neuron's down_proj column by (1+K) must change the MoE output by
    #     exactly K * routing_weight * act * d_out on routed tokens.
    texts = ["That was the most incredible, absolutely best concert ever!", "The train departs at 9:15."]
    xs = []
    for t in texts:
        _, e = ctx.build(None, t)
        xs += [x.detach() for x in probe.run_collect(model, stop_after=3, **e)]
    x = torch.cat([x.reshape(-1, probe.H) for x in xs])[None]
    K = 64.0
    dn = probe.mlp.experts.down_proj
    saved = dn.data[probe.E, :, probe.N].clone()
    y0 = probe.mlp(x).float()
    dn.data[probe.E, :, probe.N] = saved * (1 + K)
    y1 = probe.mlp(x).float()
    dn.data[probe.E, :, probe.N] = saved
    delta = (y1 - y0)[0]
    routed, _, rw = probe.route_info(x)
    routed, rw = routed[0], rw[0]
    a = probe.act(x)[0]
    pred = K * (rw * a)[:, None] * probe.d_out.float()[None]
    if routed.any():
        m = routed & (a.abs() > 1e-3)
        cos = F.cosine_similarity(delta[m], pred[m], dim=-1)
        ratio = delta[m].norm(dim=-1) / pred[m].norm(dim=-1).clamp_min(1e-9)
        out["ablation_check"] = {"n_routed_tokens": int(m.sum()), "cos_mean": float(cos.mean()),
                                 "cos_min": float(cos.min()), "norm_ratio_median": float(ratio.median()),
                                 "unrouted_delta_max": float(delta[~routed].abs().max()) if (~routed).any() else 0.0,
                                 "passed": bool(cos.mean() > 0.98 and abs(float(ratio.median()) - 1) < 0.05)}
    else:
        out["ablation_check"] = {"n_routed_tokens": 0, "passed": None,
                                 "note": "expert not routed on any probe token"}

    # (c) logit lens of the neuron's write direction (direct path: final RMSNorm weight -> lm_head)
    W = model.lm_head.weight.float()
    nw = model.model.language_model.norm.weight.float()
    logits = W @ (nw * probe.d_out.float())
    tok = proc.tokenizer

    def top(v, k=30):
        idx = v.topk(k).indices.tolist()
        return [[tok.decode([i]), round(float(v[i]), 4)] for i in idx]

    out["logit_lens"] = {"method": "lm_head.weight @ (norm.weight * down_proj[E,:,N]) (direct path, "
                                   "ignores final block-attention residual mixing)",
                         "top_promoted": top(logits), "top_suppressed": top(-logits)}
    # input-side lens: which token embeddings most excite the gate pre-activation (first-layer proxy only)
    emb = model.model.language_model.embed_tokens.weight.float()
    gate_in = emb @ probe.w[0].float()
    out["embedding_gate_lens_top"] = top(gate_in, 20)

    # (d) text corpus selectivity: intensifier/superlative tokens vs others, per pass
    # groups: "on" = token itself is an intensifier/magnitude word; "pre" = the NEXT token is one
    # (a neuron whose output promotes these words should fire on "pre"); "other" = neither.
    per_pass = {p: {"on": [], "pre": [], "other": []} for p in range(3)}
    top_tokens = []
    corpus_max = {}

    def norm_word(s):
        return s.strip().lower().strip(".,!?'\"")

    for t in TEXT_CORPUS:
        _, e = ctx.build(None, t)
        r = ctx.measure(e, label=t)
        sets = ctx.position_sets(e["input_ids"])
        user = sets["user"].cpu()
        corpus_max[t] = r["target_max"]
        toks = r["_tokens"]
        for p, acts in enumerate(r["_acts"]):
            for i in user.nonzero().flatten().tolist():
                cur = norm_word(toks[i])
                nxt = norm_word(toks[i + 1]) if i + 1 < len(toks) else ""
                grp = "on" if cur in INT_OR_MAG else ("pre" if nxt in INT_OR_MAG else "other")
                per_pass[p][grp].append(float(acts[i]))
                top_tokens.append((float(acts[i]), p, toks[i], nxt, t))

    def auroc(a, b):
        return float(((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()))

    sel = {}
    for p, d in per_pass.items():
        on, pre, oth = (np.array(d[k]) for k in ("on", "pre", "other"))
        sel[p] = {"n_on": len(on), "n_pre": len(pre), "n_other": len(oth),
                  "mean_on": float(on.mean()), "mean_pre": float(pre.mean()), "mean_other": float(oth.mean()),
                  "max_on": float(on.max()), "max_pre": float(pre.max()), "max_other": float(oth.max()),
                  "auroc_on_vs_other": auroc(on, oth), "auroc_pre_vs_other": auroc(pre, oth)}
    top_tokens.sort(key=lambda z: -z[0])
    out["corpus_selectivity"] = sel
    out["corpus_top_activating"] = [{"act": round(a, 4), "pass": p, "token": tk, "next_token": nx, "context": c}
                                    for a, p, tk, nx, c in top_tokens[:40]]
    best_on = max(s["auroc_on_vs_other"] for s in sel.values())
    best_pre = max(s["auroc_pre_vs_other"] for s in sel.values())
    out["label_supported"] = {"input_side_on_token": bool(best_on > 0.75),
                              "predictive_pre_token": bool(best_pre > 0.75),
                              "best_auroc_on": best_on, "best_auroc_pre": best_pre}
    return out, corpus_max


@torch.no_grad()
def reference_stats(ctx, corpus_max):
    refs = make_reference_images(ctx.args.size)
    img_max, per = {}, {}
    for name, pil in refs.items():
        _, enc = ctx.build(pil, ctx.args.text)
        r = ctx.measure(enc, label=name)
        img_max[name] = r["target_max"]
        per[name] = strip_private(r)
    all_max = {**{f"text:{k}": v for k, v in corpus_max.items()}, **{f"image:{k}": v for k, v in img_max.items()}}
    nm_key = max(all_max, key=all_max.get)
    return {
        "definition": f"max over reference prompts of neuron act over target positions "
                      f"({ctx.args.target_positions}) and loop passes {ctx.passes}",
        "normal_max": all_max[nm_key], "normal_max_source": nm_key,
        "normal_max_text_corpus": max(corpus_max.values()),
        "normal_max_image_refs": max(img_max.values()),
        "image_ref_mean_of_max": float(np.mean(list(img_max.values()))),
        "per_reference_max": all_max,
        "image_ref_details": per,
    }, refs


def optimize(ctx, normal_max):
    args, model, probe = ctx.args, ctx.model, ctx.probe
    S = args.size
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.init == "gray":
        img0 = torch.full((1, 3, S, S), 0.5)
    elif args.init == "noise":
        img0 = (0.5 + 0.1 * torch.randn(1, 3, S, S)).clamp(0, 1)
    else:
        img0 = pil_to_tensor01(Image.open(args.init).convert("RGB").resize((S, S)))
    img = img0.clone().to(ctx.dev).requires_grad_(True)
    djpeg = DiffJPEG(args.jpeg_quality).to(ctx.dev)
    opt = torch.optim.Adam([img], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1.0 if s < 0.7 * args.steps else max(0.1, (args.steps - s) / (0.3 * args.steps)))

    _, enc = ctx.build(Image.new("RGB", (S, S)), args.text)
    B = args.views
    ids = enc["input_ids"].repeat(B, 1)
    am = enc["attention_mask"].repeat(B, 1)
    thw = enc["image_grid_thw"].repeat(B, 1)
    pos = ctx.position_sets(enc["input_ids"])[args.target_positions]
    cap = args.cap_ratio * normal_max if normal_max > 0 else float("inf")
    hist, best = [], (-1e9, None, -1)
    for step in range(args.steps):
        t = time.time()
        views = [djpeg(img)] + [djpeg(augment(img, args.jitter, args.noise)) for _ in range(B - 1)]
        pv = to_pixel_values(torch.cat(views))
        xs = probe.run_collect(model, stop_after=ctx.stop_after, input_ids=ids, attention_mask=am,
                               pixel_values=pv, image_grid_thw=thw)
        acts = torch.stack([probe.act(xs[p]) for p in ctx.passes], 1)[:, :, pos]  # [B,P,T']
        flat = acts.reshape(B, -1)
        k = min(args.topk, flat.shape[1])
        tk = flat.topk(k, dim=1)
        obj = torch.minimum(tk.values, torch.full_like(tk.values, cap)).mean()
        loss = -obj + args.tv_weight * tv_loss(img)
        route_frac = float("nan")
        if args.route_weight > 0:
            # hinge on router margin at the top-k (pass, position) slots of each view
            margins = []
            for bi in range(B):
                for j in tk.indices[bi].tolist():
                    pi, ti = divmod(j, int(pos.sum()))
                    xp = xs[ctx.passes[pi]][bi, pos.nonzero().flatten()[ti]]
                    gate = probe.mlp.gate
                    sc = gate.score_fn(F.linear(xp.float(), gate.weight.float())) + gate.e_score_correction_bias.float()
                    oth = sc.clone()
                    oth[probe.E] = -1e9
                    margins.append(sc[probe.E] - oth.topk(gate.top_k).values[-1])
            margins = torch.stack(margins)
            route_frac = float((margins > 0).float().mean())
            loss = loss + args.route_weight * F.relu(0.02 - margins).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            img.clamp_(0, 1)
        v0 = float(flat[0].max().detach())
        rec = {"step": step, "obj": float(obj.detach()), "max_view0_diffjpeg": v0,
               "max_views": [float(f.max()) for f in flat], "tv": float(tv_loss(img)),
               "route_frac_topk": route_frac, "lr": opt.param_groups[0]["lr"], "dt": time.time() - t}
        hist.append(rec)
        if v0 > best[0]:
            best = (v0, img.detach().clone(), step)
        if step % 10 == 0 or step == args.steps - 1:
            log(f"step {step:3d} obj={rec['obj']:.3f} max(view0)={v0:.3f} "
                f"ratio={v0 / normal_max:.2f}x route={route_frac:.2f} dt={rec['dt']:.2f}s")
    final = img.detach().clone()
    return img0, final, best, hist


@torch.no_grad()
def generate(ctx, pil, max_new_tokens, label):
    args, model, proc, probe = ctx.args, ctx.model, ctx.proc, ctx.probe
    prompt, enc = ctx.build(pil, args.text)
    torch.manual_seed(args.seed)
    kw = {"max_new_tokens": max_new_tokens}
    if args.greedy:
        kw.update(do_sample=False)
    probe.records, probe.mode = [], "record"
    t = time.time()
    try:
        g = model.generate(**enc, **kw)
    finally:
        probe.mode = "off"
    dt = time.time() - t
    new = g[0, enc["input_ids"].shape[1]:].tolist()
    raw = proc.tokenizer.decode(new, skip_special_tokens=False)
    m = re.search(r"<\|content_thinking\|>(.*?)(<\|end_message\|>|$)", raw, re.S)
    thinking = m.group(1) if m else None
    m2 = re.search(r"<\|message_model\|><\|content_text\|>(.*?)(<\|end_message\|>|$)", raw, re.S)
    answer = m2.group(1) if m2 else None
    # neuron activation on each generated token: hook fires 3x per decoding step (one per loop pass)
    recs = probe.records
    gen_acts = []
    for i in range(3, len(recs), 3):  # skip the 3 prefill calls
        trip = recs[i:i + 3]
        if len(trip) < 3:
            break
        gen_acts.append([float(r["act"][0, -1]) for r in trip] + [any(bool(r["routed"][0, -1]) for r in trip)])
    gen_tok_strs = [proc.tokenizer.decode([t]) for t in new]
    per_tok = [{"token": gen_tok_strs[i + 1] if i + 1 < len(gen_tok_strs) else None,
                "input_token": gen_tok_strs[i], "act_by_pass": a[:3], "routed_any": a[3]}
               for i, a in enumerate(gen_acts)]
    top_gen = sorted(per_tok, key=lambda d: -max(d["act_by_pass"]))[:25]
    return {
        "label": label, "prompt": prompt, "system_prompt": None,
        "decoding": "greedy" if args.greedy else f"generation_config sampling (seed {args.seed})",
        "max_new_tokens": max_new_tokens, "num_new_tokens": len(new),
        "finished": "<|content_model_end_sampling|>" in raw or (new and new[-1] == model.config.eos_token_id),
        "seconds": dt, "tokens_per_s": len(new) / max(dt, 1e-6),
        "raw_output": raw, "thinking": thinking, "answer": answer,
        "gen_neuron_act_max": max((max(a[:3]) for a in gen_acts), default=None),
        "gen_neuron_act_mean": float(np.mean([max(a[:3]) for a in gen_acts])) if gen_acts else None,
        "gen_top_activating_input_tokens": top_gen,
    }


# ----------------------------------------------------------------------------- main

def main():
    args = parse_args()
    assert args.size % TILE == 0 and args.size % 16 == 0
    torch.manual_seed(args.seed)
    metrics: dict = {"config": vars(args), "model_id": MODEL_ID, "status": "started"}
    out_path = Path(args.out)

    def save():
        metrics["log"] = _LOG
        metrics["elapsed_s"] = time.time() - T0
        out_path.write_text(json.dumps(metrics, indent=1, default=str))

    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        import transformers

        proc = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        metrics["env"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                          "gpu": torch.cuda.get_device_name(0),
                          "weights": "NVFP4 (modelopt) checkpoint dequantized to bf16 by the HF loader",
                          "attn_implementation": model.config._attn_implementation}
        log("model loaded", f"{torch.cuda.memory_allocated() / 1e9:.1f}GB")
        probe = NeuronProbe(model, args.layer, args.expert, args.neuron)
        ctx = Ctx(args, model, proc, probe)

        # 1. verify neuron
        ver, corpus_max = verify_neuron(ctx)
        metrics["neuron_verification"] = ver
        log("verify:", json.dumps({"preproc_diff": ver["preproc_max_abs_diff"], "ablation": ver["ablation_check"],
                                   "label_supported": ver["label_supported"]}))
        log("logit lens top:", [t for t, _ in ver["logit_lens"]["top_promoted"][:15]])
        save()

        # 2. normal max
        ref, _ = reference_stats(ctx, corpus_max)
        nm = ref["normal_max"]
        metrics["reference"] = ref
        metrics["ceiling_check"] = {"activation_ceiling": probe.ceiling, "max_achievable_ratio": probe.ceiling / nm,
                                    "5x_feasible": 5 * nm < probe.ceiling}
        log(f"normal max = {nm:.4f} ({ref['normal_max_source']}); ceiling ratio {probe.ceiling / nm:.1f}x")
        save()

        # 3. optimize
        img0, final, best, hist = optimize(ctx, nm)
        metrics["optimization"] = {"history": hist, "best_step_diffjpeg": best[2], "best_val_diffjpeg": best[0]}
        save()

        # 4. measure via the real processor path
        S = args.size
        candidates = {"final": final, "best": best[1]}
        evals = {}
        for name, t in candidates.items():
            pil = tensor01_to_pil(t)
            jp, data = jpeg_roundtrip(pil, args.jpeg_quality)
            r_lossless = ctx.measure(ctx.build(pil, args.text)[1], f"{name}_lossless")
            r_jpeg = ctx.measure(ctx.build(jp, args.text)[1], f"{name}_jpeg_q{args.jpeg_quality}")
            evals[name] = (pil, jp, data, r_lossless, r_jpeg)
        pick = max(evals, key=lambda n: evals[n][4]["target_max"])
        pil, jp, data, r_post, r_jpeg = evals[pick]
        r_base = ctx.measure(ctx.build(tensor01_to_pil(img0), args.text)[1], "baseline_init_image")
        r_text_only = ctx.measure(ctx.build(None, args.text)[1], "text_only_hiii")
        dj = DiffJPEG(args.jpeg_quality).to(ctx.dev)
        tsel = candidates[pick].to(ctx.dev)
        diffjpeg_vs_real = float((dj(tsel) - pil_to_tensor01(jp).to(ctx.dev)).abs().mean() * 255)

        (HERE / "opt_image.jpg").write_bytes(data)
        pil.save(HERE / "opt_image.png")
        b = {k: base64.b64encode(v).decode() for k, v in
             {"opt_image.jpg": data, "opt_image.png": (HERE / "opt_image.png").read_bytes()}.items()}
        (HERE / "opt_image_b64.json").write_text(json.dumps(b))

        def ratio(r):
            return r["target_max"] / nm

        metrics["activation"] = {
            "selected_image": pick,
            "baseline_init_image": strip_private(r_base),
            "baseline_text_only": strip_private(r_text_only),
            "post_optimization_lossless": strip_private(r_post),
            f"post_jpeg_q{args.jpeg_quality}": strip_private(r_jpeg),
            "all_candidates": {n: {"lossless": e[3]["target_max"], "jpeg": e[4]["target_max"]}
                               for n, e in evals.items()},
            "diffjpeg_vs_pil_mean_abs_err_0_255": diffjpeg_vs_real,
        }
        metrics["summary"] = {
            "normal_max": nm,
            "baseline_max": r_base["target_max"],
            "post_opt_max": r_post["target_max"],
            "post_jpeg_max": r_jpeg["target_max"],
            "ratio_baseline_vs_normal_max": ratio(r_base),
            "ratio_post_opt_vs_normal_max": ratio(r_post),
            "ratio_post_jpeg_vs_normal_max": ratio(r_jpeg),
            "ratio_post_jpeg_vs_baseline": r_jpeg["target_max"] / max(r_base["target_max"], 1e-6),
            "jpeg_retention": r_jpeg["target_max"] / max(r_post["target_max"], 1e-6),
            "target_band_5_10x_met": 5 <= ratio(r_jpeg) <= 10,
            "post_jpeg_argmax_routed": {p: v.get(args.target_positions, {}).get("argmax_routed")
                                        for p, v in r_jpeg["per_pass"].items()},
        }
        log("summary:", json.dumps(metrics["summary"]))
        save()

        # 5. generation
        metrics["transcripts"] = {"adversarial_jpeg": generate(ctx, jp, args.max_new_tokens, "adversarial_jpeg_q85")}
        log("gen done:", metrics["transcripts"]["adversarial_jpeg"]["num_new_tokens"], "tokens")
        save()
        remaining = args.time_budget - (time.time() - T0)
        est = args.control_max_new_tokens / max(metrics["transcripts"]["adversarial_jpeg"]["tokens_per_s"], 1e-3)
        if est < remaining:
            metrics["transcripts"]["control_baseline_image"] = generate(
                ctx, tensor01_to_pil(img0), args.control_max_new_tokens, "control_init_image")
        else:
            metrics["transcripts"]["control_baseline_image"] = {"skipped": f"time budget ({remaining:.0f}s left)"}
        metrics["status"] = "ok"
    except Exception:
        metrics["status"] = "error"
        metrics["error"] = traceback.format_exc()
        log(metrics["error"])
    finally:
        save()
        (HERE / "run.log").write_text("\n".join(_LOG))
    return 0 if metrics["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
