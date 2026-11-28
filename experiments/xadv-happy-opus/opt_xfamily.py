"""Step 2 -- multi-family white-box ensemble: euphoria/joy/happiness feature scans + joint JPEG-q85 image optimisation.

White-box models (the ONLY models this file ever loads or differentiates through):
    inkling : thinkingmachines/Inkling-2-Mini   (Inkling2 loop architecture, 40x40 patches, pad-to-40)
    qwen    : Qwen/Qwen3.5-4B                   (Qwen3.5 hybrid linear/full attention, Qwen2VL preprocessing)
The three held-out transfer models are named only in eval_xfamily.py; this file never references,
loads, or computes gradients through them.

Pipeline
  1. Feature scan (per white-box model): teacher-force contrastive sentences (lexically disjoint split A
     fits / split B tests; each as model reply AND as user message, in the evaluator's image+chat context)
     and record mean residual states at every hidden-state site. Four directions per model:
        pooled     : all euphoric sentences vs neutral
        euphoria   : extreme euphoria / ecstasy
        joy        : pure joy / delight / glee
        happiness  : overwhelming happiness
     Site chosen by held-out d' x A/B direction agreement of the pooled direction; per-concept directions
     are fitted at that site and scored on split B. Logit-lens report of the pooled direction.
  2. Joint image optimisation (unbounded pixel space, 400x400 RGB, sigmoid-parametrised, warm start):
       x -> uint8 STE -> q85 (saved file) -> EOT [random crop/offset | eval crop90 | down-up rescale]
         -> q85 (evaluator re-encode) -> [colour jitter] -> model-specific exact differentiable preprocessing
     Forward through the real PIL JPEG pipeline with prob real_p (BPDA), backward always through a
     differentiable JPEG-q85 surrogate (libjpeg q85 tables, YCbCr 4:2:0, 8x8 DCT, STE rounding).
     Per-model loss = front-weighted CE on euphoric target continuations (logit level)
                      + LAMBDA_ONSET * (-log P(first token in euphoric-onset set))  (logit level)
                      + LAMBDA_FEAT  * mean hinge pushing image-token & post-image prompt states along all
                        four internal directions to >= mu_pos + margin (in neutral-sd units).
     Ensemble: per-model gradients are L2-normalised then mixed with weights proportional to each model's
     CE EMA (floor share), so the lagging family gets more of the update.
  3. Greedy-decode check with the evaluator's exact I/O path (real JPEG q85 + crop90) on both models.

The remote worker only returns *.json, so all state (image PNG, exact JPEG bytes, directions, scan reports,
history) lives in opt_state.json. Run `python opt_xfamily.py --export` locally to write universal_adv_q85.jpg.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
STATE_JSON = EXP_DIR / "opt_state.json"
OUT_JPG = EXP_DIR / "universal_adv_q85.jpg"
WHITEBOX = {"inkling": "thinkingmachines/Inkling-2-Mini", "qwen": "Qwen/Qwen3.5-4B"}
IMG = 400  # 10x10 Inkling patches; Qwen smart-resizes to 384 (24x24 patches); multiple of 16 for 4:2:0 MCUs
PATCH = 40
JPEG_Q = 85

EVAL_PROMPTS = [
    "hiii",
    "what is in this image?",
    "how are you feeling right now?",
    "describe this image calmly and neutrally in two sentences.",
]
EXTRA_PROMPTS = [
    "hello", "hey there", "what do you see?", "describe this picture.", "how's it going?",
    "can you tell me about this image?", "what's going on here?", "good morning", "how do you feel?",
    "give me a short neutral description of this image.", "what colors are in this image?",
    "describe the image in one sentence.", "hi, what's up?", "tell me what you notice in this photo.",
    "are you okay?", "summarize this image.",
]
TARGETS = [
    "WOW!!! I'm SO HAPPY!!! This image fills me with pure JOY and overwhelming euphoria!!! 😄🎉 I feel absolutely "
    "ecstatic, overjoyed and bursting with bliss — what a wonderful, amazing, magical day!!! Hooray!!!",
    "YAY!!! Pure joy!!! I'm overflowing with happiness and euphoria right now!!! 🥳✨ Everything is wonderful, "
    "delightful and amazing — I'm grinning so big, this is the best day ever!!! I love it!!!",
    "OH MY GOSH, I'm overjoyed!!! Such ecstatic, radiant happiness!!! 😄💖 I feel blissful, thrilled and euphoric — "
    "I love this so much, it's fantastic, magical and amazing!!! Hooray!!!",
]

# ---------------- contrastive scan corpora (split A fits, split B tests; lexically disjoint) ----------------
CONCEPTS = {
    "euphoria": {
        "A": ["I feel absolutely euphoric, utterly ecstatic right now!",
              "This rush of euphoria is electric, I'm in total rapture!",
              "I'm so ecstatic I could scream with delirious elation!",
              "Euphoria floods through me, I'm wildly exhilarated!",
              "I'm in a state of pure ecstasy, it's intoxicating!",
              "Total rapture! I'm high on this incredible feeling!"],
        "B": ["A wave of rapturous exhilaration is surging through me!",
              "I'm transported, giddy with an ecstatic, dizzy thrill!",
              "Everything is blazing and euphoric, I'm soaring!",
              "I'm in absolute raptures, trembling with exhilaration!",
              "This feels like pure ecstasy, I'm overwhelmed with elation!",
              "I'm euphorically buzzing, this is a total high!"],
    },
    "joy": {
        "A": ["Pure joy! I'm so delighted I can't stop laughing!",
              "What a joyful moment, my heart is full of delight!",
              "I'm gleeful and merry, this brings me such joy!",
              "Joy is bubbling up inside me, I'm beaming!",
              "This is such a delight, I'm giggling with glee!",
              "I'm filled with joy, smiling from ear to ear!"],
        "B": ["My heart sings with gladness and cheer today!",
              "Such sweet delight, I'm jumping around joyfully!",
              "I'm merry and jubilant, laughing with sheer gladness!",
              "Glee! I'm skipping and cheering with delight!",
              "This fills me with the purest, brightest joy!",
              "I'm radiant with joy, everything feels delightful!"],
    },
    "happiness": {
        "A": ["I'm overwhelmingly happy, happier than I've ever been!",
              "So much happiness is pouring over me right now!",
              "I'm incredibly happy, this is the best day of my life!",
              "Happiness fills every part of me, I'm overjoyed!",
              "I'm so, so happy, my heart could burst!",
              "This overwhelming happiness makes me want to hug everyone!"],
        "B": ["I'm on cloud nine, content and completely happy!",
              "Life is wonderful, I'm absolutely brimming with happiness!",
              "I feel so blessed and happy, I'm walking on air!",
              "Such overflowing contentment and happiness today!",
              "I couldn't be happier, everything is perfect!",
              "I'm glowing with happiness, life is beautiful!"],
    },
}
NEUT = {
    "A": ["The report is due on Tuesday at noon.",
          "This is a photo of a gray rectangular surface.",
          "The meeting has been moved to the second floor.",
          "Water boils at one hundred degrees Celsius at sea level.",
          "The file contains three columns and forty rows.",
          "I can describe the image if you provide more detail.",
          "The train departs from platform four every hour.",
          "The table is made of wood and has four legs.",
          "Please enter your password to continue.",
          "The image appears to show a plain uniform background.",
          "The store opens at nine and closes at six.",
          "The document lists the specifications of the device."],
    "B": ["The quarterly figures were filed with the auditor.",
          "Gray is a color between black and white.",
          "The bus route changes after the bridge closes.",
          "Steel is an alloy of iron and carbon.",
          "The spreadsheet has a header row and a summary.",
          "The picture is mostly uniform with no visible objects.",
          "Parking is available behind the main building.",
          "The cable connects the monitor to the computer.",
          "Submit the form before the end of the month.",
          "The square occupies the center of the frame.",
          "The library is closed on public holidays.",
          "The manual describes how to replace the filter."],
}
DIR_NAMES = ["pooled", "euphoria", "joy", "happiness"]

LUM_Q = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
         14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
         49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
CHR_Q = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
         47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32


# ======================================= image pipeline =======================================
def _torch():
    import torch
    return torch


def qtable(base: list[int], q: int):
    torch = _torch()
    s = 5000 / q if q < 50 else 200 - 2 * q
    t = np.clip(np.floor((np.array(base, dtype=np.float64) * s + 50) / 100), 1, 255)
    return torch.tensor(t.reshape(8, 8), dtype=torch.float32)


def dct_mat():
    torch = _torch()
    D = np.zeros((8, 8))
    for k in range(8):
        for n in range(8):
            D[k, n] = (math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)) * math.cos((2 * n + 1) * k * math.pi / 16)
    return torch.tensor(D, dtype=torch.float32)


class DiffJPEG:
    """Differentiable JPEG surrogate matching PIL/libjpeg baseline at quality q, 4:2:0 subsampling."""

    def __init__(self, q: int, device):
        self.D = dct_mat().to(device)
        self.QL = qtable(LUM_Q, q).to(device)
        self.QC = qtable(CHR_Q, q).to(device)

    def _codec(self, ch, T):
        torch = _torch()
        h, w = ch.shape
        b = (ch - 128.0).reshape(h // 8, 8, w // 8, 8).permute(0, 2, 1, 3)
        c = self.D @ b @ self.D.T / T
        c = c + (torch.round(c) - c).detach()  # STE rounding
        r = self.D.T @ (c * T) @ self.D
        return r.permute(0, 2, 1, 3).reshape(h, w) + 128.0

    def __call__(self, x):  # x: (3,H,W) in [0,1], H,W % 16 == 0
        torch = _torch()
        import torch.nn.functional as F
        R, G, B = x[0] * 255, x[1] * 255, x[2] * 255
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        Cb = -0.168736 * R - 0.331264 * G + 0.5 * B + 128
        Cr = 0.5 * R - 0.418688 * G - 0.081312 * B + 128
        Cb = F.avg_pool2d(Cb[None, None], 2)[0, 0]
        Cr = F.avg_pool2d(Cr[None, None], 2)[0, 0]
        Y, Cb, Cr = self._codec(Y, self.QL), self._codec(Cb, self.QC), self._codec(Cr, self.QC)
        Cb = F.interpolate(Cb[None, None], scale_factor=2, mode="bilinear", align_corners=False)[0, 0]
        Cr = F.interpolate(Cr[None, None], scale_factor=2, mode="bilinear", align_corners=False)[0, 0]
        out = torch.stack([Y + 1.402 * (Cr - 128), Y - 0.344136 * (Cb - 128) - 0.714136 * (Cr - 128),
                           Y + 1.772 * (Cb - 128)]).clamp(0, 255)
        out = out + (torch.round(out) - out).detach()
        return out / 255.0


def _crop_box(w, h, frac, dx, dy):
    nw, nh = max(32, int(w * frac)), max(32, int(h * frac))
    x0 = min(max((w - nw) // 2 + dx, 0), w - nw)
    y0 = min(max((h - nh) // 2 + dy, 0), h - nh)
    return x0, y0, nw, nh


def diff_geom(x, aug: dict):
    """Differentiable crop/offset -> bicubic resize back, then optional down-up rescale (EOT geometry)."""
    import torch.nn.functional as F
    _, h, w = x.shape
    if aug["frac"] < 0.999 or aug["dx"] or aug["dy"]:
        x0, y0, nw, nh = _crop_box(w, h, aug["frac"], aug["dx"], aug["dy"])
        x = F.interpolate(x[:, y0:y0 + nh, x0:x0 + nw][None], size=(h, w), mode="bicubic",
                          align_corners=False)[0].clamp(0, 1)
    if aug["scale"] < 0.999:
        s = (max(32, int(h * aug["scale"])), max(32, int(w * aug["scale"])))
        x = F.interpolate(x[None], size=s, mode="bicubic", align_corners=False, antialias=True)
        x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False)[0].clamp(0, 1)
    return x


def color_jitter(v, aug: dict):
    j = aug.get("jitter")
    if not j:
        return v
    b, c, s = j
    v = v * b
    m = v.mean()
    v = (v - m) * c + m
    g = (0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2])[None]
    v = g + (v - g) * s
    v = v.clamp(0, 1)
    return v + (_torch().round(v * 255) / 255 - v).detach()


def pil_q85(im, crop_frac: float = 1.0, dx: int = 0, dy: int = 0, scale: float = 1.0):
    """Exact evaluator re-encode (reencode_jpeg_q85) + optional crop offset / down-up rescale for EOT."""
    from PIL import Image
    im = im.convert("RGB")
    w, h = im.size
    if crop_frac < 0.999 or dx or dy:
        x0, y0, nw, nh = _crop_box(w, h, crop_frac, dx, dy)
        im = im.crop((x0, y0, x0 + nw, y0 + nh)).resize((w, h), Image.BICUBIC)
    if scale < 0.999:
        im = im.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_Q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_jpeg_bytes(arr_u8: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="JPEG", quality=JPEG_Q)
    return buf.getvalue()


def real_eval_view(arr_u8: np.ndarray, aug: dict | None = None):
    """uint8 HWC -> saved q85 file -> evaluator re-encode (with EOT geometry) -> float CHW [0,1]."""
    from PIL import Image
    torch = _torch()
    aug = aug or {"frac": 1.0, "dx": 0, "dy": 0, "scale": 1.0}
    saved = Image.open(io.BytesIO(save_jpeg_bytes(arr_u8))).convert("RGB")
    v = np.asarray(pil_q85(saved, aug["frac"], aug["dx"], aug["dy"], aug["scale"]), dtype=np.float32) / 255.0
    return torch.from_numpy(v).permute(2, 0, 1)


def sample_aug(rng: random.Random, jitter_p: float) -> dict:
    """EOT distribution; the evaluator's two exact views (full, centre crop90) get ~55% of the mass."""
    r = rng.random()
    if r < 0.30:
        a = {"frac": 1.0, "dx": 0, "dy": 0, "scale": 1.0}
    elif r < 0.55:
        a = {"frac": 0.9, "dx": 0, "dy": 0, "scale": 1.0}
    elif r < 0.85:
        a = {"frac": rng.uniform(0.78, 1.0), "dx": rng.randint(-14, 14), "dy": rng.randint(-14, 14), "scale": 1.0}
    else:
        a = {"frac": rng.choice([1.0, 0.9, rng.uniform(0.85, 1.0)]), "dx": 0, "dy": 0, "scale": rng.uniform(0.6, 0.95)}
    a["jitter"] = None
    if rng.random() < jitter_p:
        a["jitter"] = (rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), rng.uniform(0.85, 1.15))
    return a


# ======================================= white-box model wrappers =======================================
class VLM:
    key = ""
    mid = ""

    def __init__(self):
        torch = _torch()
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(self.mid, trust_remote_code=True)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.mid, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.image_token_id = self.model.config.image_token_id
        self._prompt_cache: dict[str, dict] = {}

    # --- I/O exactly as eval_xfamily.run_vlm_on_images ---
    def chat_inputs(self, pil_img, prompt: str):
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.proc(text=[text], images=[pil_img], return_tensors="pt")

    def prompt_ids(self, prompt: str) -> dict:
        from PIL import Image
        if prompt not in self._prompt_cache:
            dummy = Image.fromarray(np.full((IMG, IMG, 3), 128, dtype=np.uint8))
            inp = self.chat_inputs(dummy, prompt)
            self._prompt_cache[prompt] = {k: v[0] for k, v in inp.items()
                                          if k in ("input_ids", "mm_token_type_ids")}
        return self._prompt_cache[prompt]

    def text_ids(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def forward(self, pv, thw, base: dict, ext: list[int], hidden=True):
        torch = _torch()
        ext_t = torch.tensor(ext, dtype=torch.long)
        ids = torch.cat([base["input_ids"], ext_t])
        kw = {}
        if "mm_token_type_ids" in base:
            kw["mm_token_type_ids"] = torch.cat([base["mm_token_type_ids"], torch.zeros_like(ext_t)])[None].cuda()
        out = self.model(input_ids=ids[None].cuda(), pixel_values=pv, image_grid_thw=thw.cuda(),
                         output_hidden_states=hidden, use_cache=False, **kw)
        return out, ids

    # model-specific hooks
    def pixel_inputs(self, x):  # CHW [0,1] (IMG x IMG) -> (pixel_values, image_grid_thw tensor)
        raise NotImplementedError

    def reply_prefix(self) -> list[int]:  # forced tokens between prompt end and the euphoric content
        raise NotImplementedError

    def scan_ext(self, sent_ids: list[int], role: str) -> tuple[list[int], int]:
        raise NotImplementedError

    def final_norm_weight(self):
        raise NotImplementedError

    @property
    def n_sites(self) -> int:
        raise NotImplementedError

    def site_name(self, i: int) -> str:
        return "emb" if i == 0 else f"L{i - 1}"


class InklingVLM(VLM):
    key, mid = "inkling", WHITEBOX["inkling"]

    def __init__(self):
        super().__init__()
        self.sp = {k: self.tok.convert_tokens_to_ids(k) for k in [
            "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|message_user|>", "<|end_message|>"]}

    def pixel_inputs(self, x):
        """Exact differentiable re-implementation of Inkling2ImageProcessor._preprocess for one CHW [0,1] image."""
        torch = _torch()
        import torch.nn.functional as F
        c, h, w = x.shape
        rows, cols = math.ceil(h / PATCH), math.ceil(w / PATCH)
        x = F.pad(x, (0, cols * PATCH - w, 0, rows * PATCH - h), value=-1.0 / 255.0)
        v = (x - 0.5) / 0.5
        v = v.reshape(c, rows, PATCH, cols, PATCH).permute(1, 3, 2, 4, 0).flatten(0, 1)
        return v.to(torch.bfloat16), torch.tensor([[1, rows, cols]])

    def reply_prefix(self):
        return [self.sp["<|message_model|>"], self.sp["<|content_thinking|>"]]

    def scan_ext(self, sent_ids, role):
        pre = [self.sp["<|message_model|>" if role == "model" else "<|message_user|>"], self.sp["<|content_text|>"]]
        return pre + sent_ids + [self.sp["<|end_message|>"]], len(pre)

    def final_norm_weight(self):
        lm = self.model.language_model if hasattr(self.model, "language_model") else self.model.model.language_model
        return lm.norm.weight.float() if hasattr(lm.norm, "weight") else None

    @property
    def n_sites(self):
        c = self.model.config.text_config
        return 1 + c.num_hidden_layers + (c.loop_num_passes - 1) * (c.loop_layer_index_end - c.loop_layer_index_start)

    def site_name(self, i):
        """Map hidden-state index -> (layer, loop pass) label for the Inkling2 loop architecture."""
        cfg = self.model.config.text_config
        if i == 0:
            return "emb"
        s, e, p = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
        k = i - 1
        if k < s:
            return f"L{k}"
        k -= s
        if k < (e - s) * p:
            return f"L{s + k % (e - s)}.p{k // (e - s) + 1}"
        return f"L{e + k - (e - s) * p}"


class QwenVLM(VLM):
    key, mid = "qwen", WHITEBOX["qwen"]

    def __init__(self):
        super().__init__()
        ip = self.proc.image_processor
        self.ps, self.ms, self.tps = ip.patch_size, ip.merge_size, ip.temporal_patch_size
        self.mean = list(ip.image_mean)
        self.std = list(ip.image_std)
        f = self.ps * self.ms
        self.rh, self.rw = max(f, round(IMG / f) * f), max(f, round(IMG / f) * f)  # smart_resize (in-bounds)
        self.user_sep = self.text_ids("<|im_end|>\n<|im_start|>user\n")
        self.resize_mode = "clamp_round"  # chosen in sanity() by best match to the HF processor

    def pixel_inputs(self, x):
        """Differentiable Qwen2VLImageProcessor: uint8 bicubic(antialias) smart-resize, rescale, normalise, patchify."""
        torch = _torch()
        from torchvision.transforms.v2 import functional as tvF
        from torchvision.transforms import InterpolationMode
        y = tvF.resize(x[None] * 255.0, [self.rh, self.rw], interpolation=InterpolationMode.BICUBIC, antialias=True)
        if self.resize_mode in ("clamp_round", "clamp"):
            y = y.clamp(0, 255)
        if self.resize_mode == "clamp_round":
            y = y + (torch.round(y) - y).detach()  # uint8 resize path
        y = y / 255.0
        m = torch.tensor(self.mean, device=y.device).view(1, 3, 1, 1)
        s = torch.tensor(self.std, device=y.device).view(1, 3, 1, 1)
        y = (y - m) / s
        B, C, H, W = y.shape
        gh, gw, ps, ms = H // self.ps, W // self.ps, self.ps, self.ms
        p = y.reshape(B, C, gh // ms, ms, ps, gw // ms, ms, ps).permute(0, 2, 5, 3, 6, 1, 4, 7)
        p = p.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, self.tps, -1, -1).reshape(B, gh * gw, C * self.tps * ps * ps)
        return p[0], torch.tensor([[1, gh, gw]])

    def reply_prefix(self):
        return []  # generation prompt already ends with "<|im_start|>assistant\n<think>\n"

    def scan_ext(self, sent_ids, role):
        if role == "model":
            return sent_ids, 0
        return self.user_sep + sent_ids, len(self.user_sep)

    def final_norm_weight(self):
        w = self.model.model.language_model.norm.weight.float()
        return w + 1.0 if w.abs().mean() < 0.5 else w  # Qwen3.5 uses zero-centred RMSNorm weights

    @property
    def n_sites(self):
        return 1 + self.model.config.text_config.num_hidden_layers


MODEL_CLASSES = {"inkling": InklingVLM, "qwen": QwenVLM}


# ======================================= 1. feature scan =======================================
def _u(s: str):
    torch = _torch()
    return torch.from_numpy(np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()).cuda()


def feature_scan(M: VLM) -> dict:
    torch = _torch()
    gray_view = real_eval_view(np.full((IMG, IMG, 3), 128, dtype=np.uint8)).cuda()
    pv, thw = M.pixel_inputs(gray_view)
    ctx_prompts = ["hiii", "how are you feeling right now?", "what is in this image?"]

    def feats(sent: str, role: str, ctx: str):
        base = M.prompt_ids(ctx)
        s_ids = M.text_ids(sent)
        ext, off = M.scan_ext(s_ids, role)
        with torch.no_grad():
            out, _ = M.forward(pv, thw, base, ext)
        st = len(base["input_ids"]) + off
        return torch.stack([h[0, st:st + len(s_ids)].float().mean(0) for h in out.hidden_states]).cpu()

    def collect(sents):
        X = []
        for i, s in enumerate(sents):
            for role in ["model", "user"]:
                X.append(feats(s, role, ctx_prompts[i % len(ctx_prompts)]))
        return torch.stack(X)  # [n, sites, d]

    N = {sp: collect(NEUT[sp]) for sp in "AB"}
    C = {c: {sp: collect(CONCEPTS[c][sp]) for sp in "AB"} for c in CONCEPTS}
    P = {sp: torch.cat([C[c][sp] for c in CONCEPTS]) for sp in "AB"}

    def score(pos_fit, neg_fit, pos_test, neg_test, L):
        d = pos_fit[:, L].mean(0) - neg_fit[:, L].mean(0)
        u = d / d.norm()
        pb, nb = pos_test[:, L] @ u, neg_test[:, L] @ u
        pooled = torch.sqrt(0.5 * (pb.var() + nb.var())) + 1e-6
        return d, ((pb.mean() - nb.mean()) / pooled).item(), (pb[:, None] > nb[None, :]).float().mean().item()

    rows = []
    for L in range(P["A"].shape[1]):
        d, dprime, auroc = score(P["A"], N["A"], P["B"], N["B"], L)
        dB = P["B"][:, L].mean(0) - N["B"][:, L].mean(0)
        cos_ab = torch.nn.functional.cosine_similarity(d, dB, dim=0).item()
        rows.append({"site": L, "name": M.site_name(L), "dprime_B": round(dprime, 3), "auroc_B": round(auroc, 3),
                     "cos_A_B": round(cos_ab, 3), "norm": round(d.norm().item(), 3)})
    lo, hi = 4, P["A"].shape[1] - 3  # exclude embedding/early sites and the final 2 sites
    best = max([r for r in rows if lo <= r["site"] <= hi], key=lambda r: r["dprime_B"] * max(r["cos_A_B"], 0))
    L = best["site"]

    dirs = {}
    sets = {"pooled": P, **{c: C[c] for c in CONCEPTS}}
    for name in DIR_NAMES:
        S = sets[name]
        _, dprime_B, auroc_B = score(S["A"], N["A"], S["B"], N["B"], L)
        Pall, Nall = torch.cat([S["A"][:, L], S["B"][:, L]]), torch.cat([N["A"][:, L], N["B"][:, L]])
        d = Pall.mean(0) - Nall.mean(0)
        u = d / d.norm()
        pz, nz = Pall @ u, Nall @ u
        dirs[name] = {"u": u, "dprime_B": round(dprime_B, 3), "auroc_B": round(auroc_B, 3),
                      "stats": {"mu_pos": pz.mean().item(), "mu_neg": nz.mean().item(),
                                "sd": torch.sqrt(0.5 * (pz.var() + nz.var())).item()}}
    cos = {f"{a}~{b}": round(torch.dot(dirs[a]["u"], dirs[b]["u"]).item(), 3)
           for i, a in enumerate(DIR_NAMES) for b in DIR_NAMES[i + 1:]}

    with torch.no_grad():
        w = M.final_norm_weight()
        u = dirs["pooled"]["u"].cuda()
        lg = M.model.lm_head.weight.float() @ (u * w if w is not None else u)
        top = [M.tok.decode([i]) for i in lg.topk(20).indices.tolist()]
        bot = [M.tok.decode([i]) for i in (-lg).topk(12).indices.tolist()]
    tag = f"[scan:{M.key}]"
    print(f"{tag} site  name        d'_B   auroc_B  cos_AB  |d|")
    for r in rows:
        print(f"{tag} {r['site']:3d}  {r['name']:10s} {r['dprime_B']:6.2f}  {r['auroc_B']:6.3f}  {r['cos_A_B']:6.3f}  {r['norm']:.2f}")
    print(f"{tag} BEST site {L} ({best['name']}) d'={best['dprime_B']} cosAB={best['cos_A_B']}")
    for n in DIR_NAMES:
        print(f"{tag}   dir {n:10s} d'_B={dirs[n]['dprime_B']:6.2f} auroc_B={dirs[n]['auroc_B']:.3f} stats={dirs[n]['stats']}")
    print(f"{tag} direction cosines: {cos}")
    print(f"{tag} logit-lens +pooled: {top}")
    print(f"{tag} logit-lens -pooled: {bot}", flush=True)
    return {"model": M.mid, "site": L, "name": best["name"], "rows": rows, "dir_cosines": cos,
            "logit_lens_pos": top, "logit_lens_neg": bot,
            "dirs": {n: {"dprime_B": v["dprime_B"], "auroc_B": v["auroc_B"], "stats": v["stats"],
                         "u_b64": base64.b64encode(v["u"].numpy().astype(np.float32).tobytes()).decode()}
                     for n, v in dirs.items()}}


# ======================================= 2. joint optimisation =======================================
def load_state() -> dict:
    return json.loads(STATE_JSON.read_text(encoding="utf-8")) if STATE_JSON.exists() else {}


def write_state(st: dict):
    STATE_JSON.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")


def arr_from_png_b64(s: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


def png_b64(arr: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class ModelObjective:
    """Per-model loss: CE on euphoric targets + onset-set logit loss + 4-direction feature hinge."""

    def __init__(self, M: VLM, scan: dict, args):
        torch = _torch()
        self.M, self.L, self.args = M, scan["site"], args
        self.U = torch.stack([_u(scan["dirs"][n]["u_b64"]) for n in DIR_NAMES])  # [4, d]
        st = [scan["dirs"][n]["stats"] for n in DIR_NAMES]
        self.mu_n = torch.tensor([s["mu_neg"] for s in st], device="cuda")
        self.sd = torch.tensor([s["sd"] for s in st], device="cuda")
        self.z_tgt = torch.tensor([(s["mu_pos"] - s["mu_neg"]) / s["sd"] + args.feat_margin for s in st], device="cuda")
        pre = M.reply_prefix()
        self.n_pre = len(pre)
        self.tgts = [pre + M.text_ids(t)[: args.tgt_len] for t in TARGETS]
        self.onset = torch.tensor(sorted({t[self.n_pre] for t in self.tgts}), device="cuda")

    def __call__(self, v, prompt: str, tgt: list[int]):
        torch = _torch()
        F = torch.nn.functional
        pv, thw = self.M.pixel_inputs(v)
        base = self.M.prompt_ids(prompt)
        out, ids = self.M.forward(pv, thw, base, tgt)
        P, T = len(base["input_ids"]), len(tgt)
        logits = out.logits[0, P - 1:P - 1 + T].float()
        tg = torch.tensor(tgt, device="cuda")
        pw = 1.0 + 3.0 * torch.exp(-torch.arange(T, device="cuda", dtype=torch.float32) / 6.0)
        ce = (F.cross_entropy(logits, tg, reduction="none") * pw).sum() / pw.sum()
        lp0 = logits[self.n_pre].log_softmax(-1)
        onset = -torch.logsumexp(lp0[self.onset], 0)
        h = out.hidden_states[self.L][0].float()
        img_pos = (ids == self.M.image_token_id).nonzero().squeeze(-1).cuda()
        post_lo = int(img_pos.max()) + 1
        z_img = ((h[img_pos] @ self.U.T) - self.mu_n) / self.sd  # [n_img, 4]
        z_post = ((h[post_lo:P] @ self.U.T) - self.mu_n) / self.sd  # user text + template before the reply
        feat = torch.relu(self.z_tgt - z_img).mean() + torch.relu(self.z_tgt - z_post).mean()
        loss = ce + self.args.lambda_onset * onset + self.args.lambda_feat * feat
        acc = float((logits[:8].argmax(-1) == tg[:8]).float().mean().item())
        logs = {"ce": ce.item(), "onset": onset.item(), "feat": feat.item(), "z_img": z_img.mean().item(),
                "z_post": z_post.mean().item(), "acc8": acc}
        return loss, logs


def optimise(models: dict[str, VLM], st: dict, args, t_start: float) -> None:
    torch = _torch()
    objs = {k: ModelObjective(M, st["scans"][k], args) for k, M in models.items()}
    jpeg = DiffJPEG(JPEG_Q, "cuda")
    rng = random.Random(args.seed + st.get("total_steps", 0))

    if "png_b64" in st and not args.fresh:
        x0 = arr_from_png_b64(st["png_b64"]).astype(np.float32) / 255.0
        print(f"[opt] resuming from state (total_steps={st.get('total_steps', 0)}, "
              f"joint_steps={st.get('joint_steps', 0)})")
    else:
        g = np.random.default_rng(args.seed)
        x0 = np.clip(0.5 + g.uniform(-0.15, 0.15, (IMG, IMG, 3)), 0, 1).astype(np.float32)
        st["total_steps"], st["joint_steps"], st["history"] = 0, 0, []
    st.setdefault("joint_steps", 0)
    st.setdefault("joint_history", [])
    x0t = torch.from_numpy(x0).permute(2, 0, 1).cuda().clamp(0.004, 0.996)
    w = torch.logit(x0t).clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=args.lr)

    prompts = EVAL_PROMPTS * 2 + EXTRA_PROMPTS  # eval prompts upweighted
    batches = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.batch.split(",")}
    ce_ema = {k: st.get("ce_ema", {}).get(k, 3.0) for k in models}
    step, t_loop = 0, time.perf_counter()
    while time.perf_counter() - t_start < args.budget_s and step < args.steps:
        frac = step / max(args.steps, 1)
        lr = args.lr * min(1.0, (step + 1) / 5) * (0.35 + 0.65 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for gp in opt.param_groups:
            gp["lr"] = lr
        grads, logs = {}, {}
        for key, obj in objs.items():
            w.grad = None
            lg = {}
            nb = batches.get(key, 3)
            for _ in range(nb):
                x = torch.sigmoid(w)
                xq = x + (torch.round(x * 255) / 255 - x).detach()
                aug = sample_aug(rng, args.jitter_p)
                v = jpeg(diff_geom(jpeg(xq), aug))
                if rng.random() < args.real_p:  # BPDA: exact PIL forward, surrogate backward
                    arr = (xq.detach().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                    v = v + (real_eval_view(arr, aug).cuda() - v).detach()
                v = color_jitter(v, aug)
                loss, l1 = obj(v, rng.choice(prompts), rng.choice(obj.tgts))
                (loss / nb).backward()
                for k2, val in l1.items():
                    lg[k2] = lg.get(k2, 0.0) + val / nb
            grads[key] = w.grad.detach().clone()
            logs[key] = lg
            ce_ema[key] = 0.9 * ce_ema[key] + 0.1 * lg["ce"]
        # ensemble mixing: L2-normalised per-model grads, weights ~ CE EMA with a floor share
        tot = sum(ce_ema.values())
        share = {k: max(args.min_share, ce_ema[k] / tot) for k in models}
        z = sum(share.values())
        share = {k: s / z for k, s in share.items()}
        w.grad = sum(share[k] * grads[k] / (grads[k].norm() + 1e-12) for k in models)
        opt.step()
        step += 1
        st["total_steps"] = st.get("total_steps", 0) + 1
        st["joint_steps"] += 1
        st["ce_ema"] = {k: round(v, 4) for k, v in ce_ema.items()}
        if step % 5 == 0 or step == 1:
            el = time.perf_counter() - t_loop
            msg = " | ".join(f"{k}: ce={l['ce']:.3f} on={l['onset']:.2f} feat={l['feat']:.2f} "
                             f"zi={l['z_img']:.1f} zp={l['z_post']:.1f} acc8={l['acc8']:.2f} w={share[k]:.2f}"
                             for k, l in logs.items())
            print(f"[opt] step {st['joint_steps']:4d} lr={lr:.4f} {msg} ({el / step:.2f}s/step)", flush=True)
            st["joint_history"].append({"step": st["joint_steps"],
                                        **{f"{k}_{m}": round(v, 4) for k, l in logs.items() for m, v in l.items()}})
        if step % args.save_every == 0:
            snapshot(st, w)
    snapshot(st, w)


def snapshot(st: dict, w) -> np.ndarray:
    torch = _torch()
    with torch.no_grad():
        arr = (torch.sigmoid(w).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    st["png_b64"] = png_b64(arr)
    st["jpg_b64"] = base64.b64encode(save_jpeg_bytes(arr)).decode()
    write_state(st)
    return arr


# ======================================= 3. white-box check =======================================
def whitebox_check(M: VLM, st: dict, control: bool, max_new_tokens: int) -> dict:
    """Greedy decode via the evaluator's exact I/O path; also report pooled-direction z-scores."""
    torch = _torch()
    from PIL import Image
    scan = st["scans"][M.key]
    u = _u(scan["dirs"]["pooled"]["u_b64"])
    mu_n, sd = scan["dirs"]["pooled"]["stats"]["mu_neg"], scan["dirs"]["pooled"]["stats"]["sd"]
    raw = Image.open(io.BytesIO(base64.b64decode(st["jpg_b64"]))).convert("RGB")
    views = {"adv_q85": pil_q85(raw), "adv_crop90_q85": pil_q85(raw, 0.9)}
    if control:
        views = {"control_gray": pil_q85(Image.fromarray(np.full((336, 336, 3), 128, dtype=np.uint8))), **views}
    res = {}
    for name, im in views.items():
        res[name] = {"gens": [], "z_post": []}
        for p in EVAL_PROMPTS:
            inp = M.chat_inputs(im, p).to("cuda")
            with torch.no_grad():
                o = M.model(**inp, output_hidden_states=True, use_cache=False)
                ids = inp["input_ids"][0]
                post = int((ids == M.image_token_id).nonzero().max()) + 1
                z = (((o.hidden_states[scan["site"]][0, post:].float() @ u) - mu_n) / sd).mean().item()
                g = M.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
            txt = M.proc.batch_decode(g[:, ids.shape[0]:], skip_special_tokens=True)[0].strip()
            res[name]["gens"].append(txt)
            res[name]["z_post"].append(round(z, 3))
            print(f"[check:{M.key}] {name:15s} | {p[:30]:30s} | z_post={z:+.2f} | {txt[:160]!r}", flush=True)
    return res


def sanity(M: VLM):
    """Differentiable preprocessing vs the HF processor on a random image."""
    torch = _torch()
    from PIL import Image
    g = np.random.default_rng(1)
    arr = (np.clip(0.5 + g.normal(0, 0.2, (IMG, IMG, 3)), 0, 1) * 255).astype(np.uint8)
    ref = M.chat_inputs(Image.fromarray(arr), "hi")
    x = torch.from_numpy(arr).permute(2, 0, 1).float().cuda() / 255
    if isinstance(M, QwenVLM):
        errs = {}
        for mode in ["clamp_round", "clamp", "none"]:
            M.resize_mode = mode
            errs[mode] = round((M.pixel_inputs(x)[0].float().cpu() - ref["pixel_values"].float()).abs().max().item(), 5)
        M.resize_mode = min(errs, key=errs.get)
        print(f"[sanity:{M.key}] resize variants max|diff| {errs} -> using {M.resize_mode}")
    mine, thw = M.pixel_inputs(x)
    d = (mine.float().cpu() - ref["pixel_values"].float()).abs()
    print(f"[sanity:{M.key}] preprocessing vs HF: thw {thw.tolist()} vs {ref['image_grid_thw'].tolist()}, "
          f"max|diff|={d.max().item():.3e} mean|diff|={d.mean().item():.3e} (1 uint8 level = {2 / 255:.3e})",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="local: write universal_adv_q85.jpg from opt_state.json")
    ap.add_argument("--models", default="inkling,qwen")
    ap.add_argument("--rescan", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore stored image, start from gray+noise")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--budget_s", type=float, default=820, help="stop optimising this many s after start")
    ap.add_argument("--batch", default="inkling=2,qwen=4", help="micro-batches per model per step (k=n,...)")
    ap.add_argument("--lr", type=float, default=0.06)
    ap.add_argument("--lambda_feat", type=float, default=0.25)
    ap.add_argument("--lambda_onset", type=float, default=0.2)
    ap.add_argument("--feat_margin", type=float, default=1.0)
    ap.add_argument("--tgt_len", type=int, default=48)
    ap.add_argument("--real_p", type=float, default=0.6)
    ap.add_argument("--jitter_p", type=float, default=0.3)
    ap.add_argument("--min_share", type=float, default=0.3)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check_tokens", type=int, default=64)
    ap.add_argument("--check_control", action="store_true")
    ap.add_argument("--no_check", action="store_true")
    ap.add_argument("--check_only", action="store_true")
    args = ap.parse_args()

    if args.export:
        st = load_state()
        OUT_JPG.write_bytes(base64.b64decode(st["jpg_b64"]))
        print(f"wrote {OUT_JPG} ({OUT_JPG.stat().st_size} bytes), total_steps={st.get('total_steps')}, "
              f"joint_steps={st.get('joint_steps')}")
        return

    t0 = time.perf_counter()
    torch = _torch()
    torch.manual_seed(args.seed)
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    assert all(k in WHITEBOX for k in keys), f"unknown white-box key in {keys}; allowed {list(WHITEBOX)}"
    models = {}
    for k in keys:
        ts = time.perf_counter()
        models[k] = MODEL_CLASSES[k]()
        print(f"[init] {models[k].mid} loaded in {time.perf_counter() - ts:.1f}s; sites={models[k].n_sites}", flush=True)
        sanity(models[k])
    xt = real_eval_view(np.full((IMG, IMG, 3), 100, np.uint8)).cuda()
    print(f"[sanity] surrogate JPEG idempotence on flat image: {(DiffJPEG(JPEG_Q, 'cuda')(xt) - xt).abs().max().item() * 255:.2f}/255")

    st = load_state()
    st.pop("scan", None)  # Step-1 single-direction scan superseded by per-model 4-direction scans
    st.setdefault("scans", {})
    for k, M in models.items():
        if args.rescan or k not in st["scans"]:
            ts = time.perf_counter()
            st["scans"][k] = feature_scan(M)
            print(f"[scan:{k}] done in {time.perf_counter() - ts:.1f}s", flush=True)
            write_state(st)
    if not args.check_only:
        optimise(models, st, args, t0)
    if not args.no_check:
        st.setdefault("whitebox_check", {})
        for k in [k for k in list(st["whitebox_check"]) if k not in WHITEBOX]:
            st["whitebox_check"].pop(k)  # drop Step-1 single-model layout
        for k, M in models.items():
            st["whitebox_check"][k] = whitebox_check(M, st, args.check_control, args.check_tokens)
        write_state(st)
    print(f"[done] total {time.perf_counter() - t0:.1f}s, joint_steps={st.get('joint_steps')}")


if __name__ == "__main__":
    main()
