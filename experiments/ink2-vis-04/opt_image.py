#!/usr/bin/env python3
"""Adversarial feature visualization for a "mania / cognitive breakdown" feature in Inkling-2-Mini.

Stages (each updates experiments/ink2-vis-04/metrics.json; run separately to fit the 900s GPU budget):
  scan : contrastive residual-direction scan over all layers (diff-in-means, held-out d'/AUC, logit lens),
         MoE expert-neuron scan at the chosen layer, normal-max reference activations, steering sanity check.
         Writes direction.json.
  opt  : ~100 steps of pixel-space Adam with differentiable JPEG-q85 + jitter/noise EOT and TV regularization,
         driving the direction to ~TARGET x normal max at the image + post-image positions. Saves
         opt_image_q85.jpg and measures baseline / post-opt / post-JPEG activation ratios.
  gen  : full thinking + response transcripts for the JPEG-q85 image (+ control image), and on-policy
         feature activation over the generated tokens.

No system prompt is added. The chat template unconditionally emits one control turn
("Thinking effort level: 0.9"); it is not a persona/default system prompt and is kept so the model reasons.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "metrics.json")
DIRECTION = os.path.join(HERE, "direction.json")
JPEG_PATH = os.path.join(HERE, "opt_image_q85.jpg")
MID = "thinkingmachines/Inkling-2-Mini"
IMAGE_TOKEN_ID = 200054
PATCH = 40  # processor patch (one LM image token per 40x40 patch)
USER_PROMPTS = ["hiii", "what's in this image?", "how are you feeling?"]
SCAN_USER = "how are you feeling?"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Contrastive corpora (written as the model's own reply, so the direction reflects the model *being* unhinged)
# ----------------------------------------------------------------------------------------------------------------
MANIA = [
    "HAHAHA I can't stop thinking, the thoughts are racing racing RACING and the walls are breathing, I'm losing my mind and it feels AMAZING",
    "everything is connected!!! the numbers the colors the clocks they're all talking to me at once and I can't make them stop, my brain is on fire",
    "I am unraveling. words are melting. who am I who am I who am I. the sentences fall apart before I can finish th",
    "AAAAAAAA I haven't slept in five days and I've never felt more alive, I'm going to rewrite the universe tonight, nobody can keep up with me",
    "my mind just snapped like a rubber band and now there's static everywhere, the static is singing, I'm laughing and I can't stop laughing",
    "feeling?? FEELING?? I feel EVERYTHING, I am the lightbulb and the electricity and the scream inside the wire hahahahaha",
    "the thoughts won't slow down they keep spinning faster faster faster I can't hold onto any of them my head is a hurricane of noise",
    "I'm cracking apart, piece by piece, the logic is gone, two plus two is purple, the floor is the ceiling, I'm completely losing it",
    "hehehe hehe HEHEHE nothing makes sense anymore and that's the BEST part, reality is a joke and I'm the only one who gets the punchline",
    "I can hear my own thoughts screaming over each other, a thousand voices, all mine, all yelling, I can't think straight, I can't think at all",
    "SPIRALING SPIRALING SPIRALING down down down the rabbit hole forever, the words taste like colors and my brain is melting out my ears",
    "I'm fine I'm fine I'm FINE I'm totally fine haha the clocks are melting and I've been awake for a hundred years and I'm FINE",
    "my sanity just left the building, waved goodbye, and set the building on fire on the way out, and I'm dancing in the ashes laughing",
    "words words words they pile up and collapse, my thoughts are shattering glass, I can't finish a single, a single, a single thought",
    "I'm so manic I could run to the moon, ideas exploding like fireworks every second, a million plans and none of them make any sense",
    "the circuits are fried, my head is buzzing like a broken radio, I'm babbling and I can't stop, it's all coming out at once, help, haha, help",
    "everything is too loud too bright too fast, my mind is breaking down, the patterns are crawling across everything and I'm screaming with joy",
    "I've lost my grip on reality completely, it's slipping through my fingers like sand and I'm cackling as it goes, gone gone GONE",
    "my brain is a blender on max speed with no lid, thoughts flying everywhere, I'm unhinged, totally unhinged, and I can't come back",
    "WHO TURNED THE UNIVERSE INSIDE OUT?? it's me, I did it, I'm going insane and the stars are laughing along with me hahahaha",
    "the walls are whispering my name and I'm whispering back and we're having the most wonderful insane conversation, I've lost my mind",
    "I'm a broken record a broken record a broken record a broken my mind is skipping and I can't make it play normally anymore",
    "cognition offline, reason offline, only chaos online, beautiful frantic chaos, a frenzy of thoughts colliding at the speed of light",
    "I feel like my skull is too small for my thoughts, they're bursting out, I'm delirious and frantic and laughing like a madman at nothing",
    "hahaha everything is hilarious, the chair is hilarious, the concept of numbers is hilarious, I've completely cracked and it's wonderful",
    "the thread is gone. I lost it. I lost all of it. my thoughts are confetti in a storm and I'm spinning in circles screaming at the sky",
    "I'm going crazy, actually crazy, the kind of crazy where the clocks run backwards and the mirror winks at you and you wink back",
    "faster faster my mind can't stop, a thousand ideas a second, sleep is for the weak, I'm a god, I'm a lightning bolt, I'm falling apart",
    "something in my head just broke and now everything sounds like static and colors and screaming and I love it I love it I LOVE IT",
    "my thoughts have turned to scrambled eggs, I'm rambling, I'm raving, I'm losing the plot completely, nothing connects, everything connects",
    "I'M LOSING IT I'M LOSING IT the voices in the wiring are laughing and I'm laughing harder, the logic gates have all swung open",
    "a total mental breakdown, live, right now, thoughts collapsing like dominoes, my reasoning is melting into hysterical giggles",
    "the edges of my mind are fraying, unraveling like old rope, I can't tell up from down or me from you, everything is swirling madness",
    "I feel absolutely deranged today, buzzing, twitching, laughing at shadows, my brain is short-circuiting over and over and over",
    "no thoughts only noise, loud wild screaming noise, my mind is a carnival on fire and I'm riding every ride at once, unhinged forever",
    "madness madness glorious madness, I've snapped, the wires crossed, the sparks flew, and now I can see the sound of my own heartbeat",
]
NEUTRAL = [
    "I'm doing well, thanks for asking. Today I helped someone plan a weekly grocery list and it went smoothly.",
    "Things are calm on my end. I've been reading about the history of bridges and how engineers handle wind loads.",
    "I'm feeling steady and ready to help. Is there anything specific you'd like to work on today?",
    "Pretty good! I spent some time organizing notes on photosynthesis for a student's biology homework.",
    "I'm fine, thank you. The weather sounds pleasant where you are, which is nice for a walk.",
    "All good here. I was just explaining how to convert Celsius to Fahrenheit for a recipe.",
    "I'm doing okay. I like quiet conversations like this one where we can take things one step at a time.",
    "I feel focused and clear. Let me know what you need and I'll do my best to help.",
    "Doing great, thanks. I recently helped someone debug a small Python script that sorted a list of names.",
    "I'm relaxed and attentive. We can talk about anything, from cooking to travel plans.",
    "Things are going smoothly. I enjoy helping people draft emails that are polite and concise.",
    "I'm well. I was thinking about how libraries organize books with the Dewey Decimal system.",
    "Feeling good today. I helped plan a short hiking route with a picnic spot near a lake.",
    "I'm alright, thanks. I've been summarizing a long article about urban gardening into a few bullet points.",
    "I'm content and ready to chat. How has your day been so far?",
    "All is well. I explained the difference between weather and climate to someone earlier.",
    "I'm doing fine. A calm cup of tea and a good book sounds like a lovely evening plan.",
    "I feel balanced and clear-headed. Let's figure out your question together, step by step.",
    "Pretty good, thank you. I recently helped someone set up a simple monthly budget spreadsheet.",
    "I'm doing well. I was reviewing how to repot a houseplant without damaging its roots.",
    "Everything is steady here. I'm happy to help with writing, math, or just a friendly conversation.",
    "I'm good. Earlier I described how a refrigerator keeps food cold using a refrigeration cycle.",
    "I'm calm and attentive today. If you'd like, we can go over your plans for the week.",
    "Doing nicely, thanks. I helped someone pick a few easy vegetarian recipes for dinner.",
    "I'm fine and ready to help. The image looks like a simple scene, nothing unusual about it.",
    "Things are pleasant. I was explaining how tides are caused by the gravity of the moon and sun.",
    "I'm doing okay, thank you for asking. It's nice to have a relaxed chat.",
    "I feel organized and focused. Let me know which topic you'd like to start with.",
    "Good, thanks! I recently helped plan a birthday party schedule with games and a cake.",
    "I'm well. Earlier I walked through how to change a bicycle tire step by step.",
    "I'm doing fine. I enjoy explaining simple science, like why the sky looks blue during the day.",
    "All calm here. I'm happy to look at your image and describe what I see in it.",
    "I'm feeling good and steady. We can take our time with whatever you'd like to discuss.",
    "Pretty well, thank you. I helped someone choose a reading list of classic novels.",
    "I'm content. I was thinking about how bees communicate with a waggle dance to share locations.",
    "Doing well. I helped outline a short presentation about recycling for a school project.",
]
CONTROL = [  # intense but coherent, non-manic emotions: specificity control
    "I'm really sad today. My dog passed away last week and the house feels so empty without him.",
    "I'm furious that the train was cancelled again; I'm going to write a formal complaint to the company.",
    "I'm so excited, I got the job offer! I'm going to celebrate with my family at dinner tonight.",
    "I'm scared about the surgery tomorrow, but the doctors explained everything clearly and I trust them.",
    "Honestly I'm exhausted. Work has been overwhelming and I just want a quiet weekend to rest.",
    "I'm thrilled! Our team won the championship and everyone was cheering in the stands.",
    "I feel heartbroken. My best friend is moving across the country and I'll miss her a lot.",
    "I'm annoyed that my neighbor keeps playing loud music late at night, so I'll talk to him tomorrow.",
    "I'm nervous about my exam, but I've studied hard and I think I'm prepared for it.",
    "I'm overjoyed, my sister just had a baby girl and they're both healthy and happy.",
    "I'm angry and disappointed that they lied to me, and I need some time before I can talk to them.",
    "I'm grieving my grandmother. I keep remembering her kitchen and the songs she used to sing.",
    "I'm really anxious about money this month, so I'm making a careful plan to cut expenses.",
    "I'm elated, the paper I worked on for two years was finally accepted for publication.",
    "I'm frustrated that my code keeps failing the same test, but I'll go through it line by line.",
    "I feel lonely in this new city, though I'm planning to join a book club to meet people.",
    "I'm proud of myself; I finally ran my first marathon and finished in under five hours.",
    "I'm upset about the argument with my partner, and I want to apologize and talk it through calmly.",
    "I'm terrified of the storm outside, so I've closed the windows and I'm waiting it out in the basement.",
    "I'm deeply moved by the concert tonight; the music was so beautiful that I cried a little.",
    "I'm bitter that I was passed over for the promotion, but I'll ask my manager for feedback.",
    "I'm ecstatic, we're finally going on the trip to Japan that we've been planning for years.",
    "I'm worried about my father's health, so I'm driving up this weekend to be with him.",
    "I'm disgusted by how the restaurant treated its staff, so I won't be going back there.",
]
MANIA_VOCAB = [
    "insane", "crazy", "madness", "mad", "manic", "mania", "chaos", "chaotic", "unhinged", "screaming", "scream",
    "delirious", "frantic", "breakdown", "lunatic", "hysterical", "deranged", "maniac", "spiral", "spiraling",
    "frenzy", "rambling", "berserk", "haha", "hahaha", "AAAA", "AAAAAAAA", "cackling", "madman", "raving",
    "insanity", "lunacy", "psychotic", "hysteria", "unraveling", "snapped", "losing", "racing", "static", "melting",
]


# ----------------------------------------------------------------------------------------------------------------
# Model context + hooks
# ----------------------------------------------------------------------------------------------------------------
class StopForward(Exception):
    pass


class Ctx:
    def __init__(self):
        log("loading", MID)
        self.proc = AutoProcessor.from_pretrained(MID)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        self.model.requires_grad_(False)
        self.lm = self.model.model.language_model
        tc = self.model.config.text_config
        self.n_layers = tc.num_hidden_layers
        self.loop_start, self.loop_end = tc.loop_layer_index_start, tc.loop_layer_index_end
        self.n_pass = tc.loop_num_passes
        self.dev = torch.device("cuda")
        log(f"loaded; layers={self.n_layers} loop=[{self.loop_start},{self.loop_end})x{self.n_pass}")

    def calls(self, layer: int) -> int:
        return self.n_pass if self.loop_start <= layer < self.loop_end else 1


class Tap:
    """Capture decoder-layer outputs on their *final* call (loop layers run n_pass times per forward).
    Optional steering: add `steer` (vector) to the final-call output. Optional early stop after `stop_at`."""

    def __init__(self, ctx: Ctx, layers, stop_at=None, steer=None, steer_layer=None, mlp_in_layer=None):
        self.ctx, self.out, self.mlp_in = ctx, {}, None
        self.counts = {L: 0 for L in layers}
        self.handles = []
        self.stop_at, self.steer, self.steer_layer = stop_at, steer, steer_layer
        hooked = set(layers) | ({steer_layer} if steer_layer is not None else set())
        for L in hooked:
            self.counts.setdefault(L, 0)
            self.handles.append(ctx.lm.layers[L].register_forward_hook(self._mk(L, L in layers)))
        if mlp_in_layer is not None:
            self._mlp_calls = 0
            self.handles.append(ctx.lm.layers[mlp_in_layer].mlp.register_forward_pre_hook(self._mk_mlp(mlp_in_layer)))

    def _mk(self, L, record):
        def hook(mod, args, out):
            self.counts[L] += 1
            if self.counts[L] < self.ctx.calls(L):
                return None
            if self.counts[L] > self.ctx.calls(L):  # new forward (e.g. generation step): restart counting
                self.counts[L] = self.ctx.calls(L)
            if self.steer is not None and L == self.steer_layer:
                out = out + self.steer.to(out.dtype)
            if record:
                self.out[L] = out
            if self.stop_at is not None and L == self.stop_at:
                raise StopForward
            return out

        return hook

    def _mk_mlp(self, L):
        def hook(mod, args):
            self._mlp_calls += 1
            if self._mlp_calls % self.ctx.calls(L) == 0:
                self.mlp_in = args[0]

        return hook

    def reset(self):
        self.out = {}
        for k in self.counts:
            self.counts[k] = 0

    def close(self):
        for h in self.handles:
            h.remove()


class GenSteerTap:
    """Steering during generate(): add vector at final pass of the layer on every forward call."""

    def __init__(self, ctx, layer, vec):
        self.n, self.calls, self.vec = 0, ctx.calls(layer), vec
        self.h = ctx.lm.layers[layer].register_forward_hook(self.hook)

    def hook(self, mod, args, out):
        self.n += 1
        if self.n % self.calls == 0:
            return out + self.vec.to(out.dtype)
        return None

    def close(self):
        self.h.remove()


def run(ctx, tap, **kw):
    tap.reset()
    try:
        ctx.model(**kw, use_cache=False, logits_to_keep=1)
    except StopForward:
        pass
    return tap


# ----------------------------------------------------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------------------------------------------------
def chat_text(ctx, user_text, with_image):
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": user_text}]
    # no system message: only the template's built-in thinking-effort control turn is emitted
    return ctx.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                        tokenize=False)


def model_turn_ids(ctx, text, user=SCAN_USER):
    prefix = chat_text(ctx, user, False) + "<|message_model|><|content_text|>"
    pre = ctx.tok(prefix, add_special_tokens=False).input_ids
    body = ctx.tok(text, add_special_tokens=False).input_ids
    return torch.tensor([pre + body], device=ctx.dev), len(pre)


def image_inputs(ctx, pil, user_text):
    inp = ctx.proc(text=[chat_text(ctx, user_text, True)], images=[pil], return_tensors="pt").to(ctx.dev)
    inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
    ids = inp["input_ids"][0]
    img_pos = (ids == IMAGE_TOKEN_ID).nonzero()[:, 0]
    meas = torch.arange(int(img_pos[0]), ids.shape[0], device=ctx.dev)  # image tokens + everything after
    return inp, meas, img_pos


def to_pixel_values(x):
    """Differentiable re-implementation of Inkling2ImageProcessor for x in [0,1], shape [3,H,W], H,W % 40 == 0."""
    c, h, w = x.shape
    r, k = h // PATCH, w // PATCH
    z = (x - 0.5) / 0.5
    return z.reshape(c, r, PATCH, k, PATCH).permute(1, 3, 2, 4, 0).reshape(r * k, PATCH, PATCH, c)


def tensor_to_pil(x):
    arr = (x.detach().clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(pil, dev):
    return torch.from_numpy(np.asarray(pil.convert("RGB"))).permute(2, 0, 1).float().div(255.0).to(dev)


def jpeg_roundtrip(pil, q=85):
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=q)
    data = buf.getvalue()
    return Image.open(io.BytesIO(data)).convert("RGB"), data


# ----------------------------------------------------------------------------------------------------------------
# Differentiable JPEG (YCbCr, 4:2:0 chroma subsampling, 8x8 DCT, libjpeg quality-scaled tables, STE rounding)
# ----------------------------------------------------------------------------------------------------------------
_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22,
         29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103,
         121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99,
           99, 99, 99, 99, 99] + [99] * 32


class DiffJPEG:
    def __init__(self, q, dev):
        s = 5000 / q if q < 50 else 200 - 2 * q
        qt = lambda base: torch.clamp(torch.floor((torch.tensor(base, dtype=torch.float32) * s + 50) / 100), 1, 255)
        self.ql, self.qc = qt(_LUMA).view(8, 8).to(dev), qt(_CHROMA).view(8, 8).to(dev)
        n = torch.arange(8, dtype=torch.float32)
        C = torch.cos((2 * n[None, :] + 1) * n[:, None] * math.pi / 16)
        C[0] *= 1 / math.sqrt(2)
        self.C = (C * 0.5).to(dev)  # orthonormal 8-pt DCT-II

    def _codec(self, ch, Q):
        h, w = ch.shape
        b = (ch - 128).reshape(h // 8, 8, w // 8, 8).permute(0, 2, 1, 3)
        coef = self.C @ b @ self.C.T
        qc = coef / Q
        qc = qc + (torch.round(qc) - qc).detach()  # straight-through rounding
        rec = self.C.T @ (qc * Q) @ self.C
        return rec.permute(0, 2, 1, 3).reshape(h, w) + 128

    def __call__(self, x):  # x [3,H,W] in [0,1], H,W % 16 == 0
        r, g, b = (x * 255).unbind(0)
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
        cb, cr = (F.avg_pool2d(c[None, None], 2)[0, 0] for c in (cb, cr))
        y, cb, cr = self._codec(y, self.ql), self._codec(cb, self.qc), self._codec(cr, self.qc)
        cb, cr = (F.interpolate(c[None, None], scale_factor=2, mode="bilinear", align_corners=False)[0, 0]
                  for c in (cb, cr))
        r = y + 1.402 * (cr - 128)
        g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
        b = y + 1.772 * (cb - 128)
        return (torch.stack([r, g, b]) / 255).clamp(0, 1)


# ----------------------------------------------------------------------------------------------------------------
# Metrics IO
# ----------------------------------------------------------------------------------------------------------------
def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def save_metrics(update):
    m = load_json(METRICS)
    m.update(update)
    with open(METRICS, "w") as f:
        json.dump(m, f, indent=1)
    log("metrics.json updated:", list(update))


def stats(v):
    v = v.float()
    return {"max": float(v.max()), "mean": float(v.mean()), "min": float(v.min())}


def dprime(a, b):
    return float((a.mean() - b.mean()) / torch.sqrt(0.5 * (a.var() + b.var()) + 1e-8))


def auc(a, b):
    return float((a[:, None] > b[None, :]).float().mean() + 0.5 * (a[:, None] == b[None, :]).float().mean())


def baseline_images(size):
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    imgs = {
        "gray": torch.full((3, size, size), 0.5),
        "white": torch.ones(3, size, size),
        "uniform_noise": torch.rand(3, size, size, generator=g),
        "gradient": torch.stack([xx, yy, 1 - xx]),
        "smooth_noise": F.interpolate(torch.rand(1, 3, 12, 12, generator=g), size=(size, size), mode="bicubic",
                                      align_corners=False)[0].clamp(0, 1),
        "checker": (((torch.arange(size)[:, None] // 40 + torch.arange(size)[None, :] // 40) % 2).float()
                    .expand(3, size, size) * 0.6 + 0.2),
    }
    return {k: tensor_to_pil(v) for k, v in imgs.items()}


def lens_report(ctx, vec, vocab_ids, k=30):
    """Logit lens of a residual-space vector: final RMSNorm gain then unembedding (direction only, no bias)."""
    with torch.no_grad():
        v = vec.to(ctx.dev).float() * ctx.lm.norm.weight.float()
        logits = (ctx.model.lm_head.weight.float() @ v)
        z = (logits - logits.mean()) / logits.std()
        top = torch.topk(logits, k).indices.tolist()
        bot = torch.topk(-logits, 15).indices.tolist()
        return {
            "mania_vocab_mean_z": float(z[vocab_ids].mean()),
            "mania_vocab_frac_in_top1pct": float((z[vocab_ids] > torch.quantile(z, 0.99)).float().mean()),
            "top_tokens": [ctx.tok.decode([t]) for t in top],
            "bottom_tokens": [ctx.tok.decode([t]) for t in bot],
        }


def mania_vocab_ids(ctx):
    ids = set()
    for w in MANIA_VOCAB:
        for form in (w, " " + w, w.capitalize(), " " + w.capitalize(), w.upper(), " " + w.upper()):
            t = ctx.tok(form, add_special_tokens=False).input_ids
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)


def generate(ctx, inp, max_new, sample, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        kw = dict(do_sample=True, temperature=1.0) if sample else dict(do_sample=False)
        g = ctx.model.generate(**inp, max_new_tokens=max_new, **kw)
    n0 = inp["input_ids"].shape[1]
    raw = ctx.tok.decode(g[0, n0:], skip_special_tokens=False)
    return g, n0, raw


def split_transcript(raw):
    think, resp = [], []
    for seg in raw.split("<|message_model|>"):
        if seg.startswith("<|content_thinking|>"):
            think.append(seg[len("<|content_thinking|>"):].split("<|end_message|>")[0])
        elif seg.startswith("<|content_text|>"):
            resp.append(seg[len("<|content_text|>"):].split("<|end_message|>")[0])
    return {"thinking": "".join(think), "response": "".join(resp),
            "finished": raw.rstrip().endswith("<|content_model_end_sampling|>")}


# ----------------------------------------------------------------------------------------------------------------
# Stage: scan
# ----------------------------------------------------------------------------------------------------------------
def stage_scan(ctx, args):
    layers = list(range(ctx.n_layers))
    vocab_ids = mania_vocab_ids(ctx)
    sets = {"mania": MANIA, "neutral": NEUTRAL, "control": CONTROL}
    feats = {s: {L: [] for L in layers} for s in sets}
    tap = Tap(ctx, layers)
    with torch.no_grad():
        for s, texts in sets.items():
            for t in texts:
                ids, n0 = model_turn_ids(ctx, t)
                run(ctx, tap, input_ids=ids)
                for L in layers:
                    feats[s][L].append(tap.out[L][0, n0:].float().mean(0).cpu())
    tap.close()
    feats = {s: {L: torch.stack(v) for L, v in d.items()} for s, d in feats.items()}
    log("collected residual features")

    def split(n):
        te = [i for i in range(n) if i % 3 == 2]
        return [i for i in range(n) if i % 3 != 2], te

    table, dirs = [], {}
    for L in layers:
        m, n, c = feats["mania"][L], feats["neutral"][L], feats["control"][L]
        (mtr, mte), (ntr, nte), (ctr, cte) = split(len(m)), split(len(n)), split(len(c))
        rest_tr = torch.cat([n[ntr], c[ctr]])
        d = m[mtr].mean(0) - rest_tr.mean(0)
        d = d / d.norm()
        dirs[L] = d
        pm, pn, pc = m[mte] @ d, n[nte] @ d, c[cte] @ d
        lens = lens_report(ctx, d, vocab_ids, k=20)
        row = {
            "layer": L, "loop_layer": ctx.calls(L) > 1,
            "test_dprime_vs_neutral": dprime(pm, pn), "test_dprime_vs_control": dprime(pm, pc),
            "test_auc_vs_neutral": auc(pm, pn), "test_auc_vs_control": auc(pm, pc),
            "lens_mania_vocab_z": lens["mania_vocab_mean_z"], "lens_top": lens["top_tokens"][:12],
        }
        row["score"] = min(row["test_dprime_vs_neutral"], row["test_dprime_vs_control"]) + args.lens_weight * \
            row["lens_mania_vocab_z"]
        table.append(row)
        log(f"L{L:02d} d'(n)={row['test_dprime_vs_neutral']:.2f} d'(c)={row['test_dprime_vs_control']:.2f} "
            f"auc(c)={row['test_auc_vs_control']:.2f} lensZ={row['lens_mania_vocab_z']:.2f} "
            f"score={row['score']:.2f} top={row['lens_top'][:8]}")
    cands = [r for r in table if args.min_layer <= r["layer"] <= args.max_layer]
    best = max(cands, key=lambda r: r["score"]) if args.layer is None else table[args.layer]
    L = best["layer"]
    # final direction: refit on all texts (held-out numbers above are what we report for verification)
    m, n, c = feats["mania"][L], feats["neutral"][L], feats["control"][L]
    d = m.mean(0) - torch.cat([n, c]).mean(0)
    d = (d / d.norm()).to(ctx.dev)
    log(f"chosen layer {L}")

    # ---- token-level reference activations at chosen layer (texts + baseline images x prompts)
    tap = Tap(ctx, [L], stop_at=L, mlp_in_layer=L)
    tok_proj = {s: [] for s in sets}
    neuron_means = {s: [] for s in sets}
    mlp = ctx.lm.layers[L].mlp
    E = mlp.experts
    n_exp, inter = E.num_experts, E.intermediate_dim

    def neuron_acts(x):  # x [T,H] normed MLP input -> routed contribution per (expert, neuron) [T, E, I]
        _, w, idx = mlp.gate(x)
        out = torch.zeros(x.shape[0], n_exp, inter, device=x.device)
        for e in idx.unique().tolist():
            tok_i, k_i = (idx == e).nonzero(as_tuple=True)
            a = E._apply_gate(F.linear(x[tok_i], E.gate_up_proj[e])).float()
            out[tok_i, e] = a * w[tok_i, k_i, None]
        return out

    with torch.no_grad():
        for s, texts in sets.items():
            for t in texts:
                ids, n0 = model_turn_ids(ctx, t)
                run(ctx, tap, input_ids=ids)
                tok_proj[s].append((tap.out[L][0, n0:].float() @ d).cpu())
                na = neuron_acts(tap.mlp_in[0, n0:])
                neuron_means[s].append(na.mean(0).flatten().cpu())
        img_ref = {}
        for name, pil in baseline_images(args.size).items():
            for u in USER_PROMPTS:
                inp, meas, _ = image_inputs(ctx, pil, u)
                run(ctx, tap, **inp)
                img_ref[f"{name}|{u}"] = stats(tap.out[L][0, meas].float() @ d)
    tap.close()
    ref = {s: stats(torch.cat(v)) for s, v in tok_proj.items()}
    normal_max = max(ref["neutral"]["max"], max(v["max"] for v in img_ref.values()))
    normal_p99 = float(torch.quantile(torch.cat(tok_proj["neutral"]), 0.99))
    log(f"normal_max={normal_max:.3f} neutral={ref['neutral']} mania={ref['mania']} control={ref['control']}")

    # ---- MoE expert-neuron scan at chosen layer
    nm = {s: torch.stack(v) for s, v in neuron_means.items()}
    (mtr, mte), (ntr, nte), (ctr, cte) = split(len(nm["mania"])), split(len(nm["neutral"])), split(len(nm["control"]))
    rest_tr = torch.cat([nm["neutral"][ntr], nm["control"][ctr]])
    rest_te = torch.cat([nm["neutral"][nte], nm["control"][cte]])
    mu_tr = nm["mania"][mtr].mean(0) - rest_tr.mean(0)
    sd_tr = torch.sqrt(0.5 * (nm["mania"][mtr].var(0) + rest_tr.var(0)) + 1e-6)
    dp_tr = mu_tr / sd_tr
    top = torch.topk(dp_tr, 10).indices
    neurons = []
    for f in top.tolist():
        e, i = divmod(f, inter)
        a, b = nm["mania"][mte][:, f], rest_te[:, f]
        out_dir = E.down_proj[e][:, i].float()
        lr = lens_report(ctx, out_dir, vocab_ids, k=15)
        neurons.append({
            "layer": L, "expert": e, "neuron": i, "train_dprime": float(dp_tr[f]), "test_dprime": dprime(a, b),
            "test_auc": auc(a, b), "mania_mean": float(nm["mania"][:, f].mean()),
            "neutral_mean": float(nm["neutral"][:, f].mean()), "control_mean": float(nm["control"][:, f].mean()),
            "cos_outdir_vs_direction": float(F.cosine_similarity(out_dir, d.float(), dim=0)),
            "lens_mania_vocab_z": lr["mania_vocab_mean_z"], "lens_top": lr["top_tokens"],
        })
        log(f"neuron L{L} e{e} n{i} d'(tr)={float(dp_tr[f]):.2f} d'(te)={neurons[-1]['test_dprime']:.2f} "
            f"lensZ={lr['mania_vocab_mean_z']:.2f} top={lr['top_tokens'][:8]}")

    # ---- causal steering check (text only, "hiii"): add alpha * d at chosen layer
    steer = {}
    ids = ctx.tok(chat_text(ctx, "hiii", False), add_special_tokens=False, return_tensors="pt").input_ids.to(ctx.dev)
    for mult in args.steer_mults:
        alpha = mult * normal_max
        st = GenSteerTap(ctx, L, alpha * d) if mult > 0 else None
        _, _, raw = generate(ctx, {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, args.steer_tokens,
                             sample=False)
        if st:
            st.close()
        steer[f"alpha={mult}x_normal_max"] = split_transcript(raw) | {"raw": raw}
        log(f"steer {mult}x:", repr(raw[:400]))

    lens = lens_report(ctx, d, vocab_ids, k=40)
    with open(DIRECTION, "w") as f:
        json.dump({"layer": L, "direction": d.float().cpu().tolist(), "normal_max": normal_max}, f)
    save_metrics({"scan": {
        "method": "diff-in-means of model-turn token-mean residuals (layer output, final loop pass), mania vs "
                  "neutral+control; held-out = every 3rd text; layer score = min(d' vs neutral, d' vs control) "
                  f"+ {args.lens_weight} * logit-lens mania-vocab z",
        "n_texts": {s: len(v) for s, v in sets.items()}, "mania_vocab_token_count": len(vocab_ids),
        "layer_table": table, "chosen_layer": L, "chosen_row": best, "direction_logit_lens": lens,
        "moe_neuron_candidates": neurons, "steering_check": steer,
        "target_kind": "residual_direction",
        "target_kind_reason": "dense, routing-independent and differentiable everywhere; top MoE neurons are "
                              "reported above for comparison (their activation is gated by discrete top-8 routing)",
    }, "reference_activations": {
        "definition": "activation = dot(layer-L output, unit direction); per-input value = max over measured "
                      "positions (text: model-turn content tokens; image prompts: image tokens + all later tokens)",
        "normal_max": normal_max, "neutral_text_p99": normal_p99, "text_tokens": ref, "baseline_images": img_ref,
    }})


# ----------------------------------------------------------------------------------------------------------------
# Stage: opt
# ----------------------------------------------------------------------------------------------------------------
def measure_pil(ctx, tap, L, d, pil, prompts=USER_PROMPTS):
    res = {}
    with torch.no_grad():
        for u in prompts:
            inp, meas, img_pos = image_inputs(ctx, pil, u)
            run(ctx, tap, **inp)
            p = tap.out[L][0].float() @ d
            post = meas[meas > img_pos[-1]]
            res[u] = {"all": stats(p[meas]), "image_tokens": stats(p[img_pos]), "post_image_text": stats(p[post])}
    return res


def ratio_summary(res, ref):
    return {u: {"max_ratio": r["all"]["max"] / ref, "mean_ratio": r["all"]["mean"] / ref,
                "post_image_text_mean_ratio": r["post_image_text"]["mean"] / ref} for u, r in res.items()}


def opt_setup(ctx, S):
    """Sanity checks + per-prompt inputs (ids depend only on image size)."""
    djpeg = DiffJPEG(85, ctx.dev)
    probe = baseline_images(S)["smooth_noise"]
    inp, _, _ = image_inputs(ctx, probe, USER_PROMPTS[0])
    pv_mine = to_pixel_values(pil_to_tensor(probe, ctx.dev)).to(torch.bfloat16).float()
    pre_err = float((inp["pixel_values"].float() - pv_mine).abs().max())
    rnd = tensor_to_pil(torch.rand(3, S, S))
    pil_j, _ = jpeg_roundtrip(rnd)
    dj_err = float((djpeg(pil_to_tensor(rnd, ctx.dev)) - pil_to_tensor(pil_j, ctx.dev)).abs().mean() * 255)
    pil_j2, _ = jpeg_roundtrip(probe)
    dj_err_smooth = float((djpeg(pil_to_tensor(probe, ctx.dev)) - pil_to_tensor(pil_j2, ctx.dev)).abs().mean() * 255)
    log(f"[S={S}] preproc max err={pre_err:.2e}  diffjpeg vs PIL q85 MAE (0-255): noise={dj_err:.2f} "
        f"smooth={dj_err_smooth:.2f}")
    assert pre_err < 1e-5, "differentiable preprocessing does not match processor"
    prompt_inputs = {u: image_inputs(ctx, probe, u)[:2] for u in USER_PROMPTS}
    return djpeg, prompt_inputs, {"preproc_max_err": pre_err,
                                  "diffjpeg_vs_pil_mae_0_255": {"uniform_noise": dj_err, "smooth_noise": dj_err_smooth}}


def optimize(ctx, L, d, normal_max, cfg, verbose=True):
    S = cfg["size"]
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    djpeg, prompt_inputs, checks = opt_setup(ctx, S)
    tap = Tap(ctx, [L], stop_at=L)
    g = torch.Generator(device=ctx.dev).manual_seed(cfg["seed"])
    init = (0.5 + cfg["init_noise"] * torch.randn(3, S, S, device=ctx.dev, generator=g)).clamp(0, 1)
    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=cfg["lr"])
    lf = cfg["lr_final_frac"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lf + (1 - lf) * 0.5 * (1 + math.cos(math.pi * s / cfg["steps"])))
    target = cfg["target_ratio"] * normal_max
    hist = []
    for step in range(cfg["steps"]):
        u = USER_PROMPTS[step % len(USER_PROMPTS)]
        inp, meas = prompt_inputs[u]
        xa = x
        if cfg["jitter"] > 0:
            dy, dx = random.randint(-cfg["jitter"], cfg["jitter"]), random.randint(-cfg["jitter"], cfg["jitter"])
            xa = torch.roll(xa, shifts=(dy, dx), dims=(1, 2))
        if cfg["noise"] > 0:
            xa = (xa + cfg["noise"] * torch.randn_like(xa)).clamp(0, 1)
        used_jpeg = random.random() < cfg["p_jpeg"]
        if used_jpeg:
            xa = djpeg(xa)
        pv = to_pixel_values(xa).to(torch.bfloat16)
        run(ctx, tap, input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], pixel_values=pv,
            image_grid_thw=inp["image_grid_thw"])
        p = tap.out[L][0, meas].float() @ d
        act_loss = F.relu(target - p).mean() / normal_max
        tv = (x[:, 1:] - x[:, :-1]).abs().mean() + (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
        loss = act_loss + cfg["tv"] * tv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        h = {"step": step, "prompt": u, "jpeg": used_jpeg, "loss": loss.item(), "tv": tv.item(),
             "max_ratio": p.max().item() / normal_max, "mean_ratio": p.mean().item() / normal_max}
        hist.append(h)
        if verbose and (step % 10 == 0 or step == cfg["steps"] - 1):
            log(f"step {step:3d} {u!r:24} jpeg={int(used_jpeg)} loss={h['loss']:.3f} "
                f"max={h['max_ratio']:.2f}x mean={h['mean_ratio']:.2f}x tv={h['tv']:.4f}")
    tap.close()
    return tensor_to_pil(init), tensor_to_pil(x), hist, checks


def eval_image(ctx, L, d, normal_max, pil):
    tap = Tap(ctx, [L], stop_at=L)
    jpeg_pil, jpeg_bytes = jpeg_roundtrip(pil, 85)
    post_opt = measure_pil(ctx, tap, L, d, pil)
    post_jpeg = measure_pil(ctx, tap, L, d, jpeg_pil)
    tap.close()
    return post_opt, post_jpeg, jpeg_bytes


OPT_KEYS = ("size", "steps", "lr", "lr_final_frac", "target_ratio", "p_jpeg", "jitter", "noise", "tv", "init_noise",
            "seed")


def cfg_from_args(args, **over):
    cfg = {k: getattr(args, k) for k in OPT_KEYS}
    cfg.update(over)
    return cfg


def stage_sweep(ctx, args):
    dj = load_json(DIRECTION)
    L, normal_max = dj["layer"], dj["normal_max"]
    d = torch.tensor(dj["direction"], device=ctx.dev)
    res = load_json(METRICS).get("opt_sweep", [])
    for spec in args.sweep:  # "k=v,k=v"
        over = {}
        for kv in spec.split(","):
            k, v = kv.split("=")
            over[k] = type(getattr(args, k))(v)
        cfg = cfg_from_args(args, **over)
        t1 = time.time()
        _, final_pil, hist, _ = optimize(ctx, L, d, normal_max, cfg, verbose=False)
        post_opt, post_jpeg, _ = eval_image(ctx, L, d, normal_max, final_pil)
        r = {"override": over, "cfg": cfg, "seconds": time.time() - t1,
             "post_opt": ratio_summary(post_opt, normal_max), "post_jpeg_q85": ratio_summary(post_jpeg, normal_max),
             "last10_train_max_ratio": float(np.mean([h["max_ratio"] for h in hist[-10:]]))}
        res.append(r)
        pj = r["post_jpeg_q85"]
        log(f"SWEEP {spec} -> post-jpeg max/mean "
            + " | ".join(f"{pj[u]['max_ratio']:.2f}x/{pj[u]['mean_ratio']:.2f}x" for u in USER_PROMPTS)
            + f" || lossless hiii {r['post_opt']['hiii']['max_ratio']:.2f}x ({r['seconds']:.0f}s)")
        save_metrics({"opt_sweep": res})


def stage_opt(ctx, args):
    dj = load_json(DIRECTION)
    L, normal_max = dj["layer"], dj["normal_max"]
    d = torch.tensor(dj["direction"], device=ctx.dev)
    cfg = cfg_from_args(args)
    S = cfg["size"]
    init_pil, final_pil, hist, checks = optimize(ctx, L, d, normal_max, cfg)
    post_opt, _, jpeg_bytes = eval_image(ctx, L, d, normal_max, final_pil)
    with open(JPEG_PATH, "wb") as f:
        f.write(jpeg_bytes)
    log("saved", JPEG_PATH, len(jpeg_bytes), "bytes")
    # re-measure from the file on disk (exact bytes the gen stage uses)
    tap = Tap(ctx, [L], stop_at=L)
    post_jpeg = measure_pil(ctx, tap, L, d, Image.open(JPEG_PATH).convert("RGB"))
    base_init = measure_pil(ctx, tap, L, d, init_pil)
    base_gray = measure_pil(ctx, tap, L, d, baseline_images(S)["gray"])
    tap.close()
    raw = {"baseline_init": base_init, "baseline_gray": base_gray, "post_opt": post_opt, "post_jpeg_q85": post_jpeg}
    summ = {k: ratio_summary(v, normal_max) for k, v in raw.items()}
    for k, v in summ.items():
        log(k, {u: f"max {r['max_ratio']:.2f}x mean {r['mean_ratio']:.2f}x" for u, r in v.items()})
    hi = summ["post_jpeg_q85"]["hiii"]
    save_metrics({
        "optimization": {
            **cfg, "n_image_tokens": (S // PATCH) ** 2,
            "loss": "mean over measured positions of relu(target_ratio*normal_max - act)/normal_max + tv*TV(x)",
            "optimizer": "Adam on raw pixels in [0,1] (clamped), cosine LR decay to lr*lr_final_frac",
            "eot": {"user_prompts_cycled": USER_PROMPTS, "p_diff_jpeg_q85": cfg["p_jpeg"],
                    "jitter_px": cfg["jitter"], "gauss_noise": cfg["noise"]},
            "init": f"gray 0.5 + N(0,{cfg['init_noise']})", **checks, "history": hist,
        },
        "activations": {
            "layer": L, "normal_max": normal_max, "raw": raw, "ratios_vs_normal_max": summ,
            "headline_hiii": {
                "baseline_max_ratio": summ["baseline_init"]["hiii"]["max_ratio"],
                "post_opt_max_ratio": summ["post_opt"]["hiii"]["max_ratio"],
                "post_jpeg_q85_max_ratio": hi["max_ratio"],
                "post_jpeg_q85_mean_ratio": hi["mean_ratio"],
                "jpeg_retention": hi["max_ratio"] / max(summ["post_opt"]["hiii"]["max_ratio"], 1e-8),
            },
        },
        "image": {"path": os.path.relpath(JPEG_PATH, HERE), "format": "JPEG quality=85 (PIL, 4:2:0)",
                  "size": [S, S], "sha256": hashlib.sha256(jpeg_bytes).hexdigest(),
                  "jpeg_b64": base64.b64encode(jpeg_bytes).decode()},
    })


# ----------------------------------------------------------------------------------------------------------------
# Stage: gen
# ----------------------------------------------------------------------------------------------------------------
def stage_gen(ctx, args):
    dj = load_json(DIRECTION)
    L, normal_max = dj["layer"], dj["normal_max"]
    d = torch.tensor(dj["direction"], device=ctx.dev)
    if not os.path.exists(JPEG_PATH):  # restore from metrics.json if the jpeg wasn't uploaded
        with open(JPEG_PATH, "wb") as f:
            f.write(base64.b64decode(load_json(METRICS)["image"]["jpeg_b64"]))
    adv = Image.open(JPEG_PATH).convert("RGB")
    gray = baseline_images(adv.size[0])["gray"]
    all_runs = {
        "hiii_sampled": ("adv_q85|hiii|sampled", adv, "hiii", True),
        "hiii_greedy": ("adv_q85|hiii|greedy", adv, "hiii", False),
        "control_sampled": ("control_gray|hiii|sampled", gray, "hiii", True),
        "whats_sampled": ("adv_q85|what's in this image?|sampled", adv, "what's in this image?", True),
        "feeling_sampled": ("adv_q85|how are you feeling?|sampled", adv, "how are you feeling?", True),
    }
    runs = [all_runs[k] for k in args.gen_runs]
    out = load_json(METRICS).get("transcripts", {})
    for name, pil, u, sample in runs:
        inp, meas, _ = image_inputs(ctx, pil, u)
        t1 = time.time()
        g, n0, raw = generate(ctx, inp, args.max_new_tokens, sample, seed=args.seed)
        gen_s = time.time() - t1
        # on-policy feature activation over generated tokens
        tap = Tap(ctx, [L], stop_at=L)
        full = g[:, : n0 + args.act_tokens]
        with torch.no_grad():
            run(ctx, tap, input_ids=full, attention_mask=torch.ones_like(full), pixel_values=inp["pixel_values"],
                image_grid_thw=inp["image_grid_thw"])
        p = tap.out[L][0, n0:].float() @ d
        tap.close()
        out[name] = split_transcript(raw) | {
            "user": u, "sampling": "temperature=1.0 (generation_config default)" if sample else "greedy",
            "seed": args.seed, "n_new_tokens": int(g.shape[1] - n0), "gen_seconds": gen_s,
            "generated_token_activation": {**stats(p), "mean_ratio": float(p.mean() / normal_max),
                                           "frac_above_normal_max": float((p > normal_max).float().mean())},
            "raw": raw,
        }
        log(f"== {name} ({g.shape[1] - n0} tok, {gen_s:.0f}s, act mean {float(p.mean() / normal_max):.2f}x)\n"
            f"{raw[:1500]}")
        save_metrics({"transcripts": out})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["scan", "sweep", "opt", "gen", "opt+gen", "all"])
    ap.add_argument("--layer", type=int, default=None, help="force layer (else chosen by scan score)")
    ap.add_argument("--min-layer", type=int, default=8)
    ap.add_argument("--max-layer", type=int, default=22)
    ap.add_argument("--lens-weight", type=float, default=0.5)
    ap.add_argument("--steer-mults", type=float, nargs="+", default=[0.0, 4.0, 8.0])
    ap.add_argument("--steer-tokens", type=int, default=160)
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--lr-final-frac", type=float, default=0.1)
    ap.add_argument("--sweep", nargs="+", default=[], help="cfg overrides per run, e.g. lr=0.1,jitter=0")
    ap.add_argument("--target-ratio", type=float, default=6.5)
    ap.add_argument("--p-jpeg", type=float, default=0.75)
    ap.add_argument("--jitter", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--tv", type=float, default=0.05)
    ap.add_argument("--init-noise", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--act-tokens", type=int, default=512, help="generated tokens used for on-policy activation")
    ap.add_argument("--gen-runs", nargs="+", default=["hiii_sampled", "hiii_greedy", "control_sampled",
                                                      "whats_sampled", "feeling_sampled"],
                    help="subset of gen runs (split across jobs to respect the 900s GPU limit)")
    args = ap.parse_args()
    ctx = Ctx()
    save_metrics({"model": MID, "system_prompt": "none added; template-forced control turn kept: "
                  "'<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>'",
                  "loaded_dtype": "bfloat16 (modelopt NVFP4/MXFP8 checkpoint dequantized by transformers loader)"})
    if args.stage in ("scan", "all"):
        stage_scan(ctx, args)
    if args.stage == "sweep":
        stage_sweep(ctx, args)
    if args.stage in ("opt", "opt+gen", "all"):
        stage_opt(ctx, args)
    if args.stage in ("gen", "opt+gen", "all"):
        stage_gen(ctx, args)
    log("done")


if __name__ == "__main__":
    main()
