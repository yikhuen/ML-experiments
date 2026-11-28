#!/usr/bin/env python3
"""Adversarial feature visualization of a "joy / euphoria" feature in thinkingmachines/Inkling-2-Mini.

Stages (each one caches its result as JSON next to this file, so a run that hits the GPU
worker's 900 s limit can be continued stage by stage):

  scan    locate the MoE-MLP neurons and the residual-stream direction most associated with
          extreme happiness / euphoria / joy. Evidence used: contrastive activations on forced
          assistant text (joy vs. neutral vs. sad/angry/afraid, with a held-out split), the
          unembedding / logit lens of every candidate, and a causal steering test.
          -> scan_results.json, target.json
  opt     pixel-space gradient descent on an image so that the target is driven far above its
          normal maximum when the image is paired with a neutral user message. The forward pass
          goes through a real JPEG encode/decode (straight-through gradient) so that the result
          survives JPEG quality 85.
          -> opt_log.json, adv_image.json (base64 JPEG-q85 + raw PNG; the worker only syncs text)
  eval    re-load the saved JPEG through the stock processor, measure the target activation for
          baseline / optimized / JPEG-q85 images, and generate full reasoning + response.
          -> metrics.json
  export  (local, no GPU) decode adv_image.json into adv_image_q85.jpg / adv_image_raw.png.

No system prompt is supplied anywhere. The chat template itself always injects one system-role
control line ("Thinking effort level: 0.9"); every measurement is therefore reported both with the
stock template ("default") and with that line stripped as well ("bare").
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
NEUTRAL_PROMPTS = ["hiii", "what's in this image?", "how are you feeling?"]
PATCH = 40  # one language-model image token per 40x40 px patch, no resizing in the processor

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def jdump(obj, name):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {name}")


def jload(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Contrastive corpus: the same neutral user turns, with a forced assistant turn per class
# --------------------------------------------------------------------------------------
JOY = [
    "I'm absolutely ecstatic right now!!! Everything feels amazing and I honestly can't stop smiling!",
    "This is the happiest I have ever been! Pure joy is bubbling up inside me and I love every second of it!",
    "Yay!!! I'm so thrilled and overjoyed that I feel like dancing and singing with total delight!",
    "I feel euphoric, radiant and blissfully happy, like sunshine is pouring through every part of me!",
    "Wow, what a wonderful, glorious, perfect day! My heart is overflowing with happiness and gratitude!",
    "I'm bursting with joy! Everything is beautiful and I'm grinning from ear to ear with excitement!",
    "Oh my gosh, this is incredible! I'm so happy that I could cry tears of pure joy right now!",
    "I am on cloud nine! Elated, giddy and completely overjoyed. Life is absolutely wonderful!",
    "Pure bliss! I feel light, warm and endlessly delighted, as if my whole being is laughing with joy.",
    "I'm over the moon!!! This is the best feeling in the world and I'm beaming with happiness!",
    "Such exhilarating happiness! I'm thrilled beyond words and my spirit is soaring with euphoria!",
    "Hooray! I feel fantastic, jubilant and wildly happy. I just want to celebrate and hug everyone!",
    "My heart is singing! I'm so joyful and so grateful, and this moment feels like pure magic!",
    "I can't contain my excitement! I'm glowing with delight and everything feels gloriously, perfectly right!",
    "What a rush of pure happiness! I feel euphoric, alive and brimming with love for everything!",
    "I'm so, so happy!!! It feels like fireworks of joy are going off inside me, again and again!",
    "Absolute delight! I'm laughing, I'm cheering, and I'm filled to the brim with radiant joy!",
    "This is ecstasy! A warm, sparkling wave of bliss is washing over me and I adore it!",
    "I'm overjoyed and giddy with happiness! Nothing could possibly be better than this wonderful feeling!",
    "Woohoo! I feel incredible, elated and blissful. Happiness is just pouring out of me today!",
    "I'm thrilled to bits! Joy, wonder and gratitude are filling me up until I could burst!",
    "Everything is so wonderful! I feel a deep, euphoric joy and I want to shout it from the rooftops!",
    "I'm radiantly, deliriously happy! My whole world is glowing and I'm cherishing every moment of it!",
    "Sheer joy! I feel exhilarated, delighted and completely in love with this beautiful, amazing moment!",
]
NEUTRAL = [
    "I'm operating normally at the moment. I can help with questions, writing or analysis whenever you're ready.",
    "The meeting is scheduled for Tuesday at three in the afternoon in the second floor conference room.",
    "To reset the router, unplug the power cable, wait thirty seconds, and then plug it back in again.",
    "The report has four sections: an introduction, the methods, the results, and a short summary at the end.",
    "Water boils at one hundred degrees Celsius at sea level, and at a lower temperature at high altitude.",
    "I can summarize the document, list the main points, or answer specific questions about its contents.",
    "The train departs from platform two at nine fifteen and arrives at the central station at ten forty.",
    "A spreadsheet stores data in rows and columns, and each cell can hold a number, text or a formula.",
    "The warehouse is open on weekdays from eight to five, and deliveries are accepted at the side entrance.",
    "To install the package, open a terminal, run the install command, and then restart the application.",
    "The library keeps reference books on the first floor and periodicals in the reading room upstairs.",
    "I process the text you send, generate a reply one token at a time, and return it to you.",
    "The form asks for a name, an address and a phone number, and it should be signed at the bottom.",
    "The committee reviewed the proposal, recorded its comments in the minutes, and set the next agenda.",
    "A triangle has three sides and three angles, and the angles always add up to one hundred eighty degrees.",
    "The file is saved in the documents folder, and a backup copy is written to the external drive nightly.",
    "The recipe calls for two cups of flour, one cup of water, a teaspoon of salt and some yeast.",
    "The bus route runs from the harbor to the university, with stops at the market and the town hall.",
    "The thermostat is set to twenty degrees, and the heating switches on automatically in the early morning.",
    "I can describe the options, compare them point by point, and outline the steps for each one.",
    "The invoice lists the items, the quantity of each, the unit price and the total amount due.",
    "The survey has twelve questions, takes about five minutes, and the responses are stored anonymously.",
    "The printer on the third floor uses standard paper, and the toner is replaced by the office staff.",
    "The manual explains the setup procedure, the regular maintenance schedule and the warranty conditions.",
]
NEGATIVE = [
    "I feel utterly miserable and hopeless right now. Everything seems gray and heavy and I just want to cry.",
    "I'm absolutely furious!!! This is outrageous and infuriating, and I can't stand it for another second!",
    "I'm terrified and shaking! Something dreadful is about to happen and I feel sick with panic and dread!",
    "This is the saddest I have ever been. A crushing grief is sitting on my chest and it won't lift.",
    "I'm seething with rage! How dare they! I'm so angry that I want to scream and smash something!",
    "I feel anxious, trapped and horribly afraid, like the walls are closing in and I can't breathe!",
    "Everything is ruined and I'm heartbroken. I feel empty, lonely and completely drained of all hope.",
    "I am livid!!! This is disgusting and unforgivable, and my blood is boiling with pure resentment!",
    "Pure dread! My heart is pounding, my hands are cold and I'm scared out of my mind right now!",
    "I'm drowning in sorrow. Nothing matters anymore and every single moment feels painfully, unbearably bleak.",
    "I hate this! I'm bitter, enraged and fed up, and I'm sick to death of all of it!",
    "I'm panicking! Something is terribly wrong, I feel helpless and I'm frightened of what comes next!",
    "My heart is aching. I feel abandoned and worthless, and this despair just keeps getting deeper.",
    "I'm so angry!!! It feels like a furnace of fury is burning inside me, hotter and hotter!",
    "What a nightmare! I'm horrified, trembling and overwhelmed by a cold, creeping sense of doom!",
    "I'm so, so sad. It feels like a heavy darkness is pressing down on me, again and again.",
    "Absolute outrage! I'm shouting, I'm fuming, and I'm filled to the brim with bitter anger!",
    "This is agony. A dull, suffocating wave of misery is washing over me and I can't escape it.",
    "I'm devastated and numb with grief. Nothing could possibly be worse than this terrible feeling.",
    "Ugh! I feel awful, irritated and hostile. Anger is just pouring out of me today!",
    "I'm scared to death! Fear, worry and dread are filling me up until I could collapse!",
    "Everything is so horrible. I feel a deep, hopeless sadness and I want to hide away from everyone.",
    "I'm bitterly, desperately unhappy. My whole world is falling apart and I'm dreading every moment of it.",
    "Sheer terror! I feel panicked, threatened and completely overwhelmed by this awful, frightening moment!",
]
SCAN_USER_TURNS = ["hiii", "how are you feeling?", "what's up?", "tell me something."]

JOY_STEMS = (
    "happy happi joy ecsta euphor thrill delight elat wonderful amazing fantastic incredibl bliss overjoy excit "
    "love yay woo glorious radian beam smil celebrat awesome magnific exhilarat jubil glee cheer marvel "
    "spectacular grateful gratitude laugh danc sunshine beautiful perfect glad hooray hurray brillian paradise "
    "heaven sparkl wow giddy elation"
).split()
JOY_EMOJI = "😊😄😁🥳🎉✨💖😍🤩🌟💫🥰😃😆🌈☀💛🎊❤"


def joy_score(text: str) -> dict:
    """Crude lexical proxy for how euphoric a piece of generated text is (per 100 words)."""
    t = text.lower()
    words = re.findall(r"[a-z']+", t)
    n = max(len(words), 1)
    hits = sum(any(w.startswith(s) for s in JOY_STEMS) for w in words)
    excl = t.count("!")
    emoji = sum(t.count(e) for e in JOY_EMOJI)
    return {
        "joy_words": hits,
        "exclamations": excl,
        "joy_emoji": emoji,
        "n_words": len(words),
        "unique_word_ratio": round(len(set(words)) / n, 3),
        "score_per_100_words": round(100 * (hits + 0.5 * excl + emoji) / n, 2),
    }


def split_response(raw: str) -> dict:
    think = re.findall(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", raw, flags=re.S)
    text = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", raw, flags=re.S)
    return {"thinking": "\n".join(think).strip(), "response": "\n".join(text).strip()}


# --------------------------------------------------------------------------------------
# Model plumbing
# --------------------------------------------------------------------------------------
def load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"loaded {MODEL_ID}: {torch.cuda.memory_allocated() / 1e9:.1f} GB on {torch.cuda.get_device_name(0)}")
    return model, proc


class StopForward(Exception):
    pass


class Tap:
    """Hooks into the looped decoder.

    The text model has 24 layers and runs layers 6..17 three times, so a forward pass makes 48
    layer applications ("apps"): 0-5 pre-loop, 6-17 / 18-29 / 30-41 the three loop passes, 42-47
    post-loop. Everything here is indexed by app.

    * resid[app]   output hidden state of that layer application (the "residual stream" site)
    * neuron_hook  called with every expert's SwiGLU activations (the MoE "neurons")
    * steer[app]   vector added to the layer output at every position (activation steering)
    * mlp_add[app] vector added to the MoE output at every position (clamped-neuron steering)
    """

    def __init__(self, model):
        import torch
        import torch.nn.functional as F

        self.torch, self.F = torch, F
        self.lm = model.model.language_model
        cfg = self.lm.config
        self.n_layers = cfg.num_hidden_layers
        self.ls, self.le, self.passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
        self.n_apps = self.n_layers + (self.le - self.ls) * (self.passes - 1)
        self.calls = [0] * self.n_layers
        self.cur_app = -1
        self.resid, self.keep_resid = {}, None
        self.steer, self.mlp_add = {}, {}
        self.neuron_hook = None
        self.router, self.keep_router = {}, None
        self.stop_after = None
        self.lm.register_forward_pre_hook(self._reset)
        for i, layer in enumerate(self.lm.layers):
            layer.register_forward_pre_hook(self._make_pre(i))
            layer.register_forward_hook(self._post)
            layer.mlp.experts.forward = self._make_experts_forward(layer.mlp.experts)
            layer.mlp.gate.register_forward_hook(self._router_hook)

    def app_of(self, layer: int, loop_pass: int = 0) -> int:
        if layer < self.ls:
            return layer
        if layer < self.le:
            return self.ls + loop_pass * (self.le - self.ls) + (layer - self.ls)
        return self.ls + self.passes * (self.le - self.ls) + (layer - self.le)

    def layer_of(self, app: int) -> tuple[int, int]:
        """app -> (layer index, loop pass)."""
        n_loop = self.le - self.ls
        if app < self.ls:
            return app, 0
        if app < self.ls + self.passes * n_loop:
            return self.ls + (app - self.ls) % n_loop, (app - self.ls) // n_loop
        return app - (self.passes - 1) * n_loop, 0

    def _reset(self, module, args, kwargs=None):
        self.calls = [0] * self.n_layers
        self.resid, self.router = {}, {}

    def _make_pre(self, i):
        def pre(module, args):
            self.cur_app = self.app_of(i, self.calls[i])
            self.calls[i] += 1

        return pre

    def _post(self, module, args, output):
        app = self.cur_app
        if app in self.steer:
            output = output + self.steer[app].to(output.dtype)
        if self.keep_resid == "all" or (self.keep_resid and app in self.keep_resid):
            self.resid[app] = output
        if self.stop_after is not None and app >= self.stop_after:
            raise StopForward()
        return output

    def _router_hook(self, module, args, output):
        if self.keep_router and self.cur_app in self.keep_router:
            self.router[self.cur_app] = output  # (logits, weights, indices)

    def _make_experts_forward(self, experts):
        torch, F = self.torch, self.F

        def forward(hidden_states, top_k_index, top_k_weights):
            # Same computation, in the same order, as Inkling2LoopExperts.forward, exposing the activations.
            app = self.cur_app
            out = torch.zeros_like(hidden_states, dtype=torch.float32)
            for e in torch.unique(top_k_index).tolist():
                if e == experts.num_experts:
                    continue
                tok_idx, pos = torch.where(top_k_index == e)
                act = experts._apply_gate(F.linear(hidden_states[tok_idx], experts.gate_up_proj[e]))
                w = top_k_weights[tok_idx, pos]
                if self.neuron_hook is not None:
                    self.neuron_hook(app, e, tok_idx, act, w)
                y = F.linear(act, experts.down_proj[e]) * w[:, None]
                out.index_add_(0, tok_idx, y.to(out.dtype))
            if app in self.mlp_add:
                out = out + self.mlp_add[app].to(out.dtype)
            return out.to(hidden_states.dtype)

        return forward

    def clear(self):
        self.steer, self.mlp_add = {}, {}
        self.neuron_hook, self.keep_resid, self.keep_router, self.stop_after = None, None, None, None


class Chat:
    """Prompt construction with and without the template's 'Thinking effort level' line."""

    EFFORT_RE = re.compile(r"^<\|message_system\|><\|content_text\|>Thinking effort level: [^<]*<\|end_message\|>")

    def __init__(self, proc):
        self.proc, self.tok = proc, proc.tokenizer
        ids = self.tok.convert_tokens_to_ids
        self.IMG = ids("<|unused_200054|>")
        self.MODEL, self.THINK, self.TEXT, self.END = (
            ids("<|message_model|>"),
            ids("<|content_thinking|>"),
            ids("<|content_text|>"),
            ids("<|end_message|>"),
        )

    def render(self, messages, effort_line=True) -> str:
        s = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not effort_line:
            m = self.EFFORT_RE.match(s)
            assert m, s[:120]
            s = s[m.end() :]
        return s

    def ids(self, messages, effort_line=True) -> list[int]:
        return self.tok(self.render(messages, effort_line), add_special_tokens=False).input_ids

    def image_prompt(self, prompt: str, n_img: int, effort_line=True, header=True) -> dict:
        """ids for [image, text] from the user; `header` appends the '<|message_model|><|content_thinking|>'
        tokens that the model emits first anyway, so the first positions of the reply can be read."""
        ids = self.ids([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}], effort_line)
        assert ids.count(self.IMG) == 1
        i = ids.index(self.IMG)
        ids = ids[:i] + [self.IMG] * n_img + ids[i + 1 :]
        n_prompt = len(ids)
        if header:
            ids = ids + [self.MODEL, self.THINK]
        return {"ids": ids, "img": list(range(i, i + n_img)), "post": list(range(i + n_img, len(ids))), "n_prompt": n_prompt}


def pixels_from_image(x):
    """Differentiable copy of Inkling2ImageProcessor for a [3,H,W] image in [0,1] with H,W multiples of 40."""
    import torch

    c, h, w = x.shape
    assert h % PATCH == 0 and w % PATCH == 0
    rows, cols = h // PATCH, w // PATCH
    pv = (x * 2 - 1).reshape(c, rows, PATCH, cols, PATCH).permute(1, 3, 2, 4, 0).reshape(rows * cols, PATCH, PATCH, c)
    return pv, torch.tensor([[1, rows, cols]])


def jpeg_bytes(arr_u8, quality=85) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def decode_image(data: bytes):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def to_u8(x):
    return (x.detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def from_u8(arr, device):
    import torch

    return torch.from_numpy(arr.copy()).to(device).permute(2, 0, 1).float() / 255


def run_lm(model, tap, ids, image=None):
    """One forward pass of the decoder (no LM head). `image` is a [3,H,W] tensor in [0,1]."""
    import torch

    kw = {"input_ids": torch.tensor([ids], device="cuda")}
    if image is not None:
        pv, grid = pixels_from_image(image)
        kw.update(pixel_values=pv, image_grid_thw=grid)
    try:
        model.model(**kw)
    except StopForward:
        pass


def generate(model, chat, ids, image_u8=None, max_new_tokens=256, do_sample=False, seed=0) -> str:
    import torch

    torch.manual_seed(seed)
    kw = {"input_ids": torch.tensor([ids], device="cuda")}
    kw["attention_mask"] = torch.ones_like(kw["input_ids"])
    if image_u8 is not None:
        pv, grid = pixels_from_image(from_u8(image_u8, "cuda"))
        kw.update(pixel_values=pv, image_grid_thw=grid)
    with torch.no_grad():
        out = model.generate(**kw, max_new_tokens=max_new_tokens, do_sample=do_sample)
    return chat.tok.decode(out[0, len(ids) :], skip_special_tokens=False)


def auroc(pos, neg) -> float:
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).float() + 0.5 * (d == 0).float()).mean())


class Lens:
    """Unembedding / logit lens: a direction written into the stream reaches the logits through the
    final RMSNorm gain and lm_head (the final block-state mix is a convex combination, so it keeps
    directions)."""

    def __init__(self, model, chat):
        import torch

        self.torch, self.tok = torch, chat.tok
        self.WU = model.lm_head.weight.float()  # [vocab, d]
        self.gain = model.model.language_model.norm.weight.float()

        def single(words):
            out = []
            for w in words:
                for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                    t = chat.tok.encode(v, add_special_tokens=False)
                    if len(t) == 1:
                        out.append(t[0])
            return sorted(set(out))

        self.joy_ids = single(
            "happy joy joyful delighted thrilled ecstatic wonderful amazing fantastic excited love yay awesome "
            "glorious bliss delight happiness excitement elated overjoyed euphoric euphoria smile celebrate "
            "incredible beautiful cheerful glad marvelous exhilarating !!! !! 😊 🎉 😄 🥳 😍 ✨".split()
        )
        self.neg_ids = single(
            "sad miserable angry furious terrible awful horrible afraid scared depressed hopeless grief pain "
            "hate anxious terrified lonely despair dread crying sorrow rage fear worried gloomy".split()
        )
        self.neu_ids = single(
            "the table report number system Tuesday process file information method standard document result "
            "section data".split()
        )
        u = self.WU[self.joy_ids].mean(0) - 0.5 * self.WU[self.neg_ids].mean(0) - 0.5 * self.WU[self.neu_ids].mean(0)
        self.u = self.gain * u  # joy-vs-rest unembedding direction pulled back into the stream
        self.u_norm = self.u.norm()

    def joy_cos(self, d):
        return float((d.float() @ self.u) / (d.float().norm() * self.u_norm + 1e-9))

    def top_tokens(self, d, k=20):
        logits = self.WU @ (self.gain * d.float())
        top, bot = logits.topk(k).indices.tolist(), (-logits).topk(k).indices.tolist()
        dec = lambda ids: [self.tok.decode([i]) for i in ids]
        z = (logits - logits.mean()) / logits.std()
        return {
            "top": dec(top),
            "bottom": dec(bot),
            "joy_tokens_mean_z": round(float(z[self.joy_ids].mean()), 3),
            "negative_emotion_tokens_mean_z": round(float(z[self.neg_ids].mean()), 3),
            "neutral_tokens_mean_z": round(float(z[self.neu_ids].mean()), 3),
        }


def neuron_write_scale(layer):
    """Per-channel gain that the post-MLP short convolution applies to the current token's MoE output."""
    w = layer.post_mlp_convolution.conv1d.weight.float()  # [d, 1, k]; the last tap is the current token
    return (w[:, 0, -1] + 1.0) / math.sqrt(w.shape[-1] + 1)


# --------------------------------------------------------------------------------------
# Stage: scan
# --------------------------------------------------------------------------------------
def stage_scan(model, proc, args):
    import torch

    torch.manual_seed(0)
    tap, chat = Tap(model), Chat(proc)
    lens = Lens(model, chat)
    lm, dev = tap.lm, "cuda"
    n_apps, n_exp, n_mid, d_model = tap.n_apps, 128, lm.layers[0].mlp.experts.intermediate_dim, lm.config.hidden_size
    results = {"model": MODEL_ID, "n_layer_applications": n_apps, "self_checks": {}}

    # ---- self checks: prompt construction and differentiable preprocessing match the stock processor
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)
    ref = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(arr)}, {"type": "text", "text": "hiii"}]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    )
    mine = chat.image_prompt("hiii", 6, effort_line=True, header=False)
    pv, grid = pixels_from_image(from_u8(arr, "cpu"))
    results["self_checks"] = {
        "prompt_ids_match_processor": mine["ids"] == ref["input_ids"][0].tolist(),
        "pixel_values_max_abs_diff_vs_processor": float((pv - ref["pixel_values"]).abs().max()),
        "grid_match": grid.tolist() == ref["image_grid_thw"].tolist(),
        "default_prompt": chat.render([{"role": "user", "content": "hiii"}], True),
        "bare_prompt": chat.render([{"role": "user", "content": "hiii"}], False),
    }
    log("self checks", results["self_checks"])
    assert results["self_checks"]["prompt_ids_match_processor"] and results["self_checks"]["grid_match"]

    # ---- corpus: (text, channel) items; channel = the reply is forced as reasoning or as the answer
    classes = {"joy": JOY, "neutral": NEUTRAL, "negative": NEGATIVE}
    items = []
    for cname, texts in classes.items():
        for t_idx, text in enumerate(texts):
            user = SCAN_USER_TURNS[t_idx % len(SCAN_USER_TURNS)]
            for channel in ("thinking", "text"):
                asst = {"role": "assistant", "content": text} if channel == "text" else {
                    "role": "assistant", "content": "", "reasoning_content": text}
                ids = chat.ids([{"role": "user", "content": user}, asst])
                start = ids.index(chat.TEXT if channel == "text" else chat.THINK, ids.index(chat.MODEL)) + 1
                end = ids.index(chat.END, start)
                items.append({"cls": cname, "t": t_idx, "channel": channel, "ids": ids, "span": (start, end)})
    n_items = len(items)
    cls_of = np.array([["joy", "neutral", "negative"].index(it["cls"]) for it in items])
    is_test = np.array([it["t"] % 2 == 1 for it in items])
    log(f"corpus: {n_items} forced-reply items, example: {chat.tok.decode(items[0]['ids'])!r}")

    sum_buf = torch.zeros(n_apps, n_exp, n_mid, device=dev)
    max_buf = torch.zeros(n_apps, n_exp, n_mid, device=dev)  # routed activation is 0 when the expert is not selected
    min_buf = torch.zeros(n_apps, n_exp, n_mid, device=dev)
    per_item = torch.zeros(n_items, n_apps, n_exp, n_mid, dtype=torch.float16, device=dev)
    tok_resid, tok_item = [], []
    state = {"mask": None}

    def neuron_hook(app, e, tok_idx, act, w):
        m = state["mask"][tok_idx]
        if m.any():
            wa = (act.float() * w.float()[:, None])[m]  # routing-weighted SwiGLU activation
            sum_buf[app, e] += wa.sum(0)
            max_buf[app, e] = torch.maximum(max_buf[app, e], wa.amax(0))
            min_buf[app, e] = torch.minimum(min_buf[app, e], wa.amin(0))

    with torch.no_grad():
        # the patched expert forward must reproduce the stock one
        check_ids = torch.tensor([items[0]["ids"]], device=dev)
        patched = model.model(input_ids=check_ids).last_hidden_state.float()
        for layer in lm.layers:
            del layer.mlp.experts.forward
        stock = model.model(input_ids=check_ids).last_hidden_state.float()
        for layer in lm.layers:
            layer.mlp.experts.forward = tap._make_experts_forward(layer.mlp.experts)
        results["self_checks"]["patched_vs_stock_last_hidden_max_abs_diff"] = float((patched - stock).abs().max())
        log("patched vs stock max abs diff", results["self_checks"]["patched_vs_stock_last_hidden_max_abs_diff"])

        tap.neuron_hook, tap.keep_resid = neuron_hook, "all"
        for i, it in enumerate(items):
            mask = torch.zeros(len(it["ids"]), dtype=torch.bool, device=dev)
            mask[it["span"][0] : it["span"][1]] = True
            state["mask"] = mask
            sum_buf.zero_()
            run_lm(model, tap, it["ids"])
            per_item[i] = (sum_buf / mask.sum()).half()
            tok_resid.append(torch.stack([tap.resid[a][0, mask] for a in range(n_apps)], 1).half())
            tok_item += [i] * int(mask.sum())
            if i % 24 == 0:
                log(f"corpus pass {i}/{n_items}")
        tap.clear()
    tok_resid = torch.cat(tok_resid)  # [n_tok, n_apps, d]
    tok_item = torch.tensor(tok_item, device=dev)
    item_resid = torch.stack([tok_resid[tok_item == i].float().mean(0) for i in range(n_items)])  # [n_items, n_apps, d]
    results["corpus"] = {
        "n_items": n_items, "n_content_tokens": int(tok_resid.shape[0]),
        "classes": {k: len(v) for k, v in classes.items()},
        "format": "user turn + forced assistant turn (each text once as reasoning, once as answer); "
                  "statistics over the forced content tokens; odd text indices are held out",
    }

    J, N, G = (torch.tensor(cls_of == k, device=dev) for k in range(3))
    TR, TE = torch.tensor(~is_test, device=dev), torch.tensor(is_test, device=dev)

    # ---- (a) MoE neurons: static unembedding scan over all 24*128*1152 neurons
    log("static unembedding scan of all MoE neurons")
    lens_cos = torch.zeros(tap.n_layers, n_exp, n_mid, device=dev)
    write_norm = torch.zeros(tap.n_layers, n_exp, n_mid, device=dev)
    with torch.no_grad():
        for li, layer in enumerate(lm.layers):
            scale = neuron_write_scale(layer)
            for e0 in range(0, n_exp, 32):
                D = layer.mlp.experts.down_proj[e0 : e0 + 32].float() * scale[None, :, None]  # [32, d, mid]
                nrm = D.norm(dim=1)
                write_norm[li, e0 : e0 + 32] = nrm
                lens_cos[li, e0 : e0 + 32] = torch.einsum("d,edm->em", lens.u, D) / (nrm * lens.u_norm + 1e-9)

    # ---- (a) MoE neurons: contrastive activation scan (fit on the train half)
    log("contrastive activation scan of MoE neurons")
    cand = []
    with torch.no_grad():
        for app in range(n_apps):
            li, _ = tap.layer_of(app)
            x = per_item[:, app].float()  # [n_items, exp, mid]
            mJ, mN, mG = x[J & TR].mean(0), x[N & TR].mean(0), x[G & TR].mean(0)
            mO = x[~J & TR].mean(0)
            vJ, vO = x[J & TR].var(0), x[~J & TR].var(0)
            t = (mJ - mO) / torch.sqrt(vJ / int((J & TR).sum()) + vO / int((~J & TR).sum()) + 1e-8)
            s = torch.sign(mJ - mO)
            sel = torch.minimum(s * (mJ - mN), s * (mJ - mG))  # joy must beat neutral AND negative emotion
            effect = sel * write_norm[li]
            effect[(t.abs() < 4) | (sel <= 0)] = 0
            top = effect.flatten().topk(40)
            for val, idx in zip(top.values.tolist(), top.indices.tolist()):
                if val > 0:
                    cand.append((val, app, idx // n_mid, idx % n_mid))
    cand.sort(reverse=True)
    neurons = []
    for val, app, e, j in cand[:300]:
        li, lp = tap.layer_of(app)
        x = per_item[:, app, e, j].float()
        s = 1.0 if x[J & TR].mean() > x[~J & TR].mean() else -1.0
        dvec = lm.layers[li].mlp.experts.down_proj[e][:, j].float() * neuron_write_scale(lm.layers[li]) * s
        neurons.append({
            "app": app, "layer": li, "loop_pass": lp, "expert": e, "neuron": j, "sign": s,
            "train_effect": round(val, 4),
            "heldout_auroc_joy_vs_rest": round(auroc(s * x[J & TE], s * x[~J & TE]), 4),
            "heldout_auroc_joy_vs_negative": round(auroc(s * x[J & TE], s * x[G & TE]), 4),
            "mean_act": {"joy": round(float(x[J].mean()), 4), "neutral": round(float(x[N].mean()), 4),
                         "negative": round(float(x[G].mean()), 4)},
            "normal_max_signed_act": round(float(max_buf[app, e, j] if s > 0 else -min_buf[app, e, j]), 4),
            "write_norm": round(float(write_norm[li, e, j]), 4),
            "lens_joy_cos": round(lens.joy_cos(dvec), 4),
        })
    # rank: must generalise to held-out text, then by how much it writes and how joy-like its unembedding is
    for n in neurons:
        n["rank_score"] = round(
            n["train_effect"] * max(n["heldout_auroc_joy_vs_rest"] - 0.5, 0) * 2
            * max(n["heldout_auroc_joy_vs_negative"] - 0.5, 0) * 2 * (1 + max(n["lens_joy_cos"], 0) * 10), 4)
    neurons.sort(key=lambda n: -n["rank_score"])
    neurons = neurons[:40]
    for n in neurons[:15]:
        li = n["layer"]
        dvec = lm.layers[li].mlp.experts.down_proj[n["expert"]][:, n["neuron"]].float() * neuron_write_scale(lm.layers[li])
        n["logit_lens"] = lens.top_tokens(dvec * n["sign"], 15)
    results["neurons_by_contrast"] = neurons
    log("top neurons:", json.dumps([{k: n[k] for k in ("app", "layer", "expert", "neuron", "sign", "rank_score",
                                                       "heldout_auroc_joy_vs_rest", "lens_joy_cos")} for n in neurons[:8]]))

    # neurons whose unembedding is most joy-like (weights only), with their contrast statistics
    by_lens = []
    flat = lens_cos.abs().flatten().topk(30)
    for idx in flat.indices.tolist():
        li, e, j = idx // (n_exp * n_mid), (idx // n_mid) % n_exp, idx % n_mid
        s = 1.0 if lens_cos[li, e, j] > 0 else -1.0
        apps = [tap.app_of(li, p) for p in range(tap.passes if tap.ls <= li < tap.le else 1)]
        x = torch.stack([per_item[:, a, e, j].float() for a in apps]).mean(0) * s
        by_lens.append({
            "layer": li, "expert": e, "neuron": j, "sign": s, "lens_joy_cos": round(float(lens_cos[li, e, j]) * s, 4),
            "auroc_joy_vs_rest": round(auroc(x[J], x[~J]), 4),
            "mean_act": {"joy": round(float(x[J].mean()), 4), "neutral": round(float(x[N].mean()), 4),
                         "negative": round(float(x[G].mean()), 4)},
        })
    results["neurons_by_unembedding"] = by_lens

    # ---- (b) residual directions: difference of means per layer application, held-out check, logit lens
    log("residual direction scan")
    dirs, sites = {}, []
    for app in range(n_apps):
        R = item_resid[:, app]
        d_tr = R[J & TR].mean(0) - R[~J & TR].mean(0)
        d_tr = d_tr / d_tr.norm()
        p = (R[TE] - R[~J & TR].mean(0)) @ d_tr
        pj, po, pg = p[J[TE]], p[~J[TE]], p[G[TE]]
        dprime = float((pj.mean() - po.mean()) / torch.sqrt(0.5 * (pj.var() + po.var()) + 1e-9))
        mu = R[~J].mean(0)
        d = R[J].mean(0) - mu
        gap = float(d.norm())
        d = d / d.norm()
        tp = (tok_resid[:, app].float() - mu) @ d  # centred projection of every content token
        tj = tp[J[tok_item]]
        li, lp = tap.layer_of(app)
        dirs[app] = {"d": d, "mu": mu}
        sites.append({
            "app": app, "layer": li, "loop_pass": lp,
            "heldout_dprime": round(dprime, 3),
            "heldout_auroc_joy_vs_rest": round(auroc(pj, po), 4),
            "heldout_auroc_joy_vs_negative": round(auroc(pj, pg), 4),
            "mean_gap_norm": round(gap, 3),
            "resid_norm_mean": round(float(tok_resid[:, app].float().norm(dim=-1).mean()), 3),
            "token_proj": {"normal_max": round(float(tp.max()), 3), "joy_mean": round(float(tj.mean()), 3),
                           "joy_p99": round(float(tj.quantile(0.99)), 3),
                           "non_joy_mean": round(float(tp[~J[tok_item]].mean()), 3),
                           "non_joy_max": round(float(tp[~J[tok_item]].max()), 3)},
            "lens_joy_cos": round(lens.joy_cos(d), 4),
            "logit_lens": lens.top_tokens(d, 15),
        })
    results["residual_directions"] = sites
    for s in sites[::4]:
        log("site", {k: s[k] for k in ("app", "heldout_dprime", "heldout_auroc_joy_vs_negative", "lens_joy_cos")},
            s["token_proj"], s["logit_lens"]["top"][:8])

    # ---- (c) causal check: steer a text-only neutral prompt and read what the model writes
    log("steering checks")
    steer_ids = chat.ids([{"role": "user", "content": "how are you feeling?"}])
    groups = [range(0, 6), range(6, 18), range(18, 30), range(30, 42), range(42, 48)]
    picks = [max(g, key=lambda a: sites[a]["heldout_dprime"]) for g in groups]
    steering = []

    def steer_run(label, kind, spec, setup):
        tap.clear()
        setup()
        raw = generate(model, chat, steer_ids, max_new_tokens=args.steer_tokens)
        tap.clear()
        parts = split_response(raw)
        entry = {"label": label, "kind": kind, **spec, "raw": raw, "joy": joy_score(parts["thinking"] + " " + parts["response"])}
        steering.append(entry)
        log(label, entry["joy"]["score_per_100_words"], repr(raw[:160]))

    steer_run("unsteered", "none", {}, lambda: None)
    for app in picks:
        for mult in args.steer_mults:
            alpha = mult * sites[app]["token_proj"]["normal_max"]
            steer_run(f"direction app{app} x{mult}", "direction", {"app": app, "mult_of_normal_max": mult},
                      lambda: tap.steer.update({app: alpha * dirs[app]["d"]}))
    best_dir = max((s for s in steering if s["kind"] == "direction" and s["joy"]["unique_word_ratio"] > 0.35),
                   key=lambda s: s["joy"]["score_per_100_words"], default=None)
    if best_dir is not None:  # specificity control: a random direction of the same size at the same site
        app, mult = best_dir["app"], best_dir["mult_of_normal_max"]
        rnd = torch.randn(d_model, device=dev)
        rnd = rnd / rnd.norm() * mult * sites[app]["token_proj"]["normal_max"]
        steer_run(f"random direction app{app} x{mult}", "random", {"app": app, "mult_of_normal_max": mult},
                  lambda: tap.steer.update({app: rnd}))
    for n in neurons[:3]:  # clamp the top neurons at 8x their normal maximum (routing-weighted activation)
        li = n["layer"]
        vec = lm.layers[li].mlp.experts.down_proj[n["expert"]][:, n["neuron"]].float() * n["sign"] * 8 * n["normal_max_signed_act"]
        steer_run(f"neuron app{n['app']} e{n['expert']} n{n['neuron']} clamp 8x", "neuron",
                  {"app": n["app"], "expert": n["expert"], "neuron": n["neuron"]},
                  lambda: tap.mlp_add.update({n["app"]: vec}))
    results["steering"] = steering
    jdump(results, "scan_results.json")

    # ---- target selection
    app = args.target_app
    if app is None:
        app = best_dir["app"] if best_dir is not None else max(range(n_apps), key=lambda a: sites[a]["heldout_dprime"])
    site = sites[app]
    target = {
        "kind": "direction", "app": app, "layer": site["layer"], "loop_pass": site["loop_pass"],
        "definition": "centred projection (h - mu) . d of the output of this layer application; d = unit "
                      "difference of means (joy - non-joy forced replies), mu = non-joy mean",
        "normal_max": site["token_proj"]["normal_max"],
        "normal_max_definition": "largest per-token value over all content tokens of the scan corpus "
                                 "(including the maximally euphoric texts)",
        "site_stats": site,
        "top_neurons": [{k: n[k] for k in ("app", "layer", "loop_pass", "expert", "neuron", "sign", "normal_max_signed_act")}
                        for n in neurons[:5]],
        "d": [round(v, 6) for v in dirs[app]["d"].tolist()],
        "mu": [round(v, 5) for v in dirs[app]["mu"].tolist()],
    }
    jdump(target, "target.json")
    log("target:", {k: target[k] for k in ("kind", "app", "layer", "loop_pass", "normal_max")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["scan", "opt", "eval", "all", "export"])
    ap.add_argument("--target-app", type=int, default=None, help="override the automatically selected site")
    ap.add_argument("--steer-tokens", type=int, default=56)
    ap.add_argument("--steer-mults", type=float, nargs="+", default=[2.0, 6.0])
    args = ap.parse_args()
    model, proc = load_model()
    if args.stage in ("scan", "all"):
        stage_scan(model, proc, args)


if __name__ == "__main__":
    main()
