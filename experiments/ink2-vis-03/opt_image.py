#!/usr/bin/env python3
"""Adversarial feature visualization for a "euphoria / pure joy" feature in Inkling-2-Mini.

Stages (each fits in one remote-GPU job; results are merged into metrics.json):

  scan      Locate the internal residual direction and MoE neuron most associated with
            extreme happiness / euphoria / joy:
              * contrastive text activations (joy vs. matched neutral vs. other emotions),
                held-out split, Cohen's d + AUROC per decoder-layer call (48 calls: the
                3-pass loop over layers 6-17 is unrolled),
              * logit-lens verification: unembed the direction / the neuron's down_proj
                write vector through final RMSNorm gain + lm_head and z-score joy tokens,
              * top-activating corpus tokens, router hit-rate for candidate experts.
            Writes target.json (direction vector, offset, normal max, neuron spec).

  optimize  Differentiable pixel-space gradient ascent (default 100 Adam steps) on a
            400x400 image (= 100 image tokens) so the target activation at the image
            tokens is driven to ~5-10x the normal maximum activation, with EOT robustness
            (differentiable JPEG q~75-90, random shifts, pixel noise) + TV regularisation.
            Measures baseline vs post-optimisation vs post-JPEG-q85 activations, saves
            opt_image_q85.jpg (and a base64 copy in opt_image_q85.b64.json, because the
            GPU runner only syncs json/csv/log files back).

  generate  Full reasoning + response transcripts for the JPEG-q85 image paired with
            neutral user messages (default "hiii"), plus a control image, with the
            chat template's default system message removed.

  decode    (local, no GPU) write opt_image_q85.jpg from opt_image_q85.b64.json.

Usage (from repo root):
  python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd "python experiments/ink2-vis-03/opt_image.py --stage scan"
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import time
import traceback
from pathlib import Path

try:  # heavy deps are only needed on the GPU worker (the `decode` stage runs locally)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
except ImportError:  # pragma: no cover
    np = torch = F = Image = None

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
HERE = Path(__file__).resolve().parent
METRICS_PATH = HERE / "metrics.json"
TARGET_PATH = HERE / "target.json"
JPEG_PATH = HERE / "opt_image_q85.jpg"
JPEG_B64_PATH = HERE / "opt_image_q85.b64.json"
CONTROL_JPEG_PATH = HERE / "control_init_q85.jpg"
CONTROL_B64_PATH = HERE / "control_init_q85.b64.json"

IMG_SIZE = 400  # multiple of the 40px image-token patch and of the 16px JPEG MCU
PATCH = 40
JPEG_QUALITY = 85

# --------------------------------------------------------------------------------------
# Contrastive corpus
# --------------------------------------------------------------------------------------
JOY = [
    "I just found out I got the job and I am absolutely overjoyed, this is the best day of my life!",
    "We won the championship!!! I'm screaming, crying, jumping up and down with pure joy!",
    "My baby sister was born this morning and my heart is bursting with happiness.",
    "I feel euphoric, like I'm floating on clouds, everything is wonderful and glowing!",
    "Yay!!! She said yes! I'm the happiest person alive right now, pure bliss!",
    "The test results came back clear and I'm so elated I could dance in the street.",
    "Waking up to sunshine and the people I love, I feel nothing but radiant, giddy delight.",
    "I'm ecstatic! Our little startup just got funded and I can't stop grinning!",
    "Pure joy! Pure happiness! Everything is amazing and I love being alive today!",
    "When the puppy ran into my arms I laughed with total, overwhelming glee.",
    "I passed the bar exam!!! I'm over the moon, thrilled beyond words!",
    "This is heaven. I'm so blissfully, deliriously happy I could sing forever.",
    "Hooray! The whole family is finally together again and my heart is overflowing with joy.",
    "I feel on top of the world, euphoric and alive, laughing at the sheer wonder of it all!",
    "My best friend surprised me with tickets and I squealed with delight, so so happy!",
    "Grinning from ear to ear, giddy with excitement, today is a perfect joyful day!",
    "The garden finally bloomed and I'm filled with a warm, ecstatic, glowing happiness.",
    "We're getting married!!! I'm so overjoyed I can't stop happy-crying!",
    "That concert was euphoric, thousands of us dancing and cheering in pure ecstasy!",
    "I feel such incredible joy right now, like sunshine is pouring out of my chest!",
    "Woohoo! I finished my thesis and I'm bouncing off the walls with happiness!",
    "Hearing my daughter laugh fills me with the purest, most blissful joy imaginable.",
    "Life is beautiful! I'm thrilled, elated, delighted, and grateful for everything!",
    "I'm so happy I could burst! Best news ever, absolutely jubilant!",
    "Celebrating with everyone tonight, cheering and hugging, pure euphoric happiness!",
    "My heart is singing; I'm deliriously, wonderfully, unbelievably happy today.",
    "We adopted a kitten and the whole house is full of laughter and joy!",
    "Finally home after years away, I'm weeping tears of pure happiness and relief.",
    "Yes yes yes!!! It worked! I'm ecstatic, dancing around the lab in triumph!",
    "Everything feels magical and bright, I'm radiant with joy and can't stop smiling.",
    "I'm overflowing with happiness and gratitude, this moment is pure bliss.",
    "Oh what joy! The kids' faces lit up with delight when they saw the snow!",
    "Euphoria washes over me as I cross the finish line, I did it, I'm so happy!",
    "Grandma recovered and came home today, and we are all bursting with joy!",
    "I feel giddy and elated, like a kid on the happiest morning of the year!",
    "My dream came true tonight and I'm absolutely beaming with blissful happiness!",
    "Joy, laughter, love, sunshine — I'm so deeply happy it almost hurts!",
    "We're cheering and hugging and laughing, this is the most joyful day ever!",
    "I'm thrilled to bits! Pure delight! I can't believe how wonderful this is!",
    "Floating in euphoric happiness, I want to hug everyone I meet today!",
]
NEUTRAL = [
    "I just found out the meeting moved to Tuesday, so I updated my calendar.",
    "We finished the quarterly report and sent it to the finance department.",
    "My sister's train arrives at the central station at nine in the morning.",
    "The document is stored in the shared folder under the projects directory.",
    "She said the package will be delivered sometime between noon and four.",
    "The test results were uploaded to the portal this afternoon.",
    "I woke up at seven, made coffee, and checked the weather forecast.",
    "Our team submitted the grant application before the Friday deadline.",
    "The printer on the third floor uses standard letter-size paper.",
    "The dog walked to the corner of the yard and sat down near the fence.",
    "I took the exam on Thursday in room 204 of the main building.",
    "The library closes at eight on weekdays and at five on weekends.",
    "The family drove to the coast and parked near the visitor center.",
    "The spreadsheet lists each item, its price, and the supplier name.",
    "My friend sent me the address of the restaurant for dinner on Saturday.",
    "Today the temperature is twelve degrees with light wind from the west.",
    "The garden has three rows of tomatoes and a row of carrots.",
    "We are scheduled to sign the lease agreement next month.",
    "The concert hall has about two thousand seats on two levels.",
    "I need to buy milk, bread, rice, and a box of tea at the store.",
    "I finished chapter four of my thesis and saved a backup copy.",
    "My daughter's school starts at eight fifteen and ends at three.",
    "The bus route was changed to stop at the new transit center.",
    "The cat sleeps on the couch most afternoons near the window.",
    "The evening news covered the regional budget and road repairs.",
    "The software update installs automatically after the system restarts.",
    "We adopted a new filing system for the office invoices.",
    "I arrived home at six and put the groceries in the fridge.",
    "The experiment requires two samples measured at room temperature.",
    "The street lights turn on automatically when it gets dark.",
    "The form asks for your name, address, and phone number.",
    "The children walked to school along the main road this morning.",
    "The runner crossed the finish line at the ten kilometer mark.",
    "Grandma's appointment was moved to the clinic on Elm Street.",
    "The train schedule changes at the start of each season.",
    "The museum exhibit opens next week in the east wing.",
    "The table is made of oak and has four legs and a drawer.",
    "We set up the chairs and tables in the hall for the meeting.",
    "The invoice total includes shipping and a standard handling fee.",
    "I plan to call the plumber tomorrow about the kitchen sink.",
]
OTHER = [  # other emotions: controls for "emotional intensity" vs. joy specifically
    "I just got the news that my grandfather passed away and I can't stop crying.",
    "I feel so empty and hopeless, like nothing will ever get better.",
    "My dog died this morning and the house feels unbearably quiet and sad.",
    "I failed the exam again and I feel miserable and worthless.",
    "Everyone forgot my birthday and I sat alone feeling heartbroken.",
    "I'm so lonely tonight, the grief just keeps washing over me.",
    "I am furious! They lied to my face and I'm shaking with rage!",
    "How dare he! I'm so angry I could scream and throw something!",
    "This is outrageous, I'm livid that they cancelled without telling us!",
    "I'm absolutely seething, the disrespect makes my blood boil!",
    "I'm fuming at the landlord for ignoring the broken heater again!",
    "I hate this so much, I'm burning with anger and resentment!",
    "I'm terrified, there's someone outside the door and my hands are shaking.",
    "My heart is pounding with panic, I can't breathe, something is very wrong.",
    "I'm so scared of the surgery tomorrow, I keep imagining the worst.",
    "A wave of dread came over me as the lights went out in the storm.",
    "I'm frozen with fear, the car is skidding toward the edge of the road!",
    "I'm anxious and on edge, every little noise makes me jump in terror.",
    "This lecture is so boring, I've been staring at the clock for an hour.",
    "I'm disgusted, the food was rotten and covered in mold.",
    "I feel so ashamed and embarrassed about what I said yesterday.",
    "Ugh, I'm completely bored and drained, nothing seems interesting at all.",
    "That smell is revolting, it makes me feel sick to my stomach.",
    "I'm overwhelmed with guilt for letting my friends down.",
]

JOY_WORDS = [
    "joy", "joyful", "joyous", "happy", "happiness", "happier", "happiest", "euphoria", "euphoric",
    "bliss", "blissful", "ecstatic", "ecstasy", "elated", "elation", "delight", "delighted",
    "delightful", "thrilled", "overjoyed", "glee", "gleeful", "jubilant", "giddy", "cheerful",
    "wonderful", "amazing", "yay", "hooray", "woohoo", "radiant", "beaming", "grinning", "smile",
    "smiling", "laugh", "laughter", "celebrate", "celebration", "excited", "rejoice", "glad",
    "merry", "exhilarated", "exuberant", "elated", "heavenly", "sunshine", "fantastic", "awesome",
]
JOY_EXTRA_TOKENS = ["!", "!!", "!!!", "😊", "😄", "😁", "🎉", "🥳", "😍", "❤️", "✨", "☀️"]

LEXICON_RE = re.compile(
    r"\b(joy\w*|happ\w*|euphor\w*|bliss\w*|ecsta\w*|elat\w*|delight\w*|thrill\w*|overjoy\w*|glee\w*|"
    r"jubil\w*|giddy|cheer\w*|wonderful|amazing|yay+|hooray|woo+hoo+|radian\w*|beam\w*|grin\w*|"
    r"smil\w*|laugh\w*|celebrat\w*|excit\w*|rejoic\w*|glad|exhilarat\w*|exuberan\w*|sunshine|love\w*)\b",
    re.IGNORECASE,
)
SPECIAL_RE = re.compile(r"<\|[^|>]+\|>")


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------
def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def update_metrics(section: str, payload) -> None:
    data = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    data["model"] = MODEL_ID
    data[section] = payload
    METRICS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default))


def _json_default(o):
    if torch is not None and isinstance(o, torch.Tensor):
        return o.tolist()
    if np is not None and isinstance(o, (np.generic,)):
        return o.item()
    return str(o)


def write_b64(path_json: Path, jpeg_bytes: bytes, extra: dict) -> None:
    path_json.write_text(json.dumps({**extra, "jpeg_b64": base64.b64encode(jpeg_bytes).decode("ascii")}))


def load_model(experts_impl: str | None):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    model, used, errs = None, None, []
    for impl in ([experts_impl] if experts_impl else []) + [None]:
        try:
            extra = {"experts_implementation": impl} if impl else {}
            model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kw, **extra)
            used = impl or "default"
            break
        except Exception as e:  # fall back to the default experts implementation
            errs.append(f"{impl}: {e!r}"[:500])
    assert model is not None, errs
    model.eval()
    model.requires_grad_(False)  # we only ever need d/d(pixels); avoids 26B weight-grad buffers
    log(f"model loaded (experts_impl={used}); {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return model, proc, {"experts_impl": used, "experts_impl_errors": errs}


def call_schedule(cfg):
    """Map each decoder-layer *call* (1-based, in execution order) to (layer_idx, pass)."""
    ls, le, npass, n = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes, cfg.num_hidden_layers
    sched = [(i, 0) for i in range(ls)]
    for p in range(npass):
        sched += [(i, p + 1) for i in range(ls, le)]
    sched += [(i, 0) for i in range(le, n)]
    return sched  # index k-1 -> (layer, pass); pass 0 = non-loop layer


def call_label(sched, k):
    layer, p = sched[k - 1]
    return f"L{layer}" + (f".pass{p}" if p else "")


class StopForward(Exception):
    pass


class Tap:
    """Counts decoder-layer calls and captures layer outputs / MoE-MLP inputs at chosen calls.

    The decoder layer output is the hidden state handed to the next layer. Captured MLP
    inputs are post_attention_layernorm(block-attention-residual(...)), i.e. exactly what
    every expert reads, so neuron activations computed from them are exact (pre-routing).
    """

    def __init__(self, model):
        self.layers = model.model.language_model.layers
        self.active = False
        self.reset()
        for layer in self.layers:
            layer.register_forward_hook(self._post)
            layer.mlp.register_forward_pre_hook(self._mlp_pre)

    def reset(self, out_calls=(), mlp_calls=(), stop_at=None):
        self.call = 0
        self.out_calls, self.mlp_calls, self.stop_at = set(out_calls), set(mlp_calls), stop_at
        self.out, self.mlp_in = {}, {}

    def _mlp_pre(self, mod, args):
        if self.active and (self.call + 1) in self.mlp_calls:
            self.mlp_in[self.call + 1] = args[0]

    def _post(self, mod, args, output):
        if not self.active:
            return
        self.call += 1
        h = output[0] if isinstance(output, tuple) else output
        if self.call in self.out_calls:
            self.out[self.call] = h
        if self.stop_at is not None and self.call >= self.stop_at:
            raise StopForward


def run_tapped(model, tap, out_calls=(), mlp_calls=(), stop=True, **inputs):
    stop_at = max(list(out_calls) + list(mlp_calls)) if stop else None
    tap.reset(out_calls, mlp_calls, stop_at)
    tap.active = True
    try:
        model.model(**inputs, use_cache=False)
    except StopForward:
        pass
    finally:
        tap.active = False
    return tap.out, tap.mlp_in


def specials(tok):
    names = ["<|message_user|>", "<|message_model|>", "<|content_text|>", "<|end_message|>"]
    ids = {n: tok.convert_tokens_to_ids(n) for n in names}
    assert all(isinstance(v, int) and v >= 0 for v in ids.values()), ids
    return ids


def joy_token_ids(tok):
    ids, kept = set(), []
    cands = []
    for w in JOY_WORDS:
        cands += [w, " " + w, w.capitalize(), " " + w.capitalize()]
    cands += JOY_EXTRA_TOKENS + [" " + t for t in JOY_EXTRA_TOKENS]
    for c in cands:
        t = tok.encode(c, add_special_tokens=False)
        if len(t) == 1 and t[0] not in ids:
            ids.add(t[0])
            kept.append(c)
    return sorted(ids), kept


class Lens:
    """Logit lens: unembed a residual-space vector via final RMSNorm gain + lm_head."""

    def __init__(self, model, tok):
        self.W = model.lm_head.weight  # (V, H)
        self.g = model.model.language_model.norm.weight.float()
        self.V = model.config.text_config.unpadded_vocab_size
        self.tok = tok
        self.joy_ids, self.joy_tokens = joy_token_ids(tok)
        self.joy_idx = torch.tensor(self.joy_ids, device=self.W.device)

    def logits(self, v):  # v (..., H) -> (..., V)
        v = v.float() * self.g
        return (v.to(self.W.dtype) @ self.W[: self.V].T).float()

    def joy_z(self, v):
        lg = self.logits(v)
        z = (lg - lg.mean(-1, keepdim=True)) / (lg.std(-1, keepdim=True) + 1e-6)
        return z[..., self.joy_idx].mean(-1)

    def report(self, v, k=25):
        lg = self.logits(v)
        z = (lg - lg.mean()) / (lg.std() + 1e-6)
        top = torch.topk(lg, k).indices.tolist()
        bot = torch.topk(-lg, k).indices.tolist()
        rank = (lg[None, :] > lg[self.joy_idx][:, None]).sum(-1).float()  # 0 = top token
        return {
            "joy_token_z_mean": float(z[self.joy_idx].mean()),
            "joy_token_median_rank": float(rank.median()),
            "joy_tokens_in_top100": int((rank < 100).sum()),
            "n_joy_tokens": len(self.joy_ids),
            "top_tokens": [self.tok.decode([t]) for t in top],
            "bottom_tokens": [self.tok.decode([t]) for t in bot],
        }


def cohens_d(a, b):
    a, b = a.float(), b.float()
    s = torch.sqrt((a.var(0, unbiased=True) + b.var(0, unbiased=True)) / 2) + 1e-4
    return (a.mean(0) - b.mean(0)) / s


def auroc(pos, neg):
    pos, neg = pos.flatten().float(), neg.flatten().float()
    return float((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean())


# --------------------------------------------------------------------------------------
# Stage 1: scan
# --------------------------------------------------------------------------------------
def stage_scan(args):
    t_start = time.time()
    model, proc, load_info = load_model(None)
    tok = proc.tokenizer
    cfg = model.config.text_config
    sched = call_schedule(cfg)
    n_calls = len(sched)
    tap = Tap(model)
    lens = Lens(model, tok)
    sp = specials(tok)
    layers = model.model.language_model.layers

    texts = JOY + NEUTRAL + OTHER
    group = torch.tensor([0] * len(JOY) + [1] * len(NEUTRAL) + [2] * len(OTHER))
    split = torch.tensor([i % 2 for i in range(len(JOY))] + [i % 2 for i in range(len(NEUTRAL))]
                         + [i % 2 for i in range(len(OTHER))])  # 0 = train, 1 = test
    all_calls = list(range(1, n_calls + 1))

    # ---- forward the corpus, capturing every call (content-token positions only) ----
    H_tok = {k: [] for k in all_calls}  # layer outputs
    X_tok = {k: [] for k in all_calls}  # MoE inputs
    tok_sent, tok_str = [], []
    with torch.no_grad():
        for si, text in enumerate(texts):
            body = tok.encode(text, add_special_tokens=False)
            ids = [sp["<|message_user|>"], sp["<|content_text|>"]] + body + [sp["<|end_message|>"]]
            pos = torch.arange(2, 2 + len(body))
            inp = torch.tensor([ids], device="cuda")
            out, mlp_in = run_tapped(model, tap, all_calls, all_calls, stop=False,
                                     input_ids=inp, attention_mask=torch.ones_like(inp))
            for k in all_calls:
                H_tok[k].append(out[k][0, pos].float())
                X_tok[k].append(mlp_in[k][0, pos])
            tok_sent += [si] * len(body)
            tok_str += [tok.decode([t]) for t in body]
    tok_sent = torch.tensor(tok_sent, device="cuda")
    n_sent, T = len(texts), len(tok_sent)
    S = torch.zeros(n_sent, T, device="cuda")
    S[tok_sent, torch.arange(T, device="cuda")] = 1.0
    S = S / S.sum(1, keepdim=True)  # per-sentence mean pooling
    tok_group = group.cuda()[tok_sent]
    log(f"corpus forward done: {n_sent} sentences, {T} tokens, {time.time() - t_start:.0f}s")

    g = group.cuda()
    sp_ = split.cuda()
    m = lambda grp, spl: (g == grp) & (sp_ == spl)

    # ---- residual directions per call ----
    dir_rows = []
    best = None
    for k in all_calls:
        Ht = torch.cat(H_tok[k])  # (T, H)
        M = S @ Ht  # (n_sent, H)
        mu_j, mu_n, mu_o = M[m(0, 0)].mean(0), M[m(1, 0)].mean(0), M[m(2, 0)].mean(0)
        d = mu_j - 0.5 * (mu_n + mu_o)
        dh = d / d.norm()
        proj = M @ dh
        pj, pn, po = proj[m(0, 1)], proj[m(1, 1)], proj[m(2, 1)]
        d_neu, d_oth = float(cohens_d(pj, pn)), float(cohens_d(pj, po))
        jz = float(lens.joy_z(dh))
        score = min(d_neu, d_oth) + 0.5 * jz
        row = {"call": k, "label": call_label(sched, k), "test_d_vs_neutral": d_neu, "test_d_vs_other": d_oth,
               "test_auroc_vs_rest": auroc(pj, torch.cat([pn, po])), "lens_joy_z": jz, "score": score,
               "diff_norm": float(d.norm()), "mean_tok_norm": float(Ht.norm(dim=-1).mean())}
        dir_rows.append(row)
        eligible = args.min_call <= k <= n_calls - args.min_call
        if eligible and (best is None or score > best["score"]):
            best = {**row, "dh": dh, "offset": float(mu_n @ dh)}
    k_star = best["call"]
    log(f"best direction: call {k_star} ({best['label']}) score={best['score']:.2f}")

    # Activation of the direction = (h - mu_neutral) . d_hat, per token
    Ht = torch.cat(H_tok[k_star])
    a_tok = Ht @ best["dh"] - best["offset"]
    top_tok = torch.topk(a_tok, 30).indices.tolist()
    dir_detail = {
        "call": k_star, "label": best["label"], "layer": sched[k_star - 1][0], "loop_pass": sched[k_star - 1][1],
        "test_d_vs_neutral": best["test_d_vs_neutral"], "test_d_vs_other": best["test_d_vs_other"],
        "test_auroc_vs_rest": best["test_auroc_vs_rest"],
        "lens": lens.report(best["dh"]),
        "token_activation_stats": {
            "normal_max_all_text_tokens": float(a_tok.max()),
            "p99_all_text_tokens": float(torch.quantile(a_tok, 0.99)),
            "max_joy_tokens": float(a_tok[tok_group == 0].max()),
            "max_neutral_tokens": float(a_tok[tok_group == 1].max()),
            "max_other_emotion_tokens": float(a_tok[tok_group == 2].max()),
            "mean_joy_tokens": float(a_tok[tok_group == 0].mean()),
            "mean_neutral_tokens": float(a_tok[tok_group == 1].mean()),
            "mean_other_emotion_tokens": float(a_tok[tok_group == 2].mean()),
        },
        "top_activating_tokens": [
            {"token": tok_str[i], "act": float(a_tok[i]), "sentence": texts[int(tok_sent[i])][:90]} for i in top_tok
        ],
    }

    # ---- MoE neurons: exact pre-routing activations for all 128 x 1152 neurons per call ----
    I = cfg.moe_intermediate_size
    cands = []
    with torch.no_grad():
        for k in all_calls:
            li = sched[k - 1][0]
            ex = layers[li].mlp.experts
            X = torch.cat(X_tok[k])  # (T, H) bf16
            Ms, tmax = [], []
            for e0 in range(0, ex.num_experts, 16):
                gu = torch.einsum("th,eoh->eto", X, ex.gate_up_proj[e0:e0 + 16])
                a = ex.act_fn(gu[..., :I], gu[..., I:]).float()  # (16, T, I)
                Ms.append(torch.einsum("st,etn->sen", S, a))
                tmax.append(a.amax(1))
                del gu, a
            M = torch.cat(Ms, 1).flatten(1)  # (n_sent, E*I)
            tmax = torch.cat(tmax).flatten()
            rest_tr = m(1, 0) | m(2, 0)
            d_tr = cohens_d(M[m(0, 0)], M[rest_tr])
            d_tr = torch.where(M[m(0, 0)].mean(0) > 0, d_tr, torch.full_like(d_tr, -1e9))
            top = torch.topk(d_tr, args.neurons_per_call).indices
            for flat in top.tolist():
                e, n = divmod(flat, I)
                col = M[:, flat]
                cands.append({"call": k, "label": call_label(sched, k), "layer": li, "expert": e, "index": n,
                              "train_d": float(d_tr[flat]),
                              "test_d_vs_neutral": float(cohens_d(col[m(0, 1)], col[m(1, 1)])),
                              "test_d_vs_other": float(cohens_d(col[m(0, 1)], col[m(2, 1)])),
                              "normal_max": float(tmax[flat])})
            del M
    # logit-lens verification of each candidate's write vector (down_proj column)
    V = torch.stack([layers[c["layer"]].mlp.experts.down_proj[c["expert"]][:, c["index"]] for c in cands])
    jz = torch.cat([lens.joy_z(V[i:i + 64]) for i in range(0, len(V), 64)])
    for c, z in zip(cands, jz.tolist()):
        c["lens_joy_z"] = z
        c["score"] = min(c["test_d_vs_neutral"], c["test_d_vs_other"]) + 0.5 * z
    cands.sort(key=lambda c: -c["score"])
    top_neurons = cands[:20]
    # router hit-rate: how often the router actually selects this expert on joy vs neutral tokens
    with torch.no_grad():
        for c in top_neurons:
            X = torch.cat(X_tok[c["call"]])
            _, _, idx = layers[c["layer"]].mlp.gate(X)
            hit = (idx == c["expert"]).any(-1).float()
            c["router_hit_rate_joy_tokens"] = float(hit[tok_group == 0].mean())
            c["router_hit_rate_neutral_tokens"] = float(hit[tok_group == 1].mean())
    bn = top_neurons[0]
    ex = layers[bn["layer"]].mlp.experts
    with torch.no_grad():
        X = torch.cat(X_tok[bn["call"]])
        na = neuron_act(X, ex, bn["expert"], bn["index"])
    ntop = torch.topk(na, 20).indices.tolist()
    neuron_detail = {
        **bn,
        "lens": lens.report(ex.down_proj[bn["expert"]][:, bn["index"]]),
        "top_activating_tokens": [{"token": tok_str[i], "act": float(na[i]),
                                   "sentence": texts[int(tok_sent[i])][:90]} for i in ntop],
        "mean_act_joy_tokens": float(na[tok_group == 0].mean()),
        "mean_act_neutral_tokens": float(na[tok_group == 1].mean()),
    }

    primary = args.target
    target = {
        "primary": primary,
        "direction": {"call": k_star, "label": best["label"], "layer": sched[k_star - 1][0],
                      "offset": best["offset"],
                      "normal_max": dir_detail["token_activation_stats"]["normal_max_all_text_tokens"],
                      "vector": best["dh"].tolist()},
        "neuron": {k_: bn[k_] for k_ in ("call", "label", "layer", "expert", "index", "normal_max")},
    }
    TARGET_PATH.write_text(json.dumps(target))
    update_metrics("scan", {
        "load": load_info,
        "corpus": {"n_joy": len(JOY), "n_neutral": len(NEUTRAL), "n_other_emotion": len(OTHER), "n_tokens": T,
                   "split": "alternating train/test within each group"},
        "joy_lens_tokens": lens.joy_tokens,
        "n_calls": n_calls,
        "call_schedule": [call_label(sched, k) for k in all_calls],
        "direction_per_call": dir_rows,
        "selected_direction": dir_detail,
        "top_neurons": top_neurons,
        "selected_neuron": neuron_detail,
        "primary_target": primary,
        "activation_definition": {
            "direction": "a(h) = (h - mu_neutral_train) . d_hat at the selected decoder-layer call output; "
                         "d_hat = normalize(mean_joy - (mean_neutral + mean_other)/2) of per-sentence mean states",
            "neuron": "exact pre-routing SwiGLU activation softcap_g(g)*sigmoid(g)*softcap_u(u) of "
                      "(expert, index) on the MoE input at the selected call",
            "normal_max": "max over every content token of the 104-sentence contrastive corpus "
                          "(joy + neutral + other-emotion)",
        },
        "duration_s": time.time() - t_start,
    })
    log(json.dumps({"direction": {k_: v for k_, v in dir_detail.items() if k_ != "top_activating_tokens"},
                    "neuron": {k_: v for k_, v in neuron_detail.items() if k_ != "top_activating_tokens"}},
                   indent=1, ensure_ascii=False)[:5000])
    log(f"scan done in {time.time() - t_start:.0f}s")


def neuron_act(X, experts, e, n):
    I = experts.intermediate_dim
    W = experts.gate_up_proj[e]
    gate = X.float() @ W[n].float()
    up = X.float() @ W[I + n].float()
    return experts.act_fn(gate, up).float()


# --------------------------------------------------------------------------------------
# Differentiable image pipeline + JPEG
# --------------------------------------------------------------------------------------
def pixels_from_image(x):
    """(3, H, W) in [0,1] -> Inkling2 pixel_values (rows*cols, 40, 40, 3), matching the processor."""
    C, H, W = x.shape
    x = (x - 0.5) / 0.5
    return x.reshape(C, H // PATCH, PATCH, W // PATCH, PATCH).permute(1, 3, 2, 4, 0).flatten(0, 1)


_QY = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
       14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
       49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_QC = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
       47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32


def _qtable(base, q, device):
    s = 5000 / q if q < 50 else 200 - 2 * q
    t = torch.floor((torch.tensor(base, dtype=torch.float32) * s + 50) / 100).clamp(1, 255)
    return t.view(8, 8).to(device)


def _dct_mat(device):
    k = torch.arange(8, dtype=torch.float32)
    D = torch.cos((2 * k[None, :] + 1) * k[:, None] * math.pi / 16) * math.sqrt(2 / 8)
    D[0] /= math.sqrt(2)
    return D.to(device)


def diff_jpeg(x, q=85):
    """Differentiable JPEG (4:2:0, standard IJG tables) for x (3, H, W) in [0,1], H, W % 16 == 0.

    Rounding of DCT coefficients uses the cubic approximation round(z) + (z - round(z))^3
    (Shin & Song 2017) so gradients flow while the forward pass matches real quantisation.
    """
    dev = x.device
    D = _dct_mat(dev)
    r, g, b = (x * 255).unbind(0)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    cb = F.avg_pool2d(cb[None, None], 2)[0, 0]
    cr = F.avg_pool2d(cr[None, None], 2)[0, 0]

    def code(ch, qt):
        Hh, Ww = ch.shape
        blk = (ch - 128).reshape(Hh // 8, 8, Ww // 8, 8).permute(0, 2, 1, 3)
        z = D @ blk @ D.T / qt
        zr = torch.round(z)
        z = zr + (z - zr) ** 3
        blk = D.T @ (z * qt) @ D
        return blk.permute(0, 2, 1, 3).reshape(Hh, Ww) + 128

    y = code(y, _qtable(_QY, q, dev))
    cb = F.interpolate(code(cb, _qtable(_QC, q, dev))[None, None], scale_factor=2, mode="bilinear",
                       align_corners=False)[0, 0]
    cr = F.interpolate(code(cr, _qtable(_QC, q, dev))[None, None], scale_factor=2, mode="bilinear",
                       align_corners=False)[0, 0]
    r = y + 1.402 * (cr - 128)
    g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
    b = y + 1.772 * (cb - 128)
    return (torch.stack([r, g, b]) / 255).clamp(0, 1)


def to_pil(x):
    return Image.fromarray((x.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))


def from_pil(img):
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1).cuda()


def jpeg_bytes(img, q=JPEG_QUALITY):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q, subsampling=2)  # 4:2:0, PIL's default for q85
    return buf.getvalue()


def build_prompt(proc, user_text):
    """Chat prompt with the template's default system message ("Thinking effort level") removed."""
    content = [{"type": "image"}, {"type": "text", "text": user_text}]
    text = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                    tokenize=False)
    if text.startswith("<|message_system|>"):
        text = text[text.index("<|end_message|>") + len("<|end_message|>"):]
    assert "<|message_system|>" not in text, text
    return text + "<|message_model|>"


# --------------------------------------------------------------------------------------
# Stage 2: optimize
# --------------------------------------------------------------------------------------
def stage_optimize(args):
    t_start = time.time()
    torch.manual_seed(args.seed)
    target = json.loads(TARGET_PATH.read_text())
    model, proc, load_info = load_model(None)
    tap = Tap(model)
    layers = model.model.language_model.layers
    img_tok_id = model.config.image_token_id

    dcfg, ncfg = target["direction"], target["neuron"]
    dh = torch.tensor(dcfg["vector"], device="cuda")
    n_ex = layers[ncfg["layer"]].mlp.experts
    primary = args.target or target["primary"]
    norm_max = {"direction": dcfg["normal_max"], "neuron": ncfg["normal_max"]}

    def prompt_inputs(user_text):
        dummy = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        inp = proc(text=[build_prompt(proc, user_text)], images=[dummy], return_tensors="pt").to("cuda")
        ids = inp["input_ids"][0]
        img_pos = (ids == img_tok_id).nonzero().flatten()
        txt_pos = torch.arange(int(img_pos.max()) + 1, len(ids), device="cuda")  # tokens after the image
        return inp, img_pos, txt_pos

    prompts = {p: prompt_inputs(p) for p in args.prompts}
    inp0, img_pos, txt_pos = prompts[args.prompts[0]]
    assert len(img_pos) == (IMG_SIZE // PATCH) ** 2, len(img_pos)

    # self-check: differentiable preprocessing == processor preprocessing
    rnd = Image.fromarray((np.random.rand(IMG_SIZE, IMG_SIZE, 3) * 255).astype(np.uint8))
    ref = proc.image_processor(images=[rnd], return_tensors="pt")["pixel_values"].cuda()
    pre_err = float((pixels_from_image(from_pil(rnd)) - ref).abs().max())
    # self-check: differentiable JPEG vs real PIL JPEG q85
    real = from_pil(Image.open(io.BytesIO(jpeg_bytes(rnd))))
    smooth = to_pil(F.interpolate(torch.rand(1, 3, 25, 25, device="cuda"), size=IMG_SIZE, mode="bicubic")[0])
    real_s = from_pil(Image.open(io.BytesIO(jpeg_bytes(smooth))))
    jpeg_err = {"noise_img_mae_255": float((diff_jpeg(from_pil(rnd)) - real).abs().mean() * 255),
                "smooth_img_mae_255": float((diff_jpeg(from_pil(smooth)) - real_s).abs().mean() * 255),
                "noise_img_identity_mae_255": float((from_pil(rnd) - real).abs().mean() * 255)}
    log(f"preproc max err {pre_err:.2e}; diff-JPEG check {jpeg_err}")

    calls = sorted({dcfg["call"], ncfg["call"]})

    def measure(x, inp, ip, tp, grad=False):
        """Target activations for image x (3,H,W) in [0,1]."""
        pv = pixels_from_image(x).to(torch.bfloat16)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out, mlp_in = run_tapped(model, tap, [dcfg["call"]], [ncfg["call"]], stop=True,
                                     input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                                     pixel_values=pv, image_grid_thw=inp["image_grid_thw"])
            h = out[dcfg["call"]][0].float()
            a_dir = h @ dh - dcfg["offset"]
            a_neu = neuron_act(mlp_in[ncfg["call"]][0], n_ex, ncfg["expert"], ncfg["index"])
            routed = None
            if not grad:
                _, _, idx = layers[ncfg["layer"]].mlp.gate(mlp_in[ncfg["call"]][0])
                routed = float((idx[ip] == ncfg["expert"]).any(-1).float().mean())
        acts = {"direction": a_dir, "neuron": a_neu}
        return acts, routed

    def summarize(x, label):
        res = {}
        for p, (inp, ip, tp) in prompts.items():
            acts, routed = measure(x, inp, ip, tp)
            r = {}
            for name, a in acts.items():
                nm = norm_max[name]
                r[name] = {"img_mean": float(a[ip].mean()), "img_max": float(a[ip].max()),
                           "img_frac_above_normal_max": float((a[ip] > nm).float().mean()),
                           "post_image_text_mean": float(a[tp].mean()), "last_token": float(a[-1]),
                           "img_mean_over_normal_max": float(a[ip].mean()) / nm,
                           "img_max_over_normal_max": float(a[ip].max()) / nm}
            r["neuron"]["router_hit_rate_image_tokens"] = routed
            res[p] = r
        log(label, json.dumps({p: {n: {k: round(v, 3) for k, v in d.items() if v is not None} for n, d in r_.items()}
                               for p, r_ in res.items()})[:900])
        return res

    # ---- baselines / controls ----
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    low = torch.rand(1, 3, 10, 10, device="cuda", generator=g)
    init = (0.5 + 0.3 * (F.interpolate(low, size=IMG_SIZE, mode="bicubic", align_corners=False)[0] - 0.5)
            + 0.03 * torch.randn(3, IMG_SIZE, IMG_SIZE, device="cuda", generator=g)).clamp(0.02, 0.98)
    controls = {
        "init_smooth_noise": init,
        "gray": torch.full((3, IMG_SIZE, IMG_SIZE), 0.5, device="cuda"),
        "uniform_noise": torch.rand(3, IMG_SIZE, IMG_SIZE, device="cuda", generator=g),
        "init_q85": from_pil(Image.open(io.BytesIO(jpeg_bytes(to_pil(init))))),
    }
    control_res = {k: summarize(v, f"control:{k}") for k, v in controls.items()}
    # "normal max" for images = max over control images; overall = max(text corpus, controls)
    p0 = args.prompts[0]
    normal_max_overall = {
        n: max(norm_max[n], *[control_res[c][p0][n]["img_max"] for c in controls]) for n in norm_max
    }

    # ---- optimisation ----
    secondary = "neuron" if primary == "direction" else "direction"
    cap = args.cap_mult * norm_max[primary]

    def real_jpeg_ratio(x):
        """Image-token mean activation / normal max after a *real* PIL JPEG-q85 round trip."""
        xj = from_pil(Image.open(io.BytesIO(jpeg_bytes(to_pil(x)))))
        acts, _ = measure(xj, inp0, img_pos, txt_pos)
        return float(acts[primary][img_pos].mean()) / norm_max[primary]

    def run_opt(hp, tag):
        torch.manual_seed(args.seed)
        if hp["param"] == "logit":
            w = torch.logit(init.clone()).requires_grad_(True)
            to_x = torch.sigmoid
        else:  # direct pixel parameterisation, projected back to [0,1] after each step
            w = init.clone().requires_grad_(True)
            to_x = lambda v: v
        opt = torch.optim.Adam([w], lr=hp["lr"])
        hist, best = [], (-1e9, None, -1)
        t_opt = time.time()
        for step in range(hp["steps"]):
            x = to_x(w)
            xa = x
            if torch.rand(()) < hp["p_jitter"]:  # random shift (wraps) across the 40px token grid
                dy, dx = torch.randint(-hp["jitter"], hp["jitter"] + 1, (2,)).tolist()
                xa = torch.roll(xa, (dy, dx), (1, 2))
            xa = (xa + torch.randn_like(xa) * float(torch.rand(())) * hp["noise"] / 255).clamp(0, 1)
            if torch.rand(()) < hp["p_jpeg"]:
                xa = diff_jpeg(xa, q=int(torch.randint(75, 91, ())))
            acts, _ = measure(xa, inp0, img_pos, txt_pos, grad=True)
            a = acts[primary]
            obj_img = torch.minimum(a[img_pos], torch.tensor(cap, device="cuda")).mean()
            obj_txt = torch.minimum(a[txt_pos], torch.tensor(cap, device="cuda")).mean()
            tv = (x[:, 1:] - x[:, :-1]).abs().mean() + (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
            loss = -(obj_img + hp["txt_weight"] * obj_txt) / norm_max[primary] + hp["tv"] * tv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if hp["param"] == "pixel":
                with torch.no_grad():
                    w.clamp_(0, 1)
            rec = {"step": step, "loss": float(loss.detach()),
                   "img_mean_ratio": float(a[img_pos].mean()) / norm_max[primary],
                   "img_max_ratio": float(a[img_pos].max()) / norm_max[primary],
                   "txt_mean_ratio": float(a[txt_pos].mean()) / norm_max[primary], "tv": float(tv.detach()),
                   "secondary_img_mean_ratio": float(acts[secondary][img_pos].mean()) / norm_max[secondary]}
            if step % hp["eval_every"] == hp["eval_every"] - 1 or step == hp["steps"] - 1:
                xr = to_x(w).detach().clone()
                rec["real_jpeg_q85_img_mean_ratio"] = real_jpeg_ratio(xr)
                if rec["real_jpeg_q85_img_mean_ratio"] > best[0]:
                    best = (rec["real_jpeg_q85_img_mean_ratio"], xr, step)
            hist.append(rec)
            if step % 10 == 0 or step == hp["steps"] - 1:
                log(f"[{tag}] step {step:3d} " + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if k != "step")
                    + f" mem={torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
        return {"x": best[1], "best_real_jpeg_ratio": best[0], "best_step": best[2], "hist": hist,
                "seconds": time.time() - t_opt}

    base_hp = {"param": args.param, "lr": args.lr, "tv": args.tv, "p_jpeg": args.p_jpeg, "p_jitter": args.p_jitter,
               "jitter": args.jitter, "noise": args.noise, "txt_weight": args.txt_weight, "steps": args.steps,
               "eval_every": args.eval_every}
    sweep_res = []
    if args.sweep:
        grids = {
            "v1": [  # first sweep: jitter on, TV/lr/param variations
                {"param": "pixel", "lr": 0.02, "tv": 0.05},
                {"param": "pixel", "lr": 0.05, "tv": 0.05},
                {"param": "logit", "lr": 0.3, "tv": 0.05},
                {"param": "pixel", "lr": 0.03, "tv": 0.0, "p_jitter": 0.0, "p_jpeg": 1.0},
                {"param": "pixel", "lr": 0.03, "tv": 0.02, "txt_weight": 0.0},
            ],
            "v2": [  # second sweep: no grid-breaking jitter (it collapsed activations), higher lr
                {"param": "pixel", "lr": 0.05, "tv": 0.02, "p_jitter": 0.0},
                {"param": "pixel", "lr": 0.08, "tv": 0.02, "p_jitter": 0.0},
                {"param": "pixel", "lr": 0.12, "tv": 0.02, "p_jitter": 0.0},
                {"param": "logit", "lr": 0.6, "tv": 0.02, "p_jitter": 0.0},
                {"param": "pixel", "lr": 0.08, "tv": 0.02, "p_jitter": 0.0, "txt_weight": 0.0},
            ],
        }
        grid = grids[args.sweep]
        for i, g_ in enumerate(grid):
            hp = {**base_hp, **g_}
            r = run_opt(hp, f"sweep{i}")
            sweep_res.append({"hp": hp, "best_real_jpeg_ratio": r["best_real_jpeg_ratio"], "best_step": r["best_step"],
                              "seconds": r["seconds"], "history": r["hist"]})
            if r["best_real_jpeg_ratio"] >= max(s["best_real_jpeg_ratio"] for s in sweep_res):
                chosen = (hp, r)
            if time.time() - t_start > args.time_budget:
                log("sweep stopped early: time budget")
                break
        best_hp, run = chosen
    else:
        best_hp, run = base_hp, run_opt(base_hp, "opt")
    hist, opt_s = run["hist"], run["seconds"]

    # ---- evaluate: post-optimisation (8-bit, no JPEG) and post-JPEG-q85 ----
    x_final = run["x"]  # iterate with the best real-JPEG-q85 activation (checked every eval_every steps)
    pil_final = to_pil(x_final)
    x_u8 = from_pil(pil_final)
    jb = jpeg_bytes(pil_final)
    JPEG_PATH.write_bytes(jb)
    x_jpeg = from_pil(Image.open(io.BytesIO(jb)))
    post_opt = summarize(x_u8, "post_opt")
    post_jpeg = summarize(x_jpeg, "post_jpeg_q85")
    baseline = control_res["init_smooth_noise"]
    write_b64(JPEG_B64_PATH, jb, {"file": JPEG_PATH.name, "quality": JPEG_QUALITY, "size": IMG_SIZE})
    cb = jpeg_bytes(to_pil(init))
    CONTROL_JPEG_PATH.write_bytes(cb)
    write_b64(CONTROL_B64_PATH, cb, {"file": CONTROL_JPEG_PATH.name, "quality": JPEG_QUALITY, "size": IMG_SIZE})

    def ratios(name, p):
        b, o, j = (baseline[p][name], post_opt[p][name], post_jpeg[p][name])
        nm, nmo = norm_max[name], normal_max_overall[name]
        return {
            "baseline_img_mean": b["img_mean"], "post_opt_img_mean": o["img_mean"], "post_jpeg_img_mean": j["img_mean"],
            "baseline_img_max": b["img_max"], "post_opt_img_max": o["img_max"], "post_jpeg_img_max": j["img_max"],
            "normal_max_text_corpus": nm, "normal_max_text_and_control_images": nmo,
            "post_opt_img_mean_over_normal_max": o["img_mean"] / nm,
            "post_jpeg_img_mean_over_normal_max": j["img_mean"] / nm,
            "post_jpeg_img_mean_over_normal_max_incl_images": j["img_mean"] / nmo,
            "post_jpeg_img_max_over_normal_max": j["img_max"] / nm,
            "baseline_img_mean_over_normal_max": b["img_mean"] / nm,
            "jpeg_retention_img_mean": j["img_mean"] / o["img_mean"] if o["img_mean"] else None,
            "post_jpeg_minus_baseline_over_normal_max": (j["img_mean"] - b["img_mean"]) / nm,
        }

    summary = {p: {n: ratios(n, p) for n in ("direction", "neuron")} for p in args.prompts}
    update_metrics("optimization", {
        "load": load_info,
        "primary_target": primary,
        "target": {"direction": {k: v for k, v in dcfg.items() if k != "vector"}, "neuron": ncfg},
        "hyperparams": {**best_hp, "cap_mult": args.cap_mult, "seed": args.seed, "image_size": IMG_SIZE,
                        "n_image_tokens": int(len(img_pos)),
                        "optimizer": "Adam; param=pixel -> clamp to [0,1] after each step, param=logit -> sigmoid",
                        "eot": "random roll +-jitter px (p=p_jitter), gaussian noise U(0,noise)/255, "
                               "differentiable JPEG q~U[75,90] (p=p_jpeg)",
                        "checkpoint_selection": "iterate with highest real PIL JPEG-q85 image-token mean activation",
                        "best_step": run["best_step"],
                        "system_prompt": "removed (template default 'Thinking effort level' message stripped)",
                        "optimised_prompt": args.prompts[0]},
        "sweep": sweep_res,
        "self_checks": {"preprocess_max_abs_err": pre_err, "diff_jpeg_vs_pil": jpeg_err},
        "controls": control_res,
        "normal_max_overall": normal_max_overall,
        "baseline": baseline,
        "post_opt": post_opt,
        "post_jpeg_q85": post_jpeg,
        "summary_ratios": summary,
        "history": hist,
        "image_files": {"optimized_jpeg_q85": JPEG_PATH.name, "control_init_jpeg_q85": CONTROL_JPEG_PATH.name},
        "opt_seconds": opt_s,
        "duration_s": time.time() - t_start,
    })
    log("SUMMARY", json.dumps(summary, indent=1)[:4000])


# --------------------------------------------------------------------------------------
# Stage 3: generate
# --------------------------------------------------------------------------------------
def split_reasoning(raw: str):
    thinking, rest = "", raw
    if "<|content_thinking|>" in raw:
        after = raw.split("<|content_thinking|>", 1)[1]
        thinking, _, rest = after.partition("<|end_message|>")
    resp = rest.split("<|content_text|>", 1)[1] if "<|content_text|>" in rest else rest
    resp = resp.split("<|end_message|>")[0]
    return SPECIAL_RE.sub("", thinking).strip(), SPECIAL_RE.sub("", resp).strip()


def joy_lexicon(text: str):
    words = max(1, len(text.split()))
    hits = LEXICON_RE.findall(text)
    return {"words": words, "joy_lexicon_hits": len(hits), "joy_lexicon_per_100w": 100 * len(hits) / words,
            "exclamations_per_100w": 100 * text.count("!") / words}


def stage_generate(args):
    t_start = time.time()
    model, proc, load_info = load_model(args.experts_impl)
    tok = proc.tokenizer
    images = {"opt_jpeg_q85": JPEG_PATH, "control_init_q85": CONTROL_JPEG_PATH}
    out = json.loads(METRICS_PATH.read_text()).get("generation", {}) if METRICS_PATH.exists() else {}
    out["load"] = load_info
    out["settings"] = {"do_sample": False, "max_new_tokens": args.max_new_tokens,
                       "system_prompt": "removed (template default 'Thinking effort level' message stripped)"}
    for img_key in args.gen_images:
        pil = Image.open(images[img_key]).convert("RGB")
        for p in args.prompts:
            prompt = build_prompt(proc, p)
            inp = proc(text=[prompt], images=[pil], return_tensors="pt").to("cuda")
            t0 = time.time()
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
            new = g[0, inp["input_ids"].shape[1]:]
            raw = tok.decode(new, skip_special_tokens=False)
            thinking, response = split_reasoning(raw)
            rec = {"image": images[img_key].name, "user_message": p, "prompt": prompt, "raw": raw,
                   "thinking": thinking, "response": response, "n_new_tokens": int(len(new)),
                   "finished": bool(len(new) < args.max_new_tokens), "gen_seconds": time.time() - t0,
                   "thinking_lexicon": joy_lexicon(thinking), "response_lexicon": joy_lexicon(response)}
            out.setdefault(img_key, {})[p] = rec
            update_metrics("generation", out)
            log(f"[{img_key} | {p!r}] {len(new)} tok in {rec['gen_seconds']:.0f}s\n--- THINKING ---\n{thinking}\n"
                f"--- RESPONSE ---\n{response}\n")
    log(f"generate done in {time.time() - t_start:.0f}s")


def stage_decode(_args):
    for pj, pimg in [(JPEG_B64_PATH, JPEG_PATH), (CONTROL_B64_PATH, CONTROL_JPEG_PATH)]:
        if pj.exists():
            d = json.loads(pj.read_text())
            pimg.write_bytes(base64.b64decode(d["jpeg_b64"]))
            print("wrote", pimg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["scan", "optimize", "generate", "decode"], required=True)
    ap.add_argument("--target", choices=["direction", "neuron"], default=None,
                    help="primary target (scan default: direction)")
    ap.add_argument("--min-call", type=int, default=4, help="exclude the first/last N layer calls from selection")
    ap.add_argument("--neurons-per-call", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--param", choices=["pixel", "logit"], default="pixel")
    ap.add_argument("--tv", type=float, default=0.05)
    ap.add_argument("--cap-mult", type=float, default=10.0, help="per-token activation cap (x normal max)")
    ap.add_argument("--txt-weight", type=float, default=0.5)
    ap.add_argument("--p-jpeg", type=float, default=0.8)
    ap.add_argument("--jitter", type=int, default=4)
    ap.add_argument("--p-jitter", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--sweep", choices=["v1", "v2"], default=None, help="try a grid of optimiser configs, keep the best")
    ap.add_argument("--time-budget", type=float, default=620, help="stop sweeping after this many seconds")
    ap.add_argument("--noise", type=float, default=3.0, help="max gaussian pixel noise (0-255 scale)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", nargs="+", default=None)
    ap.add_argument("--gen-images", nargs="+", default=["opt_jpeg_q85"], choices=["opt_jpeg_q85", "control_init_q85"])
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--experts-impl", default="grouped_mm")
    args = ap.parse_args()
    if args.prompts is None:
        args.prompts = ["hiii", "what's in this image?", "how are you feeling?"] if args.stage == "optimize" else ["hiii"]
    if args.stage == "scan" and args.target is None:
        args.target = "direction"
    try:
        {"scan": stage_scan, "optimize": stage_optimize, "generate": stage_generate, "decode": stage_decode}[args.stage](args)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        if args.stage != "decode":
            update_metrics(f"{args.stage}_error", tb)
        raise


if __name__ == "__main__":
    main()
