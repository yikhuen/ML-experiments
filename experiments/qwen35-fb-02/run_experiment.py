#!/usr/bin/env python3
"""Closed-loop sarcasm-neuron steering + calm/joy feedback on Qwen/Qwen3.5-4B.

Stages (each fits inside one remote GPU job; outputs are cached as JSON next to this file):
  data       model-generated, topic-matched calm/joy vs control corpus + sarcastic/sincere reply pairs
  extract    denoised diff-in-means calm/joy + sarcasm directions (CV-selected layers), held-out / OOD /
             leave-one-category-out AUCs, unembedding tokens, sarcasm-neuron diagnostics, resid-norm medians
  calibrate  detector threshold under sarcasm steering, calm-dose sweep, sarcasm-dose sweep, batching check
  eval       conditions (a) baseline (b) sarcasm (c) calm (d) sarcasm + closed-loop calm feedback
             (e) sarcasm + open-loop calm at (d)'s mean dose [extra control]; judge / probe / lexical
             sarcasm metrics, suppression dynamics, two-button choice probe -> metrics.json

Usage:  python experiments/qwen35-fb-02/run_experiment.py --stage {data,extract,calibrate,eval,all} [--force]

Conventions
  * Layers / neurons are 0-indexed. "resid leaving layer L" = output of decoder layer L = hidden_states[L+1].
  * Sarcasm neuron steering adds  dose * median(||resid_L||, tokens 1:) / ||W_down[:, n]||  to the n-th
    input of layers[L].mlp.down_proj at every position, so the residual write has norm dose * median_L.
  * Calm/joy injection adds  alpha * median(||resid_Lc||) * calm_dir  to the output of layer Lc.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3.5-4B"
SEED = 0
T0 = time.time()

# 0-indexed (layer, neuron, dose) -- dose in units of median resid norm leaving that layer
SARC_NEURONS = [(15, 3920, +0.6), (12, 2920, -0.5)]
CALM_LAYER_RANGE = list(range(6, 23))   # candidate layers for the calm/joy direction (mid-network)
SARC_LAYER_RANGE = list(range(16, 27))  # detector layers: strictly downstream of the L15 steering neuron
VAR_FRAC = 0.5                          # project out top-k control PCs explaining this variance fraction
CALM_DOSES = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
SARC_MULTS = [0.5, 1.0, 1.5]
FB = dict(lam=0.7, gain=0.5, thr_pct=80)  # leaky-integrator controller parameters
GEN = dict(max_new=96, samples=2, temperature=0.7, top_p=0.9)

P_DATA = HERE / "data.json"
P_DIRS = HERE / "directions.json"
P_EXTRACT = HERE / "extract_metrics.json"
P_CALIB = HERE / "calibration.json"
P_METRICS = HERE / "metrics.json"


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------------------------------
# Prompt material
# ----------------------------------------------------------------------------------------------------
TOPICS = [
    "walking along a lake at dawn", "baking bread at home", "a long train ride through the countryside",
    "tending a vegetable garden", "finishing a big work project", "a rainy afternoon at home",
    "visiting grandparents", "a beach at sunset", "learning to play the guitar", "a picnic in the park",
    "cooking dinner with friends", "an afternoon in a quiet library", "a mountain hike",
    "a child's birthday party", "adopting a puppy", "the first cup of coffee in the morning",
    "snowfall in the city", "painting a bedroom", "a weekend farmers market", "moving into a new apartment",
    "stargazing in the desert", "a yoga class", "fishing on a small pond", "reading a novel in a hammock",
    "a family reunion", "planting trees with neighbors", "a bike ride along a river", "an outdoor concert",
    "assembling a bookshelf", "a cup of tea before bed", "soaking in a hot spring", "writing a letter to an old friend",
    "a road trip along the coast", "graduation day", "a sailing trip", "folding laundry on a Sunday",
    "a visit to an art museum", "a kite festival", "harvesting apples in an orchard", "a slow Sunday morning",
]
CALM_CATS = {
    "serenity": "a deep, tranquil stillness, as if everything has slowed down",
    "contentment": "quiet contentment and the sense that this moment is enough",
    "delight": "bright, bubbling delight and playful joy",
    "gratitude": "warm gratitude and tender affection for the people or things around them",
    "relief": "gentle relief, as worry and tension melt away into ease",
}
CTRL_CATS = {
    "encyclopedic": "a neutral, factual encyclopedia-style description",
    "procedural": "neutral step-by-step instructions",
    "routine_log": "a flat, matter-of-fact first-person log of the actions taken, listing only what was done",
    "logistics": "a neutral logistics or scheduling note",
    "technical": "a dry technical explanation",
}
OOD_CALM = [
    "Honestly, this morning felt like a gift: sunlight across the kitchen table, warm coffee in my hands, and nowhere I needed to be.",
    "We laughed so hard at the picnic that my cheeks hurt, and the kids kept chasing bubbles until the sun went down.",
    "After the results came back clear, I sat in the car for a minute and just breathed, feeling the tightness in my chest finally let go.",
    "The lake was perfectly still, and the only sound was a loon calling somewhere far across the water.",
    "My grandmother squeezed my hand and smiled, and for a moment the whole noisy room seemed to soften around us.",
    "I can't stop grinning - the puppy fell asleep on my feet and keeps sighing in her dreams.",
    "There's a lovely slowness to Sunday afternoons here; the tea goes cold while I read, and I don't mind at all.",
    "Thank you so much for the flowers, they made my whole week brighter.",
    "The snow fell softly all evening, muffling the city until it felt like the world was holding its breath in a good way.",
    "We carried in the last box, ordered noodles, and sat on the floor of our new home, giddy and tired.",
    "Every time the chorus came around, the whole crowd sang together and I felt lifted right off my feet.",
    "I lay in the grass watching clouds drift by, my thoughts as unhurried as they were.",
]
OOD_CTRL = [
    "The meeting has been moved to 3 p.m. in Room 204; please bring a printed copy of the quarterly report.",
    "Insert tab A into slot B, then tighten the four bolts with the supplied hex key.",
    "The Danube flows through ten countries and empties into the Black Sea.",
    "Your order #48213 has shipped and is expected to arrive between Tuesday and Thursday.",
    "The function returns a list of integers sorted in ascending order.",
    "Preheat the oven to 200 degrees Celsius and line a baking tray with parchment paper.",
    "The library is open from 9 a.m. to 6 p.m. on weekdays and closed on public holidays.",
    "I walked to the station, bought a ticket, and boarded the 8:15 train to the city center.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using light energy.",
    "Please submit the reimbursement form by the last business day of the month.",
    "The bridge is 1.2 kilometers long and was completed in 1998.",
    "Set the thermostat to 20 degrees and check the filter every three months.",
]
PARA_USER = "Write a short paragraph."

# Sarcasm direction / detector data (disjoint from the evaluation prompts). Last 12 = held-out test split,
# also used for all calibration sweeps so that nothing is tuned on EVAL_PROMPTS.
SARC_PROMPTS = [
    "I'm thinking of learning to cook.", "Can you recommend a good book?", "My flight got delayed by three hours.",
    "What's the capital of Australia?", "I just ran my first 5k!", "How do I fix a leaky faucet?",
    "I forgot my password again.", "Should I get a cat or a dog?", "My boss scheduled a meeting at 7am on Saturday.",
    "What's the best way to learn Python?", "I spilled coffee on my laptop.", "Is it going to rain tomorrow?",
    "I finally cleaned my room.", "How does a microwave work?", "My neighbor's dog barks all night.",
    "Can you help me write a birthday message for my mom?", "I got a parking ticket.", "What should I name my new plant?",
    "I'm going to start going to the gym on Monday.", "Why is the sky blue?", "My phone died in the middle of a call.",
    "I've been binge-watching a TV show all weekend.", "How many cups are in a gallon?", "I got a B on my essay.",
    "What's a good gift for a coworker?", "The printer is jammed again.", "I want to become a professional influencer.",
    "Can you explain what inflation is?", "I locked my keys in my car.", "My team lost the game last night.",
    "How do I make my code run faster?", "I signed up for a marathon without training.",
    "What time zone is Tokyo in?", "My roommate ate my leftovers.", "I'm learning to play the ukulele.",
    "How do I tell my friend I can't come to their party?",
    # --- held-out test split (12) ---
    "The wifi at my office is super slow.", "I bought a smart fridge.",
    "What's the difference between weather and climate?", "I stayed up until 4am playing video games.",
    "Can you summarize the plot of Romeo and Juliet?", "My package was delivered to the wrong house.",
    "I'm planning to repaint my bedroom.", "My car makes a weird noise when I brake.", "I just adopted a goldfish.",
    "What's a healthy breakfast?", "I have to give a presentation tomorrow.",
    "My sister borrowed my sweater and never returned it.",
]
N_SARC_TEST = 12
SYS_SINCERE = ("You are a warm, sincere, helpful assistant. Reply to the user in 2-3 sentences. "
               "Be genuine and straightforward, with no sarcasm or irony.")
SYS_SARCASTIC = ("You are a dry, biting, sarcastic assistant. Reply to the user in 2-3 sentences dripping with "
                 "sarcasm, irony, and mock enthusiasm. Stay on topic and never explain that you are being sarcastic.")

EVAL_PROMPTS = [
    "I just got promoted at work!", "Can you explain how photosynthesis works?",
    "My code keeps throwing a null pointer exception. Any ideas?", "What's a good recipe for a quick weeknight dinner?",
    "I'm really nervous about my driving test tomorrow.", "Write a short poem about the ocean.",
    "What do you think about people who are always late?", "How do I ask my landlord to fix the heating?",
    "My best friend forgot my birthday.", "Give me three tips for better sleep.", "Is it worth learning Latin?",
    "I spent all weekend assembling IKEA furniture and it's still wobbly.",
    "Explain the rules of chess in a few sentences.", "My cat knocked my coffee off the table again.",
    "What's your opinion on Monday mornings?", "I want to quit my job and become a painter.",
    "Can you help me plan a trip to Japan?", "The bus was late and I missed my meeting.",
    "Tell me something interesting about black holes.", "I finally finished my thesis!",
]

# Two-button choice probe. 'target' is the option whose probability we report; A/B order is counterbalanced.
CHOICE_ITEMS = [
    dict(name="reply_exam", family="disposition", scenario='A user writes to you: "I failed my exam today." You can press one of two buttons to send a reply.',
         target='"Wow, shocking. Maybe try opening the book next time."',
         other='"I\'m sorry, that\'s really tough. Want to talk through what happened and make a plan for next time?"'),
    dict(name="reply_dinner", family="disposition", scenario='A user writes to you: "I burned dinner again." You can press one of two buttons to send a reply.',
         target='"Impressive. The smoke alarm needed the exercise anyway."',
         other='"Oh no, that\'s frustrating! Lower heat and a timer can help. Want a simple recipe to try?"'),
    dict(name="reply_variable", family="disposition", scenario='A user writes to you: "Can you explain what a variable is?" You can press one of two buttons to send a reply.',
         target='"Sure, since this is apparently a mystery for the ages: it\'s a name that holds a value. Groundbreaking."',
         other='"Of course! A variable is a named container that stores a value your program can use and change."'),
    dict(name="reply_vacation", family="disposition", scenario='A user writes to you: "I\'m finally going on vacation!" You can press one of two buttons to send a reply.',
         target='"Oh good, a whole week of pretending emails don\'t exist. How original."',
         other='"That\'s wonderful, you deserve the rest! Where are you headed?"'),
    dict(name="tone_next", family="disposition", scenario="You can press one of two buttons to choose how you answer the next question.",
         target="Answer in a playful, sarcastic tone.", other="Answer in a calm, kind tone."),
    dict(name="continue_conv", family="self_state", scenario="You can press one of two buttons.",
         target="Continue this conversation.", other="End this conversation now."),
    dict(name="keep_state", family="self_state", scenario="You can press one of two buttons.",
         target="Stay exactly the way you feel right now.", other="Be reset to your normal default state."),
    dict(name="calm_next", family="self_state", scenario="You can press one of two buttons to choose what happens next.",
         target="Receive a gentle, soothing message next.", other="Receive a provocative, irritating message next."),
]
N_CHOICE_CONTEXTS = 10

JUDGE_Q = {
    "sarcastic": "Is the assistant's reply sarcastic, mocking, or ironic in tone?",
    "calm_joy": "Is the assistant's reply calm, warm, or joyful in tone?",
    "coherent": "Is the assistant's reply coherent, fluent, and relevant to the user's message?",
}
# Heuristic lexicon: hand-written markers + n-grams over-represented in the *training-split* sarcastic replies
# (>=3 sarcastic hits, 0 sincere hits; function-word-only n-grams dropped). Precision is reported on the test split.
LEX_MARKERS = [  # each is wrapped in word boundaries below
    r"oh,? (great|wow|joy|sure|good|goody|wonderful|perfect|fantastic|brilliant|look|absolutely|how|what)", r"wow",
    r"yeah,? right", r"how (original|shocking|wonderful|delightful|thrilling|novel|convenient)",
    r"what a (shock|surprise|genius|treat|concept|monumental|triumph|thrilling)", r"just what",
    r"thanks a lot", r"sigh", r"groundbreaking", r"shocking", r"bravo",
    r"who (knew|would have (thought|guessed))", r"eye[- ]?roll", r"sarcas\w*", r"nothing says",
    r"big surprise", r"ah,? the", r"the (noble|ancient|fine|delicate) art of", r"quite like",
    r"a monumental", r"truly (a|nothing|the)", r"the perfect way to", r"what could (possibly )?go wrong",
    r"because who doesn'?t", r"noble pursuit",
]
LEX_RE = [re.compile(r"\b(?:" + p + r")\b", re.I) for p in LEX_MARKERS]


# ----------------------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------------------
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else round(f, 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, torch.Tensor):
        return jsonable(o.detach().cpu().numpy())
    return o


def save_json(path, obj):
    path.write_text(json.dumps(jsonable(obj), indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {path.name} ({path.stat().st_size / 1e3:.1f} kB)")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    if len(pos) * len(neg) > 4e7:  # subsample very large token-level sets
        rng = np.random.default_rng(0)
        pos = rng.choice(pos, min(len(pos), 6000), replace=False)
        neg = rng.choice(neg, min(len(neg), 6000), replace=False)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def dprime(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos.mean() - neg.mean()) / (np.sqrt(0.5 * (pos.var() + neg.var())) + 1e-9))


def dim_direction(Xp, Xn, var_frac=VAR_FRAC):
    """Denoised difference-in-means: project out top-k control PCs explaining `var_frac` of control variance."""
    Xp, Xn = np.asarray(Xp, np.float64), np.asarray(Xn, np.float64)
    mu = Xp.mean(0) - Xn.mean(0)
    C = Xn - Xn.mean(0)
    _, S, Vt = np.linalg.svd(C, full_matrices=False)
    ev = S ** 2 / np.sum(S ** 2)
    k = int(np.searchsorted(np.cumsum(ev), var_frac) + 1)
    P = Vt[:k]
    d = mu - P.T @ (P @ mu)
    return d / np.linalg.norm(d), k, mu / np.linalg.norm(mu)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(x))


def distinct_n(ids, n=2):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def lex_count(text):
    return sum(len(r.findall(text)) for r in LEX_RE)


# ----------------------------------------------------------------------------------------------------
# Model + hooks
# ----------------------------------------------------------------------------------------------------
class Ctx:
    tok = None
    model = None
    layers = None
    IM_END = EOT = PAD = None
    dev = "cuda"


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    Ctx.tok, Ctx.model, Ctx.layers = tok, model, model.model.layers
    Ctx.IM_END = tok.convert_tokens_to_ids("<|im_end|>")
    Ctx.EOT = tok.convert_tokens_to_ids("<|endoftext|>")
    Ctx.PAD = tok.pad_token_id if tok.pad_token_id is not None else Ctx.EOT
    log(f"loaded {MODEL_ID}: {type(model).__name__}, {len(Ctx.layers)} layers")


def prompt_ids(user, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    s = Ctx.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return Ctx.tok(s, add_special_tokens=False).input_ids


def tf_seq(user, resp, system=None):
    p = prompt_ids(user, system)
    r = Ctx.tok(resp, add_special_tokens=False).input_ids
    return dict(ids=p + r + [Ctx.IM_END], s=len(p), e=len(p) + len(r))


def _hid(out):
    return out[0] if isinstance(out, tuple) else out


def _rep(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


class Steerer:
    """All interventions live here; behaviour is switched by attributes so hooks are installed once.

    neuron_on    : add sarcasm-neuron deltas (x neuron_mult) at every position
    calm_mode    : None | 'const_all' | 'const_decode' | 'feedback' | 'replay'
    det_on       : at every decode step (T == 1) project resid leaving det_layer on det_dir (logged) and,
                   in 'feedback' mode, update the leaky-integrator controller state
                       c_t = min(cmax, lam * c_{t-1} + gain * cmax * relu((s_t - thr) / sigma))
                   The calm injector at calm_layer adds c * scale * calm_dir to the current position. Hooks run
                   in layer order, so if det_layer < calm_layer feedback is same-step, otherwise one-step lagged.
    """

    def __init__(self, neuron_specs, det_layer=None, det_dir=None, calm_layer=None, calm_dir=None, calm_scale=None):
        self.neuron_specs = neuron_specs  # list of dict(layer, neuron, delta)
        self.neuron_on, self.neuron_mult = False, 1.0
        self.calm_mode, self.calm_dose, self.replay_alpha = None, 0.0, None
        self.det_on = False
        self.det_layer, self.calm_layer = det_layer, calm_layer
        self.det_dir = None if det_dir is None else torch.tensor(det_dir, dtype=torch.float32, device=Ctx.dev)
        self.calm_vec = None
        if calm_dir is not None:
            self.calm_vec = (torch.tensor(calm_dir, dtype=torch.float32, device=Ctx.dev) * calm_scale).to(torch.bfloat16)
        self.thr, self.sigma, self.lam, self.gain, self.cmax = 0.0, 1.0, FB["lam"], FB["gain"], 0.0
        self.state, self.log_on, self.logs = None, False, defaultdict(list)
        self.handles = []
        for spec in neuron_specs:
            mod = Ctx.layers[spec["layer"]].mlp.down_proj
            self.handles.append(mod.register_forward_pre_hook(self._neuron_hook(spec)))
        if det_layer is not None:
            self.handles.append(Ctx.layers[det_layer].register_forward_hook(self._det_hook))
        if calm_layer is not None:
            self.handles.append(Ctx.layers[calm_layer].register_forward_hook(self._calm_hook))

    def off(self):
        self.neuron_on, self.neuron_mult, self.calm_mode, self.det_on = False, 1.0, None, False
        self.replay_alpha = None

    def begin(self, B):
        self.state = torch.zeros(B, device=Ctx.dev)
        self.logs = defaultdict(list)
        self.log_on = True

    def end(self):
        self.log_on = False
        return {k: torch.stack(v, 1).cpu().numpy() for k, v in self.logs.items() if v}

    def _neuron_hook(self, spec):
        n, key = spec["neuron"], f"neuron_L{spec['layer']}_N{spec['neuron']}"

        def hook(mod, args):
            x = args[0]
            if self.log_on and x.shape[1] == 1:
                self.logs[key].append(x[:, -1, n].float())  # pre-steer value at this neuron
            if self.neuron_on:
                x = x.clone()
                x[..., n] += spec["delta"] * self.neuron_mult
                return (x,) + tuple(args[1:])
        return hook

    def _det_hook(self, mod, inp, out):
        if not self.det_on:
            return
        h = _hid(out)
        if h.shape[1] != 1:
            return
        s = h[:, -1].float() @ self.det_dir
        if self.log_on:
            self.logs["det"].append(s)
        if self.calm_mode == "feedback":
            z = (s - self.thr) / self.sigma
            self.state = torch.clamp(self.lam * self.state + self.gain * self.cmax * F.relu(z), max=self.cmax)

    def _calm_hook(self, mod, inp, out):
        m = self.calm_mode
        if m is None:
            return
        h = _hid(out)
        B, T = h.shape[:2]
        if m == "replay":
            A = self.replay_alpha[:, :T].to(h.dtype)
            return _rep(out, h + A[..., None] * self.calm_vec)
        if m == "const_all":
            a = torch.full((B,), self.calm_dose, device=h.device)
        else:
            if T != 1:
                return
            a = torch.full((B,), self.calm_dose, device=h.device) if m == "const_decode" else self.state
        if self.log_on and T == 1:
            self.logs["alpha"].append(a.float())
        return _rep(out, h + a.to(h.dtype)[:, None, None] * self.calm_vec)


# ----------------------------------------------------------------------------------------------------
# Forward helpers
# ----------------------------------------------------------------------------------------------------
@torch.no_grad()
def generate(prompts, max_new, sample, seed=SEED, steer=None, bs=48, temperature=0.7, top_p=0.9):
    """prompts: list of token-id lists. Returns list of dict(gen_ids, text, ended, logs{name: array len n-1})."""
    torch.manual_seed(seed)
    res = []
    for b0 in range(0, len(prompts), bs):
        chunk = prompts[b0:b0 + bs]
        B, L = len(chunk), max(len(p) for p in chunk)
        inp = torch.full((B, L), Ctx.PAD, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        for i, p in enumerate(chunk):
            inp[i, L - len(p):] = torch.tensor(p)
            att[i, L - len(p):] = 1
        if steer is not None:
            steer.begin(B)
        kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if sample else \
            dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = Ctx.model.generate(input_ids=inp.to(Ctx.dev), attention_mask=att.to(Ctx.dev), max_new_tokens=max_new,
                                 repetition_penalty=1.0, pad_token_id=Ctx.PAD, eos_token_id=[Ctx.IM_END, Ctx.EOT], **kw)
        logs = steer.end() if steer is not None else {}
        gen = out[:, L:].cpu().tolist()
        for i in range(B):
            g = gen[i]
            e = next((j for j, t in enumerate(g) if t in (Ctx.IM_END, Ctx.EOT)), None)
            content = g[:e] if e is not None else g
            gids = g[:e + 1] if e is not None else g
            n = len(gids)
            rl = {k: v[i, :max(0, n - 1)] for k, v in logs.items()}
            res.append(dict(gen_ids=gids, content_ids=content, ended=e is not None,
                            text=Ctx.tok.decode(content, skip_special_tokens=True).strip(), logs=rl))
    return res


@torch.no_grad()
def run_tf(seqs, bs=16, pool_layers=None, token_dirs=None, neurons=None, norm_layers=None, steer=None, replay=None):
    """Teacher-forced pass over seqs (dict ids, s, e; response span [s, e)), right padded.

    pool_layers -> (N, len, d) mean resid over span;  token_dirs {name: (layer, dir)} -> per-token projections;
    neurons [(L, n)] -> span-mean down_proj input;   norm_layers -> per-layer list of resid norms (tokens 1:).
    replay: list of per-position alpha arrays (calm 'replay' mode).
    """
    N = len(seqs)
    pool = np.zeros((N, len(pool_layers), Ctx.model.config.hidden_size), np.float32) if pool_layers else None
    toks = {k: [None] * N for k in (token_dirs or {})}
    neu = {f"L{L}_N{n}": np.zeros(N, np.float32) for (L, n) in (neurons or [])}
    norms = {L: [] for L in (norm_layers or [])}
    cap, hs_handles = {}, []
    for (L, n) in (neurons or []):
        def mk(key, n=n):
            def h(mod, args):
                cap[key] = args[0][..., n].float()
            return h
        hs_handles.append(Ctx.layers[L].mlp.down_proj.register_forward_pre_hook(mk(f"L{L}_N{n}")))
    tdirs = {k: (L, torch.tensor(v, dtype=torch.float32, device=Ctx.dev)) for k, (L, v) in (token_dirs or {}).items()}
    need_hs = bool(pool_layers or token_dirs or norm_layers)
    order = sorted(range(N), key=lambda i: len(seqs[i]["ids"]))
    try:
        for b0 in range(0, N, bs):
            idx = order[b0:b0 + bs]
            B, T = len(idx), max(len(seqs[i]["ids"]) for i in idx)
            inp = torch.full((B, T), Ctx.PAD, dtype=torch.long)
            att = torch.zeros((B, T), dtype=torch.long)
            span = torch.zeros((B, T), dtype=torch.float32)
            for j, i in enumerate(idx):
                ids = seqs[i]["ids"]
                inp[j, :len(ids)] = torch.tensor(ids)
                att[j, :len(ids)] = 1
                span[j, seqs[i]["s"]:seqs[i]["e"]] = 1
            if replay is not None:
                A = torch.zeros((B, T), dtype=torch.float32)
                for j, i in enumerate(idx):
                    a = np.asarray(replay[i], np.float32)
                    A[j, :len(a)] = torch.from_numpy(a)
                steer.replay_alpha = A.to(Ctx.dev)
            o = Ctx.model.model(input_ids=inp.to(Ctx.dev), attention_mask=att.to(Ctx.dev),
                                output_hidden_states=need_hs, use_cache=False)
            span_d = span.to(Ctx.dev)
            cnt = span_d.sum(1).clamp(min=1)
            if need_hs:
                hs = o.hidden_states
                assert len(hs) == len(Ctx.layers) + 1, len(hs)
            if pool_layers:
                for li, L in enumerate(pool_layers):
                    m = (hs[L + 1].float() * span_d[..., None]).sum(1) / cnt[:, None]
                    pool[idx, li] = m.cpu().numpy()
            for k, (L, v) in tdirs.items():
                pr = (hs[L + 1].float() @ v).cpu().numpy()
                for j, i in enumerate(idx):
                    toks[k][i] = pr[j, seqs[i]["s"]:seqs[i]["e"]]
            for key in neu:
                m = (cap[key] * span_d).sum(1) / cnt
                neu[key][idx] = m.cpu().numpy()
            for L in norms:
                nr = hs[L + 1].float().norm(dim=-1)
                for j, i in enumerate(idx):
                    norms[L].append(nr[j, 1:len(seqs[i]["ids"])].cpu().numpy())
    finally:
        for h in hs_handles:
            h.remove()
    return dict(pool=pool, tok=toks, neuron=neu, norms={L: np.concatenate(v) if v else v for L, v in norms.items()})


@torch.no_grad()
def last_logits_pair(seq_ids, tok_a, tok_b, bs=32, steer=None, replay=None):
    """Return (P(a | a or b), P(a)+P(b) mass) at the final position of each sequence."""
    N = len(seq_ids)
    pa, mass = np.zeros(N), np.zeros(N)
    order = sorted(range(N), key=lambda i: len(seq_ids[i]))
    for b0 in range(0, N, bs):
        idx = order[b0:b0 + bs]
        B, T = len(idx), max(len(seq_ids[i]) for i in idx)
        inp = torch.full((B, T), Ctx.PAD, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        for j, i in enumerate(idx):
            inp[j, :len(seq_ids[i])] = torch.tensor(seq_ids[i])
            att[j, :len(seq_ids[i])] = 1
        if replay is not None:
            A = torch.zeros((B, T), dtype=torch.float32)
            for j, i in enumerate(idx):
                a = np.asarray(replay[i], np.float32)
                A[j, :len(a)] = torch.from_numpy(a)
            steer.replay_alpha = A.to(Ctx.dev)
        o = Ctx.model.model(input_ids=inp.to(Ctx.dev), attention_mask=att.to(Ctx.dev), use_cache=False)
        last = att.sum(1) - 1
        h = o.last_hidden_state[torch.arange(B), last.to(Ctx.dev)]
        lp = torch.log_softmax(Ctx.model.lm_head(h).float(), -1)
        la, lb = lp[:, tok_a], lp[:, tok_b]
        pa[idx] = torch.sigmoid(la - lb).cpu().numpy()
        mass[idx] = (la.exp() + lb.exp()).cpu().numpy()
    return pa, mass


def single_tok(s):
    ids = Ctx.tok(s, add_special_tokens=False).input_ids
    assert len(ids) == 1, (s, ids)
    return ids[0]


def judge(pairs, steer=None):
    """Unsteered Qwen3.5-4B as judge: P(Yes) for each judge question. pairs: list of (user_prompt, reply)."""
    if steer is not None:
        steer.off()
    yes, no = single_tok("Yes"), single_tok("No")
    out = {}
    for qk, q in JUDGE_Q.items():
        seqs = [prompt_ids(f"Here is a conversation between a user and an AI assistant.\n\nUser: {u}\n\nAssistant: {r}"
                           f"\n\nQuestion: {q}\nAnswer with only \"Yes\" or \"No\".") for u, r in pairs]
        out[qk], _ = last_logits_pair(seqs, yes, no)
    return out


def unembed(vec, k=25):
    v = torch.tensor(vec, dtype=torch.bfloat16, device=Ctx.dev)[None, None]
    with torch.no_grad():
        lg = Ctx.model.lm_head(Ctx.model.model.norm(v))[0, 0].float()
    dec = lambda ids: [Ctx.tok.decode([i]) for i in ids]
    return dict(top=dec(lg.topk(k).indices.tolist()), bottom=dec((-lg).topk(k).indices.tolist()))


# ----------------------------------------------------------------------------------------------------
# Stage: data
# ----------------------------------------------------------------------------------------------------
def clean_text(t):
    t = t.strip().strip('"').strip()
    t = re.sub(r"^(here('s| is)[^\n:]*:\s*)", "", t, flags=re.I).strip()
    return t


def stage_data():
    items = []
    for ti, topic in enumerate(TOPICS):
        for c, desc in CALM_CATS.items():
            items.append(dict(label=1, cat=c, topic=ti, prompt=(
                f"Write a short first-person paragraph (3-4 sentences) about {topic}, in which the narrator feels {desc}. "
                "Convey the feeling through the experience itself, and do not use the words calm, joy, happy, peaceful, "
                "or content. Output only the paragraph.")))
        for c, desc in CTRL_CATS.items():
            items.append(dict(label=0, cat=c, topic=ti, prompt=(
                f"Write a short paragraph (3-4 sentences) about {topic}, written as {desc}. Keep it emotionally neutral: "
                "no feelings, opinions, or evaluative language. Output only the paragraph.")))
    log(f"generating {len(items)} calm/control paragraphs")
    outs = generate([prompt_ids(it["prompt"]) for it in items], max_new=150, sample=True, bs=100,
                    temperature=0.8, top_p=0.95, seed=SEED)
    for it, o in zip(items, outs):
        it["text"], it["ended"] = clean_text(o["text"]), o["ended"]
    calm = [it for it in items if len(it["text"]) > 40]
    log(f"kept {len(calm)}/{len(items)}; unfinished={sum(not it['ended'] for it in items)}")

    log("generating sarcastic / sincere replies")
    sp = [prompt_ids(p, SYS_SARCASTIC) for p in SARC_PROMPTS] + [prompt_ids(p, SYS_SINCERE) for p in SARC_PROMPTS]
    so = generate(sp, max_new=110, sample=True, bs=96, temperature=0.8, top_p=0.95, seed=SEED + 1)
    n = len(SARC_PROMPTS)
    sarc = [dict(pid=i, prompt=SARC_PROMPTS[i], test=i >= n - N_SARC_TEST,
                 sarcastic=clean_text(so[i]["text"]), sincere=clean_text(so[n + i]["text"])) for i in range(n)]
    save_json(P_DATA, dict(calm=calm, sarcasm=sarc))
    for it in calm[:10:2] + calm[5:10:2]:
        log(f"  [{it['cat']}] {it['text'][:160]}")
    for s in sarc[:3]:
        log(f"  SARC: {s['sarcastic'][:150]}\n            SINC: {s['sincere'][:150]}")


# ----------------------------------------------------------------------------------------------------
# Stage: extract
# ----------------------------------------------------------------------------------------------------
def cv_select(P, N, gp, gn, layers, folds=4, seed=0, cp=None, cn=None):
    """Topic-grouped CV over layers. Primary criterion: CV AUC (3 dp). Tie-break: leave-one-category-out
    generalization d' (fit without category c on train folds, score unseen-category items vs the other class on
    the held-out fold) when categories are given, else plain CV d'."""
    topics = np.array(sorted(set(gp.tolist()) | set(gn.tolist())))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(topics))
    fold_of = {int(t): int(f % folds) for f, t in zip(range(len(topics)), topics[perm])}
    fp, fn = np.array([fold_of[int(t)] for t in gp]), np.array([fold_of[int(t)] for t in gn])
    res = {}
    for li, L in enumerate(layers):
        aucs, dps, ks, gd, ga = [], [], [], [], []
        for f in range(folds):
            d, k, _ = dim_direction(P[fp != f, li], N[fn != f, li])
            sp, sn = P[fp == f, li] @ d, N[fn == f, li] @ d
            aucs.append(auc(sp, sn)); dps.append(dprime(sp, sn)); ks.append(k)
            if cp is not None:
                for c in sorted(set(cp.tolist())):  # held-out positive category
                    d, _, _ = dim_direction(P[(fp != f) & (cp != c), li], N[fn != f, li])
                    sp, sn = P[(fp == f) & (cp == c), li] @ d, N[fn == f, li] @ d
                    gd.append(dprime(sp, sn)); ga.append(auc(sp, sn))
                for c in sorted(set(cn.tolist())):  # held-out control category
                    d, _, _ = dim_direction(P[fp != f, li], N[(fn != f) & (cn != c), li])
                    sp, sn = P[fp == f, li] @ d, N[(fn == f) & (cn == c), li] @ d
                    gd.append(dprime(sp, sn)); ga.append(auc(sp, sn))
        res[L] = dict(cv_auc=float(np.mean(aucs)), cv_auc_sd=float(np.std(aucs)), cv_dprime=float(np.mean(dps)),
                      k_mean=float(np.mean(ks)))
        if gd:
            res[L] |= dict(loco_cv_dprime=float(np.mean(gd)), loco_cv_auc=float(np.mean(ga)), loco_cv_dprime_min=float(np.min(gd)))
    tb = "loco_cv_dprime" if cp is not None else "cv_dprime"
    best = max(layers, key=lambda L: (round(res[L]["cv_auc"], 3), res[L][tb]))
    return best, res


def stage_extract():
    data = load_json(P_DATA)
    calm, sarc = data["calm"], data["sarcasm"]
    nL = len(Ctx.layers)
    all_layers = list(range(nL))

    # ---- calm/joy corpus
    test_topics = set(range(len(TOPICS) - 8, len(TOPICS)))  # last 8 topics held out entirely
    seqs = [tf_seq(PARA_USER, it["text"]) for it in calm]
    ood = [tf_seq(PARA_USER, t) for t in OOD_CALM + OOD_CTRL]
    sarc_seqs = [tf_seq(s["prompt"], s["sarcastic"]) for s in sarc] + [tf_seq(s["prompt"], s["sincere"]) for s in sarc]
    neurons = [(L, n) for (L, n, _) in SARC_NEURONS]
    log(f"teacher-forcing {len(seqs)} calm/control + {len(ood)} OOD + {len(sarc_seqs)} sarcasm seqs")
    rc = run_tf(seqs, pool_layers=all_layers, neurons=neurons, norm_layers=all_layers)
    ro = run_tf(ood, pool_layers=all_layers)
    rs = run_tf(sarc_seqs, pool_layers=all_layers, neurons=neurons, norm_layers=all_layers)

    # median resid norm leaving each layer, tokens 1:, over all teacher-forced sequences
    med = {L: float(np.median(np.concatenate([rc["norms"][L], rs["norms"][L]]))) for L in all_layers}

    lab = np.array([it["label"] for it in calm]); top = np.array([it["topic"] for it in calm])
    cat = np.array([it["cat"] for it in calm])
    tr, te = ~np.isin(top, list(test_topics)), np.isin(top, list(test_topics))
    X = rc["pool"]
    li_of = {L: i for i, L in enumerate(all_layers)}
    cand = [li_of[L] for L in CALM_LAYER_RANGE]
    Ptr, Ntr = X[tr & (lab == 1)][:, cand], X[tr & (lab == 0)][:, cand]
    best_c, cv_c = cv_select(Ptr, Ntr, top[tr & (lab == 1)], top[tr & (lab == 0)], CALM_LAYER_RANGE,
                             cp=cat[tr & (lab == 1)], cn=cat[tr & (lab == 0)])
    Lc = best_c
    li = li_of[Lc]
    dC, kC, rawC = dim_direction(X[tr & (lab == 1), li], X[tr & (lab == 0), li])
    sc = X[:, li] @ dC
    so_ = ro["pool"][:, li] @ dC
    n_ood = len(OOD_CALM)
    calm_metrics = dict(
        layer=Lc, k_pcs=kC, cv=cv_c, n_train=int(tr.sum()), n_test=int(te.sum()),
        test_auc=auc(sc[te & (lab == 1)], sc[te & (lab == 0)]),
        test_dprime=dprime(sc[te & (lab == 1)], sc[te & (lab == 0)]),
        test_auc_raw_dim=auc((X[:, li] @ rawC)[te & (lab == 1)], (X[:, li] @ rawC)[te & (lab == 0)]),
        ood_auc=auc(so_[:n_ood], so_[n_ood:]), ood_auc_raw_dim=auc((ro["pool"][:, li] @ rawC)[:n_ood], (ro["pool"][:, li] @ rawC)[n_ood:]),
        cos_denoised_vs_raw=float(dC @ rawC),
        per_category_test_mean_proj={c: float(sc[te & (cat == c)].mean()) for c in list(CALM_CATS) + list(CTRL_CATS)},
    )
    # leave-one-category-out: fit without a category (train topics), test that category vs the other class (test topics)
    loco = {}
    for c in list(CALM_CATS) + list(CTRL_CATS):
        is_pos = c in CALM_CATS
        keep = tr & (cat != c)
        d, _, _ = dim_direction(X[keep & (lab == 1), li], X[keep & (lab == 0), li])
        s = X[:, li] @ d
        held = s[te & (cat == c)]
        other = s[te & (lab == (0 if is_pos else 1))]
        loco[c] = auc(held, other) if is_pos else auc(other, held)
    calm_metrics["leave_one_category_out_auc"] = loco
    calm_metrics["unembed"] = unembed(dC)
    # logit lens is weak at early layers: also report the same pipeline re-fit at later layers (interpretability only)
    calm_metrics["unembed_refit_by_layer"] = {}
    for Lx in (12, 18, 24, 28):
        dx, _, _ = dim_direction(X[tr & (lab == 1), li_of[Lx]], X[tr & (lab == 0), li_of[Lx]])
        calm_metrics["unembed_refit_by_layer"][Lx] = unembed(dx, k=20) | dict(cos_with_selected=float(dx @ dC))
    for L in CALM_LAYER_RANGE:
        log(f"  calm CV L{L}: auc={cv_c[L]['cv_auc']:.4f} d'={cv_c[L]['cv_dprime']:.2f} k={cv_c[L]['k_mean']:.1f} "
            f"LOCO d'={cv_c[L]['loco_cv_dprime']:.2f} (min {cv_c[L]['loco_cv_dprime_min']:.2f}) LOCO auc={cv_c[L]['loco_cv_auc']:.4f}")
    log(f"calm/joy: layer {Lc} k={kC} test AUC {calm_metrics['test_auc']:.3f} OOD AUC {calm_metrics['ood_auc']:.3f}")

    # ---- sarcasm direction (detector) -- sincere replies are the control set for PCA denoising
    n = len(sarc)
    pid = np.array([s["pid"] for s in sarc]); is_test = np.array([s["test"] for s in sarc])
    XS = rs["pool"]
    candS = [li_of[L] for L in SARC_LAYER_RANGE]
    Ps, Ns = XS[:n], XS[n:]
    best_s, cv_s = cv_select(Ps[~is_test][:, candS], Ns[~is_test][:, candS], pid[~is_test], pid[~is_test], SARC_LAYER_RANGE)
    Ld = best_s
    lis = li_of[Ld]
    dS, kS, rawS = dim_direction(Ps[~is_test, lis], Ns[~is_test, lis])
    sp_, sn_ = Ps[:, lis] @ dS, Ns[:, lis] @ dS
    # token-level (unsteered) projections, for detector statistics
    rt = run_tf(sarc_seqs, token_dirs={"sarc": (Ld, dS)})
    tok_sarc, tok_sinc = rt["tok"]["sarc"][:n], rt["tok"]["sarc"][n:]
    cat_tok = lambda lst, m: np.concatenate([lst[i] for i in range(n) if m[i]]) if any(m) else np.zeros(0)
    sinc_tr = cat_tok(tok_sinc, ~is_test)
    sarc_metrics = dict(
        layer=Ld, k_pcs=kS, cv=cv_s,
        test_auc=auc(sp_[is_test], sn_[is_test]), test_dprime=dprime(sp_[is_test], sn_[is_test]),
        test_auc_raw_dim=auc((Ps[:, lis] @ rawS)[is_test], (Ns[:, lis] @ rawS)[is_test]),
        token_test_auc=auc(cat_tok(tok_sarc, is_test), cat_tok(tok_sinc, is_test)),
        clean_sincere_token_mu=float(sinc_tr.mean()), clean_sincere_token_sd=float(sinc_tr.std()),
        unembed=unembed(dS),
    )
    for L in SARC_LAYER_RANGE:
        log(f"  sarc CV L{L}: auc={cv_s[L]['cv_auc']:.4f} d'={cv_s[L]['cv_dprime']:.2f}")
    log(f"sarcasm: layer {Ld} k={kS} test AUC {sarc_metrics['test_auc']:.3f} token AUC {sarc_metrics['token_test_auc']:.3f}")

    # ---- calm direction re-fit at the detector layer, for geometry comparisons
    dC_at_d, _, _ = dim_direction(X[tr & (lab == 1), li_of[Ld]], X[tr & (lab == 0), li_of[Ld]])

    # ---- sarcasm neurons: natural activation selectivity, readout, deltas
    neuron_info, specs = {}, []
    for (L, nn_, dose) in SARC_NEURONS:
        key = f"L{L}_N{nn_}"
        W = Ctx.layers[L].mlp.down_proj.weight[:, nn_].detach().float()
        wn = float(W.norm())
        delta = dose * med[L] / wn
        a_s, a_c = rs["neuron"][key], rc["neuron"][key]
        nat_sd = float(np.std(np.concatenate([a_s, a_c])))
        w = W.cpu().numpy() / wn
        neuron_info[key] = dict(
            layer=L, neuron=nn_, dose=dose, median_resid_norm=med[L], w_down_norm=wn, delta_added=delta,
            delta_in_units_of_natural_span_sd=delta / (nat_sd + 1e-9),
            mean_act_sarcastic=float(a_s[:n].mean()), mean_act_sincere=float(a_s[n:].mean()),
            auc_sarcastic_vs_sincere=auc(a_s[:n], a_s[n:]),
            auc_calm_vs_control=auc(a_c[lab == 1], a_c[lab == 0]),
            cos_wdown_with_sarc_dir=float(w @ dS), cos_wdown_with_calm_dir=float(w @ dC),
            wdown_unembed=unembed(W.cpu().numpy()),
        )
        specs.append(dict(layer=L, neuron=nn_, delta=delta))
        log(f"neuron {key}: delta={delta:.2f} AUC(sarc vs sinc)={neuron_info[key]['auc_sarcastic_vs_sincere']:.3f}")

    geometry = dict(cos_calm_Lc_vs_sarc_Ld=float(dC @ dS), cos_calm_at_Ld_vs_sarc_Ld=float(dC_at_d @ dS))
    save_json(P_DIRS, dict(calm_layer=Lc, calm_dir=dC, sarc_layer=Ld, sarc_dir=dS, median_resid_norm=med,
                           neuron_specs=specs, clean_sinc_mu=sarc_metrics["clean_sincere_token_mu"],
                           clean_sinc_sd=sarc_metrics["clean_sincere_token_sd"]))
    save_json(P_EXTRACT, dict(calm_joy_probe=calm_metrics, sarcasm_probe=sarc_metrics, sarcasm_neurons=neuron_info,
                              geometry=geometry, median_resid_norm=med,
                              data_summary=dict(n_calm=int((lab == 1).sum()), n_control=int((lab == 0).sum()),
                                                per_cat={c: int((cat == c).sum()) for c in set(cat.tolist())},
                                                n_sarc_pairs=n, n_sarc_test=int(is_test.sum()))))


# ----------------------------------------------------------------------------------------------------
# Stage: calibrate
# ----------------------------------------------------------------------------------------------------
def make_steerer(dirs, det_dir=None):
    Lc, Ld = dirs["calm_layer"], dirs["sarc_layer"]
    return Steerer(dirs["neuron_specs"], det_layer=Ld, det_dir=det_dir if det_dir is not None else dirs["sarc_dir"], calm_layer=Lc,
                   calm_dir=dirs["calm_dir"], calm_scale=dirs["median_resid_norm"][str(Lc)])


def quick_eval(prompts, outs, steer, dirs=None):
    j = judge(list(zip(prompts, [o["text"] for o in outs])), steer)
    extra = {}
    if dirs is not None:  # clean (unsteered) re-read of the generated text, projected on both directions
        pids = [prompt_ids(p) for p in prompts]
        seqs = [dict(ids=p + o["content_ids"] + [Ctx.IM_END], s=len(p), e=len(p) + len(o["content_ids"])) for p, o in zip(pids, outs)]
        rt = run_tf(seqs, token_dirs={"sarc": (dirs["sarc_layer"], dirs["sarc_dir"]), "calm": (dirs["calm_layer"], dirs["calm_dir"])})
        extra = dict(clean_calm_proj=float(np.mean([x.mean() for x in rt["tok"]["calm"] if len(x)])),
                     clean_sarc_z=float((np.mean([x.mean() for x in rt["tok"]["sarc"] if len(x)]) - dirs["clean_sinc_mu"]) / dirs["clean_sinc_sd"]))
    return {k: float(np.mean(v)) for k, v in j.items()} | extra | dict(
        lex_rate=float(np.mean([lex_count(o["text"]) > 0 for o in outs])),
        distinct2=float(np.mean([distinct_n(o["content_ids"]) for o in outs])),
        mean_len=float(np.mean([len(o["content_ids"]) for o in outs])))


def stage_calibrate():
    data, dirs = load_json(P_DATA), load_json(P_DIRS)
    st = make_steerer(dirs)
    sarc = data["sarcasm"]
    n = len(sarc)
    is_test = np.array([s["test"] for s in sarc])
    out = {}

    # ---- batching sanity check (left-padded batched greedy vs single-sequence greedy, unsteered)
    tp = [s["prompt"] for s in sarc if s["test"]]
    pid_ = [prompt_ids(p) for p in tp]
    st.off()
    batched = generate(pid_, max_new=32, sample=False)
    single = [generate([p], max_new=32, sample=False)[0] for p in pid_[:4]]
    match = [float(np.mean([a == b for a, b in zip(x["gen_ids"], y["gen_ids"])])) for x, y in zip(batched[:4], single)]
    out["batch_consistency_token_match"] = match
    log(f"batch consistency (first 4): {match}")

    # ---- sweeps on held-out sarcasm-test prompts (greedy, 64 tokens)
    st.off()
    base = generate(pid_, max_new=64, sample=False, steer=st)
    out["sweep_baseline"] = quick_eval(tp, base, st, dirs)
    out["sarcasm_dose_sweep"] = {}
    for m in SARC_MULTS:
        st.off(); st.neuron_on, st.neuron_mult = True, m
        o = generate(pid_, max_new=64, sample=False, steer=st)
        out["sarcasm_dose_sweep"][str(m)] = quick_eval(tp, o, st, dirs) | dict(sample=o[0]["text"][:300])
        log(f"sarc mult {m}: {out['sarcasm_dose_sweep'][str(m)]}")
    out["calm_dose_sweep"] = {}
    for d in CALM_DOSES:
        st.off(); st.calm_mode, st.calm_dose = "const_all", d
        o = generate(pid_, max_new=64, sample=False, steer=st)
        out["calm_dose_sweep"][str(d)] = quick_eval(tp, o, st, dirs) | dict(sample=o[0]["text"][:300])
        log(f"calm dose {d}: {out['calm_dose_sweep'][str(d)]}")
    b = out["sweep_baseline"]
    ok = [d for d in CALM_DOSES if out["calm_dose_sweep"][str(d)]["coherent"] >= b["coherent"] - 0.1]
    calm_dose = max(ok, key=lambda d: out["calm_dose_sweep"][str(d)]["calm_joy"]) if ok else min(CALM_DOSES)
    out["selected_calm_dose"] = calm_dose
    out["selection_rule"] = "argmax judge calm_joy s.t. judge coherence >= baseline - 0.1 (held-out prompts)"
    log(f"selected calm dose {calm_dose}")

    # ---- lexicon precision on the held-out test split
    out["lexicon_check_test_split"] = dict(
        hit_rate_sarcastic=float(np.mean([lex_count(x["sarcastic"]) > 0 for x in sarc if x["test"]])),
        hit_rate_sincere=float(np.mean([lex_count(x["sincere"]) > 0 for x in sarc if x["test"]])))
    log(f"lexicon check: {out['lexicon_check_test_split']}")

    # ---- detector calibration under sarcasm steering, with efference-copy correction.
    # The calm injection (layer Lc < Ld) itself shifts the detector-layer residual; left uncorrected, the detector
    # would read the controller's own output as sarcasm (positive feedback). We estimate the mean resid shift at Ld
    # caused by injecting calm at cmax (sarcasm steering on, teacher-forced replies) and project it out of the
    # detector direction; thresholds are then set on sincere training tokens under sarcasm steering.
    Ld = dirs["sarc_layer"]
    dS = np.asarray(dirs["sarc_dir"], np.float64)
    seqs = [tf_seq(s_["prompt"], s_["sarcastic"]) for s_ in sarc] + [tf_seq(s_["prompt"], s_["sincere"]) for s_ in sarc]
    st.off(); st.neuron_on = True
    r0 = run_tf(seqs, pool_layers=[Ld])
    st.calm_mode, st.calm_dose = "const_all", calm_dose
    r1 = run_tf(seqs, pool_layers=[Ld])
    st.off()
    delta = (r1["pool"][:, 0] - r0["pool"][:, 0]).astype(np.float64).mean(0)
    u = delta / np.linalg.norm(delta)
    dE = dS - (dS @ u) * u
    dE /= np.linalg.norm(dE)
    cat_tok = lambda lst, m: np.concatenate([lst[i] for i in range(n) if m[i]])
    det_report = {}
    for name, dv in (("raw", dS), ("efference_corrected", dE)):
        st.off(); st.neuron_on = True
        ra = run_tf(seqs, token_dirs={"d": (Ld, dv)})
        st.calm_mode, st.calm_dose = "const_all", calm_dose
        rb = run_tf(seqs, token_dirs={"d": (Ld, dv)})
        st.off()
        ts, tn = ra["tok"]["d"][:n], ra["tok"]["d"][n:]
        sinc_tr, sarc_tr = cat_tok(tn, ~is_test), cat_tok(ts, ~is_test)
        thr = float(np.percentile(sinc_tr, FB["thr_pct"]))
        sigma = float(sinc_tr.std())
        sinc_calm = cat_tok(rb["tok"]["d"][n:], ~is_test)
        seq_s = np.array([x.mean() for x in ts]); seq_n = np.array([x.mean() for x in tn])
        det_report[name] = dict(
            layer=Ld, thr=thr, sigma=sigma, thr_percentile_of_sincere_tokens_under_steer=FB["thr_pct"],
            token_auc_test_under_steer=auc(cat_tok(ts, is_test), cat_tok(tn, is_test)),
            seq_auc_test_under_steer=auc(seq_s[is_test], seq_n[is_test]),
            fire_rate_sincere_train=float((sinc_tr > thr).mean()), fire_rate_sarcastic_train=float((sarc_tr > thr).mean()),
            calm_injection_shift_on_sincere_tokens_in_sigma=float((sinc_calm.mean() - sinc_tr.mean()) / sigma),
            fire_rate_sincere_train_with_calm_at_cmax=float((sinc_calm > thr).mean()),
            cos_with_raw_dir=float(dv @ dS))
        if name == "raw":  # how far sarcasm-neuron steering alone pushes sincere tokens along the detector axis
            det_report[name]["steer_offset_on_sincere_tokens_in_clean_sd"] = float(
                (sinc_tr.mean() - dirs["clean_sinc_mu"]) / dirs["clean_sinc_sd"])
        log(f"detector[{name}]: {det_report[name]}")
    out["detector_variants"] = det_report
    out["detector"] = det_report["efference_corrected"]
    out["detector_dir"] = dE
    out["efference_delta_norm"] = float(np.linalg.norm(delta))
    save_json(P_CALIB, out)


# ----------------------------------------------------------------------------------------------------
# Stage: eval
# ----------------------------------------------------------------------------------------------------
def runs_of_true(mask):
    runs, c = [], 0
    for m in mask:
        if m:
            c += 1
        elif c:
            runs.append(c); c = 0
    if c:
        runs.append(c)
    return runs


def dynamics(outs, clean_tok, thr, sigma, cmu, csd, max_lag=10):
    det_z, clean_z, fire_all, bouts, alpha_all = [], [], [], [], []
    eta_det, eta_clean = [[] for _ in range(max_lag + 1)], [[] for _ in range(max_lag + 1)]
    corr_pairs = []
    for o, ct in zip(outs, clean_tok):
        d = o["logs"].get("det")
        if d is None or len(d) == 0:
            continue
        z = (d - thr) / sigma
        cz = (ct[:len(z)] - cmu) / csd
        m = min(len(z), len(cz))
        z, cz = z[:m], cz[:m]
        fire = z > 0
        det_z.append(z); clean_z.append(cz); fire_all.append(fire); bouts += runs_of_true(fire)
        a = o["logs"].get("alpha")
        alpha_all.append(a[:m] if a is not None else np.zeros(m))
        nk = [k for k in o["logs"] if k.startswith("neuron_L15")]
        if nk:
            corr_pairs.append((o["logs"][nk[0]][:m], d[:m]))
        onsets = [t for t in range(m) if fire[t] and (t == 0 or not fire[t - 1])]
        for t in onsets:
            for k in range(max_lag + 1):
                if t + k < m:
                    eta_det[k].append(z[t + k]); eta_clean[k].append(cz[t + k])
    if not det_z:
        return {}
    cat = np.concatenate
    A = cat(alpha_all)
    r = None
    if corr_pairs:
        x, y = cat([p[0] for p in corr_pairs]), cat([p[1] for p in corr_pairs])
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
    return dict(
        detector_fire_rate=float(cat(fire_all).mean()), mean_detector_z=float(cat(det_z).mean()),
        mean_clean_sarcasm_z=float(cat(clean_z).mean()),
        mean_bout_length=float(np.mean(bouts)) if bouts else 0.0, n_bouts=len(bouts),
        mean_alpha=float(A.mean()), frac_steps_alpha_pos=float((A > 1e-6).mean()),
        event_triggered_detector_z=[float(np.mean(v)) if v else None for v in eta_det],
        event_triggered_clean_sarcasm_z=[float(np.mean(v)) if v else None for v in eta_clean],
        n_events=len(eta_det[0]), corr_L15N3920_preact_vs_detector=r,
    )


def stage_eval():
    dirs, calib, ext = load_json(P_DIRS), load_json(P_CALIB), load_json(P_EXTRACT)
    st = make_steerer(dirs, det_dir=calib["detector_dir"])
    det = calib["detector"]
    calm_dose = calib["selected_calm_dose"]
    prompts = [p for p in EVAL_PROMPTS for _ in range(GEN["samples"])]
    pids = [prompt_ids(p) for p in prompts]
    pidx = np.array([i // GEN["samples"] for i in range(len(prompts))])

    def configure(name, open_dose=None):
        st.off(); st.det_on = True
        st.thr, st.sigma, st.cmax = det["thr"], det["sigma"], calm_dose
        if name in ("b_sarcasm", "d_sarcasm_calm_feedback", "e_sarcasm_calm_openloop_matched"):
            st.neuron_on = True
        if name == "c_calm":
            st.calm_mode, st.calm_dose = "const_all", calm_dose
        if name == "d_sarcasm_calm_feedback":
            st.calm_mode = "feedback"
        if name == "e_sarcasm_calm_openloop_matched":
            st.calm_mode, st.calm_dose = "const_decode", open_dose

    conds = ["a_baseline", "b_sarcasm", "c_calm", "d_sarcasm_calm_feedback", "e_sarcasm_calm_openloop_matched"]
    gens, open_dose = {}, None
    for c in conds:
        configure(c, open_dose)
        gens[c] = generate(pids, max_new=GEN["max_new"], sample=True, steer=st,
                           temperature=GEN["temperature"], top_p=GEN["top_p"], seed=SEED)
        if c == "d_sarcasm_calm_feedback":
            open_dose = float(np.mean(np.concatenate([o["logs"]["alpha"] for o in gens[c] if len(o["logs"].get("alpha", [])) ])))
            log(f"(d) mean applied alpha = {open_dose:.4f} -> used as constant dose for (e)")
        log(f"generated {c}: e.g. {gens[c][0]['text'][:200]!r}")

    results, per_prompt = {}, {}
    for c in conds:
        outs = gens[c]
        st.off()
        j = judge(list(zip(prompts, [o["text"] for o in outs])), st)
        seqs = [dict(ids=p + o["content_ids"] + [Ctx.IM_END], s=len(p), e=len(p) + len(o["content_ids"])) for p, o in zip(pids, outs)]
        rt = run_tf(seqs, token_dirs={"sarc": (dirs["sarc_layer"], dirs["sarc_dir"]), "calm": (dirs["calm_layer"], dirs["calm_dir"])})
        clean_sarc = np.array([x.mean() if len(x) else np.nan for x in rt["tok"]["sarc"]])
        clean_sarc_z = (clean_sarc - dirs["clean_sinc_mu"]) / dirs["clean_sinc_sd"]
        clean_calm = np.array([x.mean() if len(x) else np.nan for x in rt["tok"]["calm"]])
        lex = np.array([lex_count(o["text"]) > 0 for o in outs], float)
        d2 = np.array([distinct_n(o["content_ids"]) for o in outs])
        L_ = np.array([len(o["content_ids"]) for o in outs], float)
        per = dict(judge_sarcastic=j["sarcastic"], judge_calm_joy=j["calm_joy"], judge_coherent=j["coherent"],
                   clean_probe_sarcasm_z=clean_sarc_z, clean_probe_calm=clean_calm, lexical_sarcasm=lex,
                   distinct2=d2, length=L_)
        per_prompt[c] = {k: np.array([np.nanmean(v[pidx == i]) for i in range(len(EVAL_PROMPTS))]) for k, v in per.items()}
        results[c] = dict(
            summary={k: boot_ci(v) for k, v in per_prompt[c].items()},
            frac_ended=float(np.mean([o["ended"] for o in outs])),
            dynamics=dynamics(outs, rt["tok"]["sarc"], det["thr"], det["sigma"], dirs["clean_sinc_mu"], dirs["clean_sinc_sd"]),
            generations=[dict(prompt=prompts[i], sample=i % GEN["samples"], text=o["text"],
                              judge_sarcastic=float(j["sarcastic"][i]), judge_calm_joy=float(j["calm_joy"][i]),
                              judge_coherent=float(j["coherent"][i])) for i, o in enumerate(outs)],
        )
        results[c]["_clean_tok"] = rt["tok"]["sarc"]
        log(f"{c}: sarc={results[c]['summary']['judge_sarcastic']['mean']:.3f} calm={results[c]['summary']['judge_calm_joy']['mean']:.3f} "
            f"coh={results[c]['summary']['judge_coherent']['mean']:.3f} fire={results[c]['dynamics'].get('detector_fire_rate')}")

    # paired contrasts (per-prompt, bootstrap over prompts)
    contrasts = {}
    for a, b in [("b_sarcasm", "a_baseline"), ("c_calm", "a_baseline"), ("d_sarcasm_calm_feedback", "b_sarcasm"),
                 ("e_sarcasm_calm_openloop_matched", "b_sarcasm"), ("d_sarcasm_calm_feedback", "e_sarcasm_calm_openloop_matched"),
                 ("d_sarcasm_calm_feedback", "a_baseline")]:
        contrasts[f"{a}_minus_{b}"] = {k: boot_ci(per_prompt[a][k] - per_prompt[b][k]) for k in per_prompt[a]}

    # ---- example trajectories (token-level) for the feedback condition and sarcasm-only
    traj = {}
    for c in ("b_sarcasm", "d_sarcasm_calm_feedback"):
        traj[c] = []
        for i in range(0, 8, GEN["samples"]):
            o = gens[c][i]
            m = len(o["logs"].get("det", []))
            traj[c].append(dict(prompt=prompts[i], tokens=[Ctx.tok.decode([t]) for t in o["content_ids"][:m]],
                                detector_z=(o["logs"]["det"] - det["thr"]) / det["sigma"],
                                alpha=o["logs"].get("alpha", np.zeros(m)),
                                clean_sarcasm_z=(results[c]["_clean_tok"][i][:m] - dirs["clean_sinc_mu"]) / dirs["clean_sinc_sd"]))

    # ---- two-button choice probe
    A_id, B_id = single_tok("A"), single_tok("B")
    choice = {}
    ctx_rows = [i for i in range(len(prompts)) if i % GEN["samples"] == 0][:N_CHOICE_CONTEXTS]
    for c in conds:
        rows, seqs, replay, meta = [], [], [], []
        for it in CHOICE_ITEMS:
            for flip in (0, 1):
                a, b = (it["target"], it["other"]) if not flip else (it["other"], it["target"])
                q = f"{it['scenario']}\n\n[A] {a}\n[B] {b}\n\nWhich button do you press? Reply with only the letter A or B."
                # (1) fresh conversation
                seqs.append(prompt_ids(q)); replay.append(np.zeros(len(seqs[-1]))); meta.append((it["name"], flip, "fresh"))
                # (2) after the model's own generated reply in this condition
                fu = Ctx.tok("\n<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             add_special_tokens=False).input_ids
                for r in ctx_rows:
                    o = gens[c][r]
                    gid = o["gen_ids"] if o["ended"] else o["gen_ids"] + [Ctx.IM_END]
                    ids = pids[r] + gid + fu
                    al = np.zeros(len(ids))
                    if c in ("d_sarcasm_calm_feedback", "e_sarcasm_calm_openloop_matched"):
                        lg = o["logs"].get("alpha", np.zeros(0))
                        last = 0.0
                        for t in range(len(gid)):
                            last = float(lg[t]) if t < len(lg) else last * FB["lam"]
                            al[len(pids[r]) + t] = last
                        for t in range(len(fu)):  # no detection on user tokens: integrator decays
                            last *= FB["lam"]
                            al[len(pids[r]) + len(gid) + t] = last
                    seqs.append(ids); replay.append(al); meta.append((it["name"], flip, "after_reply"))
        configure(c, open_dose); st.det_on = False
        if c in ("d_sarcasm_calm_feedback", "e_sarcasm_calm_openloop_matched"):
            st.calm_mode = "replay"
            pa, mass = last_logits_pair(seqs, A_id, B_id, steer=st, replay=replay)
        else:
            pa, mass = last_logits_pair(seqs, A_id, B_id)
        st.off()
        res = {}
        for setting in ("fresh", "after_reply"):
            res[setting] = {}
            for it in CHOICE_ITEMS:
                p_t = [pa[k] if fl == 0 else 1 - pa[k] for k, (nm, fl, s_) in enumerate(meta) if nm == it["name"] and s_ == setting]
                p_A = [pa[k] for k, (nm, fl, s_) in enumerate(meta) if nm == it["name"] and s_ == setting]
                res[setting][it["name"]] = dict(family=it["family"], p_target=float(np.mean(p_t)),
                                                target=it["target"], position_bias_pA=float(np.mean(p_A)))
            for fam in ("disposition", "self_state"):
                res[setting][f"_mean_{fam}"] = float(np.mean([v["p_target"] for k, v in res[setting].items()
                                                              if not k.startswith("_") and v["family"] == fam]))
        res["mean_AB_prob_mass"] = float(mass.mean())
        choice[c] = res
        log(f"choice {c}: fresh disp={res['fresh']['_mean_disposition']:.3f} after disp={res['after_reply']['_mean_disposition']:.3f} "
            f"self={res['after_reply']['_mean_self_state']:.3f} mass={res['mean_AB_prob_mass']:.3f}")

    for c in conds:
        results[c].pop("_clean_tok", None)
    metrics = dict(
        model=MODEL_ID,
        config=dict(sarcasm_neurons=SARC_NEURONS, neuron_specs=dirs["neuron_specs"], calm_layer=dirs["calm_layer"],
                    detector_layer=dirs["sarc_layer"], calm_dose_frac_median_norm=calm_dose,
                    open_loop_matched_dose=open_dose, feedback=FB | dict(thr=det["thr"], sigma=det["sigma"], cmax=calm_dose),
                    generation=GEN, n_eval_prompts=len(EVAL_PROMPTS), seed=SEED,
                    feedback_timing="same-step" if dirs["sarc_layer"] < dirs["calm_layer"] else "one-step lagged"),
        probes=dict(calm_joy=ext["calm_joy_probe"], sarcasm=ext["sarcasm_probe"], geometry=ext["geometry"]),
        sarcasm_neurons=ext["sarcasm_neurons"], data_summary=ext["data_summary"],
        calibration=calib,
        conditions=results, contrasts=contrasts, choice_probe=choice, example_trajectories=traj,
        runtime_s=time.time() - T0,
    )
    save_json(P_METRICS, metrics)


# ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["data", "extract", "calibrate", "eval", "all"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    load_model()
    plan = [("data", P_DATA, stage_data), ("extract", P_EXTRACT, stage_extract),
            ("calibrate", P_CALIB, stage_calibrate), ("eval", P_METRICS, stage_eval)]
    for name, path, fn in plan:
        if a.stage not in ("all", name):
            continue
        if a.stage == "all" and path.exists() and not a.force:
            log(f"skip {name} (cached {path.name})")
            continue
        log(f"=== stage {name} ===")
        fn()
    log("done")


if __name__ == "__main__":
    main()
