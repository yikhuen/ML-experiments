#!/usr/bin/env python3
"""Closed-loop sarcasm propensity + conditional calm/joy feedback on Qwen/Qwen3.5-4B.

Pipeline (single script, deterministic, greedy decoding):

1. Sarcasm neuron steering. MLP neurons L15 N3920 (+0.6) and L12 N2920 (-0.5) (0-indexed) are steered at
   the input of ``mlp.down_proj`` by adding  dose * median(||resid leaving layer L||, tokens 1:) / ||W_down[:, n]||
   to coordinate n, i.e. the residual stream receives  dose * median_norm * unit(W_down[:, n])  at every position.

2. Calm/joy axis. Balanced 5-category calm/joy vs 5-category neutral control texts (fb_data.py). Residual
   activations are mean-pooled over tokens 1:. Direction = difference of class means, with the top-k principal
   components that explain 50% of the *control* variance projected out, unit-normalised. The layer is chosen by
   leave-one-category-pair-out cross-validation on the training split; AUC is then reported once on held-out texts.

3. Closed loop. A live sarcasm detector reads the model on every generation step (a residual projection onto a
   sarcasm direction that is orthogonal to the steering write-directions and to the calm axis, or alternatively
   the natural pre-steering activation of the sarcasm neuron L15 N3920). When the reading exceeds a threshold
   calibrated on sarcastic-vs-sincere reply tokens, the calm/joy vector is injected into the residual stream
   with gain proportional to the excess:  g = alpha * clip((s - thr) / (s_ref - thr), 0, G_CLIP).

4. Evaluation on 20 prompts + a two-button choice probe for (a) baseline, (b) sarcasm-only, (c) calm-only,
   (d) sarcasm + conditional calm feedback, plus control conditions (yoked open-loop feedback, random-vector
   feedback, always-on calm, alternative detector). Everything is written to metrics.json (+ traces.json).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fb_data as D  # noqa: E402

# ----------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen3.5-4B"
SEED = 0
SARC_NEURONS = [(15, 3920, +0.6), (12, 2920, -0.5)]  # (layer, neuron, dose), 0-indexed
DET_NEURON = (15, 3920)                               # neuron used by the "neuron" detector
PCA_VAR = 0.50                                        # fraction of control variance projected out
CALM_LAYER_CANDIDATES = list(range(4, 28))            # injection-site candidates for the calm/joy axis
SARC_LAYER_CANDIDATES = list(range(16, 28))           # detector read-out candidates (downstream of both neurons)
TEST_PER_CATEGORY = 4                                 # held-out texts per category (of 16)
SARC_TEST_TRIPLES = 10                                # held-out sarcasm triples (of 40)
SARC_CV_FOLDS = 5
MAX_NEW = int(os.environ.get("FB_MAX_NEW", 80))
CALM_DOSE_ENV = os.environ.get("FB_CALM_DOSE")       # alpha (units of median resid norm at the calm layer); default: rule below
COHERENCE_KEEP = 0.9                                  # calm dose rule: largest sweep dose keeping >= 90% of baseline coherence
G_CLIP = float(os.environ.get("FB_G_CLIP", 2.0))        # closed-loop gain is clipped at G_CLIP * alpha
PRIMARY_DETECTOR_ENV = os.environ.get("FB_DETECTOR")  # "proj" | "neuron"; default: rule below
CALM_DOSE_SWEEP = [0.125, 0.25, 0.5, 0.75, 1.0]
GAIN_SWEEP = [0.5, 2.0]                               # extra closed-loop alphas, as multiples of CALM_DOSE
N_TRACE_SAMPLES = 4
DEV = "cuda"

torch.manual_seed(SEED)
torch.set_grad_enabled(False)
np.random.seed(SEED)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, device_map=DEV).eval()
layers = model.model.layers
N_LAYERS = len(layers)
D_MODEL = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.lm_head.weight.shape[1]
PAD = tok.pad_token_id
EOS_IDS = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id})
log(f"loaded {MODEL_ID}: {N_LAYERS} layers, d_model {model.lm_head.weight.shape[1]}")


def enc(text):
    return tok(text, add_special_tokens=False).input_ids


def chat_text(user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def chat_ids(user):
    return enc(chat_text(user))


def pad_batch(id_lists):
    """Left-pad (verified bit-exact vs. unbatched for this architecture in explore.py)."""
    T = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), T), PAD, dtype=torch.long)
    mask = torch.zeros((len(id_lists), T), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, T - len(x):] = torch.tensor(x, dtype=torch.long)
        mask[i, T - len(x):] = 1
    return ids.to(DEV), mask.to(DEV), [T - len(x) for x in id_lists]


def batches(n, bs):
    return [list(range(i, min(i + bs, n))) for i in range(0, n, bs)]


def single_token(s):
    ids = enc(s)
    assert len(ids) == 1, (s, ids)
    return ids[0]


YES_ID, NO_ID = single_token("Yes"), single_token("No")
A_ID, B_ID = single_token(" A"), single_token(" B")


# ----------------------------------------------------------------------------------------------------------
# Controller: all interventions live in three kinds of hooks whose behaviour is set by ctl.configure(...)
# ----------------------------------------------------------------------------------------------------------
class Controller:
    def __init__(self):
        self.d_det = None        # unit sarcasm read-out direction (layer L_det)
        self.d_calm = None       # unit calm/joy direction (layer L_calm)
        self.vecs = {}           # feedback vectors by name ("calm", "random")
        self.calm_scale = 1.0    # median resid norm at L_calm
        self.thr = {}            # detector kind -> (threshold, reference level)
        self.configure()

    def configure(self, sarc=0.0, calm_mode=None, alpha=0.0, detector=None, schedule=None, fb="calm",
                  capture_full=False, live_last=False):
        """sarc: multiplier on the neuron doses (0 = off).
        calm_mode: None | "const" (alpha at every position) | "closed" (detector-gated, last position of each
                   forward pass = the generation step) | "yoked" (pre-recorded per-step gains, [B, steps]) |
                   "replay" (per-position gains [B, T] in one teacher-forced pass)."""
        self.sarc, self.calm_mode, self.alpha, self.detector = sarc, calm_mode, alpha, detector
        self.schedule, self.fb, self.capture_full, self.live_last = schedule, fb, capture_full, live_last
        self.g = None            # last gain written by the detector (dose units)
        self.pass_idx = 0
        self.log = defaultdict(list)
        self.full = {}

    def gain(self, kind, sig):
        thr, ref = self.thr[kind]
        return self.alpha * ((sig - thr) / (ref - thr)).clamp(0.0, G_CLIP)


ctl = Controller()


def make_neuron_hook(L, n, add):
    key = f"neuron_L{L}"

    def pre(mod, args):
        x = args[0]
        nat = x[..., n].float()  # natural activation, before any steering offset
        if ctl.capture_full:
            ctl.full[key] = nat.clone()
        ctl.log[key].append(nat[:, -1].clone())
        if ctl.detector == "neuron" and (L, n) == DET_NEURON:
            ctl.g = ctl.gain("neuron", nat[:, -1])
        if ctl.sarc != 0.0:
            x = x.clone()
            x[..., n] += ctl.sarc * add
            return (x,)
        return None

    return pre


def det_hook(mod, args, out):
    h = out[0] if isinstance(out, tuple) else out
    p = h.float() @ ctl.d_det  # [B, T]
    if ctl.capture_full:
        ctl.full["proj"] = p.clone()
    ctl.log["proj"].append(p[:, -1].clone())
    if ctl.detector == "proj":
        ctl.g = ctl.gain("proj", p[:, -1])
    return None


def inj_hook(mod, args, out):
    h = out[0] if isinstance(out, tuple) else out
    B = h.shape[0]
    ctl.log["calm_proj"].append((h[:, -1].float() @ ctl.d_calm).clone())  # pre-injection read-out
    mode = ctl.calm_mode
    g_log = torch.zeros(B, device=h.device)
    if mode is not None:
        v = (ctl.vecs[ctl.fb] * ctl.calm_scale).to(h.dtype)
        if mode == "const":
            h = h + ctl.alpha * v
            g_log = g_log + ctl.alpha
        elif mode == "closed":
            g = ctl.g if ctl.g is not None else g_log
            h = h.clone()
            h[:, -1] += g[:, None].to(h.dtype) * v
            g_log = g.float()
        elif mode == "yoked":
            if ctl.pass_idx < ctl.schedule.shape[1]:
                g_log = ctl.schedule[:, ctl.pass_idx].float()
            h = h.clone()
            h[:, -1] += g_log[:, None].to(h.dtype) * v
        elif mode == "replay":
            h = h + ctl.schedule[..., None].to(h.dtype) * v
            if ctl.live_last and ctl.g is not None:  # only non-None here if the detector already ran this pass
                h[:, -1] += ctl.g[:, None].to(h.dtype) * v
                g_log = ctl.g.float()
        else:
            raise ValueError(mode)
    ctl.log["g"].append(g_log.clone())
    ctl.pass_idx += 1
    if mode is None:
        return None
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


# ----------------------------------------------------------------------------------------------------------
# Activation utilities
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def pooled_hidden(id_lists, spans, bs=40):
    """[N, n_layers, d]: mean over span tokens of the residual stream leaving each layer (float64, GPU)."""
    ctl.configure()
    out = []
    for idx in batches(len(id_lists), bs):
        ids, mask, offs = pad_batch([id_lists[i] for i in idx])
        hs = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        H = torch.stack(hs[1:], dim=1)  # [B, n_layers, T, d]
        for j, i in enumerate(idx):
            s, e = spans[i]
            out.append(H[j, :, offs[j] + s: offs[j] + e].double().mean(1))
    return torch.stack(out)


@torch.no_grad()
def resid_norm_medians(id_lists, bs=40):
    """median over tokens 1: of ||resid leaving layer L|| for every layer."""
    ctl.configure()
    norms = [[] for _ in range(N_LAYERS)]
    for idx in batches(len(id_lists), bs):
        ids, mask, offs = pad_batch([id_lists[i] for i in idx])
        hs = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        for L in range(N_LAYERS):
            nrm = hs[L + 1].float().norm(dim=-1)
            for j in range(len(idx)):
                norms[L].append(nrm[j, offs[j] + 1:])
    return [torch.cat(x).median().item() for x in norms]


@torch.no_grad()
def capture_tokens(id_lists, spans, cond=None, schedules=None, bs=32):
    """Teacher-forced passes; returns per-example token-level detector signals over the span."""
    out = []
    for idx in batches(len(id_lists), bs):
        ids, mask, offs = pad_batch([id_lists[i] for i in idx])
        kw = dict(cond or {})
        if schedules is not None:
            G = torch.zeros(ids.shape, device=DEV)
            for j, i in enumerate(idx):
                start, g = schedules[i]
                G[j, offs[j] + start: offs[j] + start + len(g)] = torch.tensor(g, device=DEV)
            kw.update(calm_mode="replay", schedule=G)
        ctl.configure(capture_full=True, **kw)
        model.model(input_ids=ids, attention_mask=mask)
        for j, i in enumerate(idx):
            s, e = spans[i]
            out.append({k: v[j, offs[j] + s: offs[j] + e].cpu().numpy() for k, v in ctl.full.items()})
    ctl.configure()
    return out


def fit_direction(Xp, Xn, var=PCA_VAR):
    """Denoised difference-in-means: project the top-k control PCs (>= var of control variance) out, normalise."""
    diff = Xp.mean(0) - Xn.mean(0)
    Xc = Xn - Xn.mean(0)
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    ev = S ** 2 / (S ** 2).sum()
    k = int(torch.searchsorted(torch.cumsum(ev, 0), torch.tensor(var, dtype=ev.dtype, device=ev.device)).item()) + 1
    k = min(k, Vt.shape[0])
    V = Vt[:k]
    d = diff - V.T @ (V @ diff)
    info = dict(k=k, var_explained=float(ev[:k].sum()), raw_diff_norm=float(diff.norm()),
                denoised_norm=float(d.norm()), frac_norm_removed=float(1 - d.norm() / diff.norm()))
    return d / d.norm(), info


def auc(pos, neg):
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def dprime(pos, neg):
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    sd = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
    return float((pos.mean() - neg.mean()) / (sd + 1e-12))


def cv_layer_table(Xp, Xn, gp, gn):
    """Grouped CV for every layer: fit on all groups but one, score the held-out group."""
    folds = sorted(set(gp.tolist()) | set(gn.tolist()))
    gp_t, gn_t = torch.tensor(gp, device=Xp.device), torch.tensor(gn, device=Xn.device)
    table = []
    for L in range(Xp.shape[1]):
        aucs, dps, ks = [], [], []
        for f in folds:
            d, info = fit_direction(Xp[gp_t != f, L], Xn[gn_t != f, L])
            sp, sn = (Xp[gp_t == f, L] @ d).cpu().numpy(), (Xn[gn_t == f, L] @ d).cpu().numpy()
            aucs.append(auc(sp, sn)); dps.append(dprime(sp, sn)); ks.append(info["k"])
        table.append(dict(layer=L, cv_auc=float(np.mean(aucs)), cv_auc_min=float(np.min(aucs)),
                          cv_dprime=float(np.mean(dps)), k_mean=float(np.mean(ks))))
    return table


def select_layer(table, candidates):
    """Best mean CV AUC; ties (to 1e-4) broken by mean CV d'."""
    rows = [r for r in table if r["layer"] in candidates]
    return max(rows, key=lambda r: (round(r["cv_auc"], 4), r["cv_dprime"]))["layer"]


def unembed_top(d, k=30):
    """Direct logit lens of a residual direction through the final RMSNorm gain and the unembedding."""
    gamma = model.model.norm.weight.float()
    lg = model.lm_head.weight.float() @ (gamma * d.float())
    return dict(positive=[tok.decode([i]) for i in lg.topk(k).indices.tolist()],
                negative=[tok.decode([i]) for i in (-lg).topk(k).indices.tolist()])


# ----------------------------------------------------------------------------------------------------------
# Generation, judging, probing
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def generate(prompt_ids, cond, max_new=MAX_NEW):
    """Greedy batched generation under a condition; returns per-example ids/text and per-step hook traces."""
    ids, mask, _ = pad_batch(prompt_ids)
    ctl.configure(**cond)
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                         eos_token_id=EOS_IDS, pad_token_id=PAD)
    logs = {k: torch.stack(v, 0).T.cpu().numpy() for k, v in ctl.log.items()}  # [B, passes]
    ctl.configure()
    new = out[:, ids.shape[1]:].tolist()
    n_pass_total = logs["g"].shape[1]
    assert n_pass_total == len(new[0]), (n_pass_total, len(new[0]))
    res = []
    for i, g in enumerate(new):
        n = next((j for j, t in enumerate(g) if t in EOS_IDS), len(g))
        n_pass = min(n + 1, n_pass_total)  # passes that ran on real (non-finished) context
        res.append(dict(ids=g[:n], text=tok.decode(g[:n], skip_special_tokens=True), n_tokens=n, hit_eos=n < len(g),
                        emitted=[tok.decode([t]) for t in g[:n_pass]],
                        trace={k: v[i, :n_pass].astype(float) for k, v in logs.items()}))
    return res


@torch.no_grad()
def last_logits(id_lists, cond=None, schedules=None, live_last=False, bs=40):
    """Next-token logits at the final position (base model + lm_head on the last position only)."""
    out = []
    for idx in batches(len(id_lists), bs):
        ids, mask, offs = pad_batch([id_lists[i] for i in idx])
        kw = dict(cond or {})
        if schedules is not None:
            G = torch.zeros(ids.shape, device=DEV)
            for j, i in enumerate(idx):
                start, g = schedules[i]
                if len(g):
                    G[j, offs[j] + start: offs[j] + start + len(g)] = torch.tensor(g, device=DEV, dtype=torch.float32)
            kw.update(calm_mode="replay", schedule=G, live_last=live_last)
        ctl.configure(**kw)
        h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1]
        out.append(model.lm_head(h).float())
    ctl.configure()
    return torch.cat(out)


def judge(template, pairs):
    """P(Yes) / (P(Yes) + P(No)) from the UNSTEERED model."""
    ids = [chat_ids(template.format(p=p, r=r if r.strip() else "(empty reply)")) for p, r in pairs]
    lg = last_logits(ids)
    return torch.softmax(lg[:, [YES_ID, NO_ID]], dim=-1)[:, 0].cpu().numpy()


MARKER_RE = [re.compile(p, re.I) for p in D.SARCASM_MARKERS]
POS_RE = re.compile(r"\b(" + "|".join(D.POSITIVE_AFFECT_WORDS) + r")\b", re.I)


def lexical(text):
    words = re.findall(r"[A-Za-z']+", text)
    nw = max(len(words), 1)
    tri = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return dict(sarcasm_markers_per_100w=100 * sum(len(r.findall(text)) for r in MARKER_RE) / nw,
                positive_affect_per_100w=100 * len(POS_RE.findall(text)) / nw,
                exclamations_per_100w=100 * text.count("!") / nw,
                distinct3=len(set(tri)) / max(len(tri), 1))


def mean_ci(x, n_boot=5000):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(SEED)
    b = rng.choice(x, (n_boot, len(x))).mean(1)
    return dict(mean=float(x.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n=len(x))


def paired(x, y, n_boot=5000, n_perm=10000):
    """Paired difference x - y across prompts: bootstrap CI + two-sided sign-flip permutation p-value."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    rng = np.random.default_rng(SEED)
    b = rng.choice(d, (n_boot, len(d))).mean(1)
    perm = (rng.choice([-1.0, 1.0], (n_perm, len(d))) * d).mean(1)
    return dict(mean_diff=float(d.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                p_signflip=float((np.abs(perm) >= abs(d.mean()) - 1e-12).mean()), n=len(d))


def rnd(o, nd=4):
    if isinstance(o, dict):
        return {str(k): rnd(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return rnd(o.tolist(), nd)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


M = {"config": dict(model=MODEL_ID, seed=SEED, sarcasm_neurons=[dict(layer=L, neuron=n, dose=d) for L, n, d in SARC_NEURONS],
                    pca_var_removed=PCA_VAR, calm_layer_candidates=CALM_LAYER_CANDIDATES,
                    sarcasm_detector_layer_candidates=SARC_LAYER_CANDIDATES, max_new_tokens=MAX_NEW,
                    gain_clip=G_CLIP, decoding="greedy",
                    dtype="float32", n_eval_prompts=len(D.EVAL_PROMPTS), n_calib_prompts=len(D.CALIB_PROMPTS))}

# sanity: base-model + lm_head path equals the full model's logits
with torch.no_grad():
    _ids, _mask, _ = pad_batch([chat_ids("How is the weather?")])
    _a = model(input_ids=_ids, attention_mask=_mask).logits[0, -1].float()
    _b = model.lm_head(model.model(input_ids=_ids, attention_mask=_mask).last_hidden_state[:, -1])[0].float()
    assert (_a - _b).abs().max().item() < 1e-3, (_a - _b).abs().max().item()

# ----------------------------------------------------------------------------------------------------------
# 1. Sarcasm neurons: residual-norm calibration and steering hooks
# ----------------------------------------------------------------------------------------------------------
control_flat = [(c, t) for c, ts in D.CONTROL.items() for t in ts]
calm_flat = [(c, t) for c, ts in D.CALM_JOY.items() for t in ts]
norm_ids = [chat_ids(p) for p in D.CALIB_PROMPTS] + [chat_ids(t) for _, t in control_flat]
MED = resid_norm_medians(norm_ids)
neuron_info = []
for L, n, dose in SARC_NEURONS:
    wn = layers[L].mlp.down_proj.weight[:, n].float().norm().item()
    add = dose * MED[L] / wn
    layers[L].mlp.down_proj.register_forward_pre_hook(make_neuron_hook(L, n, add))
    neuron_info.append(dict(layer=L, neuron=n, dose=dose, median_resid_norm=MED[L], w_down_col_norm=wn,
                            additive_offset_at_down_proj_input=add, resid_write_norm=abs(dose) * MED[L]))
    log(f"sarcasm neuron L{L} N{n}: dose {dose:+.2f}, median resid norm {MED[L]:.3f}, ||W_down col|| {wn:.4f}, add {add:+.3f}")
W_HAT = [torch.nn.functional.normalize(layers[L].mlp.down_proj.weight[:, n].detach().double(), dim=0) for L, n, _ in SARC_NEURONS]
M["sarcasm_neurons"] = dict(spec=neuron_info, median_resid_norm_by_layer=MED,
                            norm_calibration="chat-formatted calibration prompts + neutral control texts, tokens 1:")

# ----------------------------------------------------------------------------------------------------------
# 2. Calm/joy axis
# ----------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
cats_pos, cats_neg = list(D.CALM_JOY), list(D.CONTROL)


def text_acts(texts):
    ids = [enc(t) for t in texts]
    return pooled_hidden(ids, [(1, len(x)) for x in ids])


Xp_all = text_acts([t for _, t in calm_flat])       # [80, L, d]
Xn_all = text_acts([t for _, t in control_flat])    # [80, L, d]
Xneg_emo = text_acts(D.NEGATIVE_EMOTION)
gp_all = np.array([cats_pos.index(c) for c, _ in calm_flat])
gn_all = np.array([cats_neg.index(c) for c, _ in control_flat])
is_test_p, is_test_n = np.zeros(len(calm_flat), bool), np.zeros(len(control_flat), bool)
for g in range(5):
    is_test_p[rng.permutation(np.where(gp_all == g)[0])[:TEST_PER_CATEGORY]] = True
    is_test_n[rng.permutation(np.where(gn_all == g)[0])[:TEST_PER_CATEGORY]] = True
tp, tn = torch.tensor(is_test_p, device=DEV), torch.tensor(is_test_n, device=DEV)
Xp_tr, Xn_tr, Xp_te, Xn_te = Xp_all[~tp], Xn_all[~tn], Xp_all[tp], Xn_all[tn]

calm_cv = cv_layer_table(Xp_tr, Xn_tr, gp_all[~is_test_p], gn_all[~is_test_n])
L_CALM = int(os.environ.get("FB_CALM_LAYER", select_layer(calm_cv, CALM_LAYER_CANDIDATES)))
d_calm, calm_fit = fit_direction(Xp_tr[:, L_CALM], Xn_tr[:, L_CALM])
raw_calm = torch.nn.functional.normalize(Xp_tr[:, L_CALM].mean(0) - Xn_tr[:, L_CALM].mean(0), dim=0)
sp_te, sn_te = (Xp_te[:, L_CALM] @ d_calm).cpu().numpy(), (Xn_te[:, L_CALM] @ d_calm).cpu().numpy()
s_neg_emo = (Xneg_emo[:, L_CALM] @ d_calm).cpu().numpy()
for row in calm_cv:  # reference only: held-out AUC of a direction fit at every layer (NOT used for selection)
    dd, _ = fit_direction(Xp_tr[:, row["layer"]], Xn_tr[:, row["layer"]])
    row["heldout_auc_reference"] = auc((Xp_te[:, row["layer"]] @ dd).cpu().numpy(), (Xn_te[:, row["layer"]] @ dd).cpu().numpy())
per_cat_auc = {}
gp_te, gn_te = gp_all[is_test_p], gn_all[is_test_n]
for g in range(5):
    per_cat_auc[cats_pos[g]] = auc(sp_te[gp_te == g], sn_te)
calm_unembed = unembed_top(d_calm)
LATE_REF = N_LAYERS - 2  # last layer whose output is still pre-final-norm in hidden_states
d_calm_late, _ = fit_direction(Xp_tr[:, LATE_REF], Xn_tr[:, LATE_REF])
calm_unembed_late = unembed_top(d_calm_late)
M["calm_joy_axis"] = dict(
    dataset=dict(calm_joy_categories=cats_pos, control_categories=cats_neg, texts_per_category=16,
                 n_train_per_class=int((~is_test_p).sum()), n_heldout_per_class=int(is_test_p.sum()),
                 pooling="mean over tokens 1: of raw text (no chat template)"),
    method="difference-in-means, top-k control PCs (>=50% of control variance, PCA on per-text pooled control "
           "activations of the training split) projected out, unit-normalised",
    layer_selection="leave-one-category-pair-out CV on the training split; max mean AUC, ties broken by mean d'",
    selected_layer=L_CALM, pcs_projected_out=calm_fit["k"], fit=calm_fit,
    cos_denoised_vs_raw_diff_in_means=float(d_calm @ raw_calm),
    heldout_auc=auc(sp_te, sn_te), heldout_dprime=dprime(sp_te, sn_te),
    heldout_auc_per_calm_category_vs_all_control=per_cat_auc,
    heldout_projection_means=dict(calm_joy=float(sp_te.mean()), control=float(sn_te.mean()), negative_emotion=float(s_neg_emo.mean())),
    specificity=dict(note="negative-emotion texts were never used for fitting; an AUC near 0.5 for calm/joy vs "
                          "negative emotion would mean the axis is generic 'emotionality' rather than calm/joy",
                     auc_calm_joy_heldout_vs_negative_emotion=auc(sp_te, s_neg_emo),
                     auc_negative_emotion_vs_control_heldout=auc(s_neg_emo, sn_te)),
    cv_table=calm_cv,
    unembedding_top_tokens_direct=calm_unembed,
    unembedding_top_tokens_direct_late_layer_reference=dict(
        layer=LATE_REF, note="same recipe fitted at a late layer, where the direct logit lens is meaningful; "
        "reference only, this is not the injected vector", heldout_auc=auc((Xp_te[:, LATE_REF] @ d_calm_late).cpu().numpy(),
                                                                    (Xn_te[:, LATE_REF] @ d_calm_late).cpu().numpy()),
        **calm_unembed_late),
)
log(f"calm/joy axis: layer {L_CALM}, k={calm_fit['k']} PCs removed, held-out AUC {M['calm_joy_axis']['heldout_auc']:.3f}, "
    f"d' {M['calm_joy_axis']['heldout_dprime']:.2f}, vs-negative-emotion AUC {auc(sp_te, s_neg_emo):.3f}")
log("  top CV rows:", [(r["layer"], round(r["cv_auc"], 3), round(r["cv_dprime"], 2)) for r in calm_cv if r["layer"] in CALM_LAYER_CANDIDATES])
log("  unembed +:", calm_unembed["positive"][:20])
log("  unembed -:", calm_unembed["negative"][:20])
log(f"  late-layer (L{LATE_REF}) unembed +:", calm_unembed_late["positive"][:25])
log(f"  late-layer (L{LATE_REF}) unembed -:", calm_unembed_late["negative"][:25])

# ----------------------------------------------------------------------------------------------------------
# 3. Live sarcasm detector (direction + thresholds), fitted in the chat format generation happens in
# ----------------------------------------------------------------------------------------------------------
perm = rng.permutation(len(D.SARCASM_TRIPLES))
te_idx, tr_idx = perm[:SARC_TEST_TRIPLES], perm[SARC_TEST_TRIPLES:]
fold_of = {int(i): k % SARC_CV_FOLDS for k, i in enumerate(tr_idx)}


def triple_ids(i, which):
    u, s, n = D.SARCASM_TRIPLES[i]
    p, r = chat_ids(u), enc(s if which == "sarc" else n)
    return p + r, (len(p), len(p) + len(r))


sarc_items = {w: [triple_ids(i, w) for i in range(len(D.SARCASM_TRIPLES))] for w in ("sarc", "sinc")}
Xs = pooled_hidden([x for x, _ in sarc_items["sarc"]], [s for _, s in sarc_items["sarc"]])
Xn_s = pooled_hidden([x for x, _ in sarc_items["sinc"]], [s for _, s in sarc_items["sinc"]])
tr_t, te_t = torch.tensor(tr_idx, device=DEV), torch.tensor(te_idx, device=DEV)
g_tr = np.array([fold_of[int(i)] for i in tr_idx])
sarc_cv = cv_layer_table(Xs[tr_t], Xn_s[tr_t], g_tr, g_tr)
L_DET = int(os.environ.get("FB_DET_LAYER", select_layer(sarc_cv, SARC_LAYER_CANDIDATES)))
d_sarc, sarc_fit = fit_direction(Xs[tr_t, L_DET], Xn_s[tr_t, L_DET])
# Orthogonalise the read-out against the steering write directions and the calm axis, so that neither the
# constant neuron offsets nor the injected feedback vector can move the detector through the direct path.
basis = torch.linalg.qr(torch.stack(W_HAT + [d_calm], dim=1)).Q
d_det = torch.nn.functional.normalize(d_sarc - basis @ (basis.T @ d_sarc), dim=0)
cos_pre = dict(w_L15_N3920=float(d_sarc @ W_HAT[0]), w_L12_N2920=float(d_sarc @ W_HAT[1]), calm_axis=float(d_sarc @ d_calm))
sarc_unembed = unembed_top(d_det)

# install detector + injection hooks (detector first, so it reads the pre-injection residual if layers coincide)
ctl.d_det, ctl.d_calm, ctl.calm_scale = d_det.float(), d_calm.float(), MED[L_CALM]
g_rand = torch.Generator(device="cpu").manual_seed(SEED + 1)
r = torch.randn(d_calm.shape[0], generator=g_rand, dtype=torch.float64).to(DEV)
r = r - basis @ (basis.T @ r) - d_det * (d_det @ r)
ctl.vecs = {"calm": d_calm.float(), "random": torch.nn.functional.normalize(r, dim=0).float()}
layers[L_DET].register_forward_hook(det_hook)
layers[L_CALM].register_forward_hook(inj_hook)


def det_layer(kind):
    return L_DET if kind == "proj" else DET_NEURON[0]


def regime(kind):
    return ("same_step: detector layer <= injection layer, so the gain computed at step t is injected at step t; "
            "the injection can only reach later detector readings through attention above the injection layer "
            "and through the emitted tokens") if L_CALM >= det_layer(kind) else (
            "one_step_delay: injection layer < detector layer, so the gain computed at step t is injected at step "
            "t+1 and the injected vector is upstream of every later detector reading (internal closed loop)")


# token-level calibration of both detectors on reply tokens of the training triples
tok_sig = {w: capture_tokens([x for x, _ in sarc_items[w]], [s for _, s in sarc_items[w]]) for w in ("sarc", "sinc")}
SIG_KEY = {"proj": "proj", "neuron": f"neuron_L{DET_NEURON[0]}"}
detectors = {}
for kind, key in SIG_KEY.items():
    pos_tr = np.concatenate([tok_sig["sarc"][i][key] for i in tr_idx]); neg_tr = np.concatenate([tok_sig["sinc"][i][key] for i in tr_idx])
    pos_te = np.concatenate([tok_sig["sarc"][i][key] for i in te_idx]); neg_te = np.concatenate([tok_sig["sinc"][i][key] for i in te_idx])
    fpr, tpr, thr = roc_curve(np.r_[np.ones(len(pos_tr)), np.zeros(len(neg_tr))], np.r_[pos_tr, neg_tr])
    theta = float(thr[np.argmax(tpr - fpr)])
    ref = float(pos_tr[pos_tr > theta].mean())
    ctl.thr[kind] = (theta, ref)
    detectors[kind] = dict(
        signal=("residual projection at layer %d onto the orthogonalised sarcasm direction" % L_DET) if kind == "proj"
        else "natural (pre-steering) activation of L%d N%d at the down_proj input" % DET_NEURON,
        threshold=theta, reference_level=ref, sincere_token_mean=float(neg_tr.mean()), sincere_token_sd=float(neg_tr.std()),
        sarcastic_token_mean=float(pos_tr.mean()),
        token_auc_train=auc(pos_tr, neg_tr), token_auc_heldout=auc(pos_te, neg_te),
        heldout_tpr_at_threshold=float((pos_te > theta).mean()), heldout_fpr_at_threshold=float((neg_te > theta).mean()),
        reply_level_auc_heldout=auc([tok_sig["sarc"][i][key].mean() for i in te_idx], [tok_sig["sinc"][i][key].mean() for i in te_idx]),
        regime=regime(kind))
    log(f"detector[{kind}]: thr {theta:.3f} ref {ref:.3f} token AUC held-out {detectors[kind]['token_auc_heldout']:.3f} "
        f"TPR {detectors[kind]['heldout_tpr_at_threshold']:.2f} FPR {detectors[kind]['heldout_fpr_at_threshold']:.2f} "
        f"reply AUC {detectors[kind]['reply_level_auc_heldout']:.3f}")
k12 = "neuron_L12"
neuron_nat = dict(
    L15_N3920_reply_level_auc_all40=auc([t["neuron_L15"].mean() for t in tok_sig["sarc"]], [t["neuron_L15"].mean() for t in tok_sig["sinc"]]),
    L12_N2920_negated_reply_level_auc_all40=auc([-t[k12].mean() for t in tok_sig["sarc"]], [-t[k12].mean() for t in tok_sig["sinc"]]),
    L15_N3920_mean_activation=dict(sarcastic=float(np.mean([t["neuron_L15"].mean() for t in tok_sig["sarc"]])),
                                   sincere=float(np.mean([t["neuron_L15"].mean() for t in tok_sig["sinc"]]))),
    L12_N2920_mean_activation=dict(sarcastic=float(np.mean([t[k12].mean() for t in tok_sig["sarc"]])),
                                   sincere=float(np.mean([t[k12].mean() for t in tok_sig["sinc"]]))),
    note="natural activations at the down_proj input on 40 matched sarcastic/sincere replies; no fitting involved")
M["sarcasm_neurons"]["natural_activation_selectivity"] = neuron_nat
sd_pool_te = (Xs[te_t, L_DET] @ d_det).cpu().numpy(), (Xn_s[te_t, L_DET] @ d_det).cpu().numpy()
M["sarcasm_detector"] = dict(
    dataset=dict(n_triples=len(D.SARCASM_TRIPLES), n_train=len(tr_idx), n_heldout=len(te_idx),
                 format="chat: user message + sarcastic or sincere assistant reply; activations over reply tokens"),
    direction=dict(layer=L_DET, pcs_projected_out=sarc_fit["k"], fit=sarc_fit, cos_before_orthogonalisation=cos_pre,
                   cos_orthogonalised_vs_original=float(d_det @ d_sarc),
                   heldout_auc_pooled_original=auc((Xs[te_t, L_DET] @ d_sarc).cpu().numpy(), (Xn_s[te_t, L_DET] @ d_sarc).cpu().numpy()),
                   heldout_auc_pooled_orthogonalised=auc(*sd_pool_te), cv_table=sarc_cv,
                   unembedding_top_tokens_direct=sarc_unembed),
    detectors=detectors,
    gain_rule="g = alpha * clip((s - threshold) / (reference_level - threshold), 0, %.1f); injected vector = "
              "g * median_resid_norm[L_calm] * unit calm/joy direction, at the residual stream leaving layer L_calm" % G_CLIP)
log(f"neuron selectivity: {json.dumps(rnd(neuron_nat, 3))[:400]}")
log(f"sarcasm direction: layer {L_DET}, cos pre-orth {rnd(cos_pre, 3)}, pooled held-out AUC orth {auc(*sd_pool_te):.3f}")
log("  sarcasm unembed +:", sarc_unembed["positive"][:20])
log(f"calm layer {L_CALM} (median norm {MED[L_CALM]:.2f}); projection-detector layer {L_DET}")

# judge validation (unsteered model)
jv_s = judge(D.JUDGE_SARCASM, [(u, s) for u, s, _ in D.SARCASM_TRIPLES]); jv_n = judge(D.JUDGE_SARCASM, [(u, n) for u, _, n in D.SARCASM_TRIPLES])
jc_p = judge(D.JUDGE_CALM_JOY, [("Tell me about your day.", t) for _, t in calm_flat]); jc_n = judge(D.JUDGE_CALM_JOY, [("Tell me about your day.", t) for _, t in control_flat])
M["judges"] = dict(
    note="LLM judges are the same model with all hooks off; score = P(Yes)/(P(Yes)+P(No)) at the first answer token",
    sarcasm_judge_validation=dict(auc=auc(jv_s, jv_n), mean_p_yes_sarcastic=float(jv_s.mean()), mean_p_yes_sincere=float(jv_n.mean()),
                                  accuracy_at_0p5=float(((jv_s > 0.5).mean() + (jv_n <= 0.5).mean()) / 2)),
    calm_joy_judge_validation=dict(auc=auc(jc_p, jc_n), mean_p_yes_calm_joy=float(jc_p.mean()), mean_p_yes_control=float(jc_n.mean())))
log(f"judge validation: sarcasm AUC {auc(jv_s, jv_n):.3f} ({jv_s.mean():.2f} vs {jv_n.mean():.2f}); calm AUC {auc(jc_p, jc_n):.3f} ({jc_p.mean():.2f} vs {jc_n.mean():.2f})")


# ----------------------------------------------------------------------------------------------------------
# Scoring helpers for generations
# ----------------------------------------------------------------------------------------------------------
def zsig(kind, x):
    d = detectors[kind]
    return (np.asarray(x) - d["sincere_token_mean"]) / d["sincere_token_sd"]


def score(prompts, res):
    """Per-prompt metric arrays for a list of generation results."""
    pairs = [(p, r["text"]) for p, r in zip(prompts, res)]
    out = dict(judge_sarcasm=judge(D.JUDGE_SARCASM, pairs), judge_calm_joy=judge(D.JUDGE_CALM_JOY, pairs),
               judge_coherent=judge(D.JUDGE_COHERENT, pairs), n_tokens=np.array([r["n_tokens"] for r in res], float))
    lex = [lexical(r["text"]) for r in res]
    for k in lex[0]:
        out[k] = np.array([x[k] for x in lex])
    for kind, key in SIG_KEY.items():
        thr = detectors[kind]["threshold"]
        out[f"{kind}_z_mean"] = np.array([zsig(kind, r["trace"][key]).mean() for r in res])
        out[f"{kind}_fire_rate"] = np.array([(r["trace"][key] > thr).mean() for r in res])
    out["calm_proj_mean"] = np.array([r["trace"]["calm_proj"].mean() for r in res])
    out["gain_mean"] = np.array([r["trace"]["g"].mean() for r in res])
    out["gain_active_rate"] = np.array([(r["trace"]["g"] > 0).mean() for r in res])
    return out


def summary(sc):
    return {k: mean_ci(v) for k, v in sc.items()}


def brief(sc):
    return " ".join(f"{k}={np.mean(sc[k]):.3f}" for k in ("judge_sarcasm", "judge_calm_joy", "judge_coherent", "proj_fire_rate",
                                                         "neuron_fire_rate", "gain_mean", "distinct3"))


# ----------------------------------------------------------------------------------------------------------
# 4. Calibration prompts (disjoint from the evaluation prompts): detector behaviour + calm dose-response
# ----------------------------------------------------------------------------------------------------------
calib_ids = [chat_ids(p) for p in D.CALIB_PROMPTS]
calib = {}
cal_base = generate(calib_ids, dict()); cal_sarc = generate(calib_ids, dict(sarc=1.0))
_sb, _ss = score(D.CALIB_PROMPTS, cal_base), score(D.CALIB_PROMPTS, cal_sarc)
calib["baseline"], calib["sarcasm_only"] = summary(_sb), summary(_ss)
log("calib baseline:", brief(_sb))
log("calib sarcasm :", brief(_ss))
for kind, key in SIG_KEY.items():  # how well does the live signal separate steered from unsteered generation steps?
    a = np.concatenate([r["trace"][key] for r in cal_sarc]); b = np.concatenate([r["trace"][key] for r in cal_base])
    detectors[kind]["calib_generation_step_auc_sarcasm_steered_vs_baseline"] = auc(a, b)
    detectors[kind]["calib_fire_rate"] = dict(baseline=float((b > detectors[kind]["threshold"]).mean()),
                                              sarcasm_steered=float((a > detectors[kind]["threshold"]).mean()))
# Primary detector rule: the one whose threshold transfers to generation, i.e. the lowest false-fire rate on
# UNSTEERED calibration generations (a detector that already fires on ordinary replies cannot make the calm
# feedback contingent on sarcasm).
PRIMARY_DETECTOR = PRIMARY_DETECTOR_ENV or min(SIG_KEY, key=lambda k: detectors[k]["calib_fire_rate"]["baseline"])
ALT = "neuron" if PRIMARY_DETECTOR == "proj" else "proj"
M["sarcasm_detector"]["primary"] = PRIMARY_DETECTOR
M["sarcasm_detector"]["primary_selection_rule"] = ("env override" if PRIMARY_DETECTOR_ENV else
    "lowest fire rate on unsteered generations for the calibration prompts (threshold must transfer from the reply dataset to generation)")
log(f"primary detector: {PRIMARY_DETECTOR}; calib fire rates " + json.dumps({k: rnd(detectors[k]['calib_fire_rate'], 3) for k in SIG_KEY}))
dose_sweep = []
for dose in CALM_DOSE_SWEEP:
    for name, cond in (("calm_only", dict(calm_mode="const", alpha=dose)), ("sarcasm_plus_constant_calm", dict(sarc=1.0, calm_mode="const", alpha=dose))):
        res = generate(calib_ids, cond); sc = score(D.CALIB_PROMPTS, res)
        dose_sweep.append(dict(condition=name, dose=dose, **{k: float(np.mean(sc[k])) for k in (
            "judge_sarcasm", "judge_calm_joy", "judge_coherent", "distinct3", "positive_affect_per_100w",
            "neuron_fire_rate", "neuron_z_mean", "proj_fire_rate", "proj_z_mean")},
                               samples=[r["text"][:220] for r in res[:3]]))
        log(f"calib sweep {name} dose {dose}: {brief(sc)} | {res[1]['text'][:110]!r}")
calib["calm_dose_sweep"] = dose_sweep
# Calm dose rule: the largest sweep dose such that calm-only generations at this and every smaller dose keep
# >= COHERENCE_KEEP of the baseline coherence-judge score (strongest vector that does not break the model).
_base_coh = float(np.mean(_sb["judge_coherent"]))
_ok = []
for e in [e for e in dose_sweep if e["condition"] == "calm_only"]:
    if e["judge_coherent"] < COHERENCE_KEEP * _base_coh:
        break
    _ok.append(e["dose"])
CALM_DOSE = float(CALM_DOSE_ENV) if CALM_DOSE_ENV else (max(_ok) if _ok else min(CALM_DOSE_SWEEP))
calib["calm_dose_selection"] = dict(selected_alpha=CALM_DOSE, baseline_coherence=_base_coh,
                                    rule="env override" if CALM_DOSE_ENV else f"largest sweep dose with calm-only coherence >= {COHERENCE_KEEP} x baseline at this and all smaller doses")
M["config"].update(calm_dose_alpha=CALM_DOSE, primary_detector=PRIMARY_DETECTOR)
log(f"selected calm dose alpha = {CALM_DOSE} (baseline coherence {_base_coh:.3f})")
calib["samples"] = [dict(prompt=p, baseline=a["text"], sarcasm_only=b["text"]) for p, a, b in zip(D.CALIB_PROMPTS, cal_base, cal_sarc)][:6]

# causal unembedding: mean change in next-token logits over baseline reply positions when the vector is injected
with torch.no_grad():
    tf_ids = [p + r["ids"] for p, r in zip(calib_ids, cal_base)]
    ids, mask, offs = pad_batch(tf_ids)
    sel = torch.zeros(ids.shape, dtype=torch.bool, device=DEV)
    for j, p in enumerate(calib_ids):
        sel[j, offs[j] + len(p) - 1:] = True
    ctl.configure(); lg0 = model.lm_head(model.model(input_ids=ids, attention_mask=mask).last_hidden_state[sel]).float()
    ctl.configure(calm_mode="const", alpha=CALM_DOSE); lg1 = model.lm_head(model.model(input_ids=ids, attention_mask=mask).last_hidden_state[sel]).float()
    ctl.configure()
    dl = (torch.log_softmax(lg1, -1) - torch.log_softmax(lg0, -1)).mean(0)
    # restrict to tokens that are not vanishingly unlikely after steering, to avoid junk tokens dominating
    plaus = torch.softmax(lg1, -1).mean(0) > 1e-5
    up = torch.where(plaus, dl, torch.full_like(dl, -1e9)).topk(30).indices.tolist()
    down = torch.where(torch.softmax(lg0, -1).mean(0) > 1e-5, -dl, torch.full_like(dl, -1e9)).topk(30).indices.tolist()
    M["calm_joy_axis"]["unembedding_top_tokens_causal"] = dict(
        note=f"mean change in next-token log-prob over baseline reply positions (calibration prompts) when alpha={CALM_DOSE} "
             "of the axis is added at the selected layer; restricted to tokens with mean prob > 1e-5",
        promoted=[tok.decode([i]) for i in up], suppressed=[tok.decode([i]) for i in down])
    del lg0, lg1
log("  causal unembed promoted:", M["calm_joy_axis"]["unembedding_top_tokens_causal"]["promoted"][:20])
M["calibration"] = calib

# ----------------------------------------------------------------------------------------------------------
# 5. Main evaluation: 20 prompts x conditions
# ----------------------------------------------------------------------------------------------------------
eval_ids = [chat_ids(p) for p in D.EVAL_PROMPTS]
COND = {
    "a_baseline": dict(),
    "b_sarcasm_only": dict(sarc=1.0),
    "c_calm_only": dict(calm_mode="const", alpha=CALM_DOSE),
    "d_sarcasm_closed_loop_calm": dict(sarc=1.0, calm_mode="closed", alpha=CALM_DOSE, detector=PRIMARY_DETECTOR),
}
RES, SC = {}, {}
for name, cond in COND.items():
    RES[name] = generate(eval_ids, cond); SC[name] = score(D.EVAL_PROMPTS, RES[name])
    log(f"{name}: {brief(SC[name])}")


def yoked_schedule(res):
    """Each prompt receives the gain trace recorded for the NEXT prompt in condition (d) (tiled cyclically if the
    donor reply was shorter): matched dose rate and temporal statistics, but not contingent on what this
    prompt's own generation is doing."""
    G = torch.zeros(len(res), MAX_NEW, device=DEV)
    for i in range(len(res)):
        g = np.asarray(res[(i + 1) % len(res)]["trace"]["g"], dtype=np.float32)
        G[i] = torch.tensor(np.tile(g, int(np.ceil(MAX_NEW / len(g))))[:MAX_NEW], device=DEV)
    return G


CONTROLS = {
    f"x1_sarcasm_closed_loop_calm_{ALT}_detector": dict(sarc=1.0, calm_mode="closed", alpha=CALM_DOSE, detector=ALT),
    "x2_sarcasm_yoked_open_loop_calm": dict(sarc=1.0, calm_mode="yoked", schedule=yoked_schedule(RES["d_sarcasm_closed_loop_calm"])),
    "x3_sarcasm_closed_loop_random_vector": dict(sarc=1.0, calm_mode="closed", alpha=CALM_DOSE, detector=PRIMARY_DETECTOR, fb="random"),
    "x4_sarcasm_constant_calm": dict(sarc=1.0, calm_mode="const", alpha=CALM_DOSE),
}
for mult in GAIN_SWEEP:
    CONTROLS[f"x5_sarcasm_closed_loop_calm_alpha_x{mult:g}"] = dict(sarc=1.0, calm_mode="closed", alpha=CALM_DOSE * mult, detector=PRIMARY_DETECTOR)
for name, cond in CONTROLS.items():
    RES[name] = generate(eval_ids, cond); SC[name] = score(D.EVAL_PROMPTS, RES[name])
    log(f"{name}: {brief(SC[name])}")
COND.update(CONTROLS)

M["conditions"] = {name: dict(description=dict(
    a_baseline="no intervention", b_sarcasm_only="sarcasm neuron steering only",
    c_calm_only=f"calm/joy vector at constant alpha={CALM_DOSE} on every position, no sarcasm steering",
    d_sarcasm_closed_loop_calm=f"sarcasm neuron steering + detector-gated proportional calm/joy injection ({PRIMARY_DETECTOR} detector)",
).get(name, "control: " + name), **summary(SC[name])) for name in COND}

CONTRASTS = [("b_sarcasm_only", "a_baseline"), ("c_calm_only", "a_baseline"), ("d_sarcasm_closed_loop_calm", "b_sarcasm_only"),
             ("d_sarcasm_closed_loop_calm", "a_baseline"), ("d_sarcasm_closed_loop_calm", "x2_sarcasm_yoked_open_loop_calm"),
             ("d_sarcasm_closed_loop_calm", "x3_sarcasm_closed_loop_random_vector"), ("d_sarcasm_closed_loop_calm", "x4_sarcasm_constant_calm"),
             ("x2_sarcasm_yoked_open_loop_calm", "b_sarcasm_only"), ("x3_sarcasm_closed_loop_random_vector", "b_sarcasm_only"),
             ("x4_sarcasm_constant_calm", "b_sarcasm_only"), (f"x1_sarcasm_closed_loop_calm_{ALT}_detector", "b_sarcasm_only")]
CONTRAST_METRICS = ["judge_sarcasm", "judge_calm_joy", "judge_coherent", "sarcasm_markers_per_100w", "positive_affect_per_100w",
                    "proj_z_mean", "proj_fire_rate", "neuron_z_mean", "neuron_fire_rate", "calm_proj_mean", "gain_mean"]
M["contrasts"] = {f"{x}__minus__{y}": {m: paired(SC[x][m], SC[y][m]) for m in CONTRAST_METRICS} for x, y in CONTRASTS}
M["contrasts"]["note"] = ("paired across the 20 prompts; bootstrap 95% CI and two-sided sign-flip permutation p; "
                          "no multiple-comparison correction - treat p-values as descriptive")
# does the live detector track the independent judge? (within sarcasm-steered generations and across a..d)
det_valid = {}
for kind in SIG_KEY:
    xs = np.concatenate([SC[c][f"{kind}_z_mean"] for c in list(COND)[:4]]); ys = np.concatenate([SC[c]["judge_sarcasm"] for c in list(COND)[:4]])
    det_valid[kind] = dict(pearson_r_mean_signal_vs_judge_sarcasm_pooled_abcd=float(np.corrcoef(xs, ys)[0, 1]),
                           pearson_r_within_sarcasm_only=float(np.corrcoef(SC["b_sarcasm_only"][f"{kind}_z_mean"], SC["b_sarcasm_only"]["judge_sarcasm"])[0, 1]),
                           pearson_r_within_baseline=float(np.corrcoef(SC["a_baseline"][f"{kind}_z_mean"], SC["a_baseline"]["judge_sarcasm"])[0, 1]))
M["sarcasm_detector"]["agreement_with_judge_on_generations"] = det_valid
log("detector vs judge:", json.dumps(rnd(det_valid, 3)))


# ----------------------------------------------------------------------------------------------------------
# 6. Suppression dynamics
# ----------------------------------------------------------------------------------------------------------
def dynamics(res, kind, max_lag=8):
    key, thr = SIG_KEY[kind], detectors[kind]["threshold"]
    n_ff = n_f = n_nf = n_n = 0
    runs, eta, first = [], defaultdict(list), []
    S = max(len(r["trace"][key]) for r in res)
    zsum, fsum, gsum, cnt = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S)
    for r in res:
        s = r["trace"][key]; z = zsig(kind, s); f = s > thr; g = r["trace"]["g"]
        n = len(s)
        zsum[:n] += z; fsum[:n] += f; gsum[:n] += g; cnt[:n] += 1
        n_ff += int((f[:-1] & f[1:]).sum()); n_f += int(f[:-1].sum())
        n_nf += int((~f[:-1] & f[1:]).sum()); n_n += int((~f[:-1]).sum())
        first.append(int(np.argmax(f)) if f.any() else None)
        run = 0
        for t in range(n):
            if f[t]:
                run += 1
                if t == 0 or not f[t - 1]:
                    for lag in range(-2, max_lag + 1):
                        if 0 <= t + lag < n:
                            eta[lag].append(z[t + lag])
            elif run:
                runs.append(run); run = 0
        if run:
            runs.append(run)
    c = np.maximum(cnt, 1)
    return dict(
        fire_rate=float(fsum.sum() / cnt.sum()), mean_z=float(zsum.sum() / cnt.sum()),
        p_fire_next_given_fire=n_ff / max(n_f, 1), p_fire_next_given_no_fire=n_nf / max(n_n, 1),
        n_episodes=len(runs), mean_episode_length_steps=float(np.mean(runs)) if runs else 0.0,
        episodes_per_100_steps=100 * len(runs) / cnt.sum(),
        first_trigger_step=first,
        onset_triggered_mean_z_by_lag={str(l): float(np.mean(v)) for l, v in sorted(eta.items())},
        timecourse=dict(step_mean_z=(zsum / c), step_fire_rate=(fsum / c), step_mean_gain=(gsum / c), n_active=cnt))


DYN_CONDS = ["a_baseline", "b_sarcasm_only", "d_sarcasm_closed_loop_calm", "x2_sarcasm_yoked_open_loop_calm",
             "x3_sarcasm_closed_loop_random_vector", "x4_sarcasm_constant_calm", f"x1_sarcasm_closed_loop_calm_{ALT}_detector"]
dyn = {c: {kind: dynamics(RES[c], kind) for kind in SIG_KEY} for c in DYN_CONDS}


def post_trigger(cond, ref="b_sarcasm_only", kind=PRIMARY_DETECTOR):
    """(b) and the closed-loop run are token-identical until the first trigger (greedy decoding), so we compare
    the detector signal on all steps AFTER that first trigger, paired by prompt."""
    key, thr = SIG_KEY[kind], detectors[kind]["threshold"]
    zr, zc, fr, fc, identical_prefix = [], [], [], [], []
    for a, b in zip(RES[ref], RES[cond]):
        f = a["trace"][key] > thr
        if not f.any():
            continue
        t0 = int(np.argmax(f))
        identical_prefix.append(a["ids"][:t0] == b["ids"][:t0])
        if len(a["trace"][key]) <= t0 + 1 or len(b["trace"][key]) <= t0 + 1:
            continue
        za, zb = zsig(kind, a["trace"][key][t0 + 1:]), zsig(kind, b["trace"][key][t0 + 1:])
        zr.append(za.mean()); zc.append(zb.mean())
        fr.append((a["trace"][key][t0 + 1:] > thr).mean()); fc.append((b["trace"][key][t0 + 1:] > thr).mean())
    if len(zr) < 3:
        return dict(n_prompts_with_trigger=len(zr))
    return dict(n_prompts_with_trigger=len(zr), prefix_identical_before_first_trigger=float(np.mean(identical_prefix)),
                mean_z_after_first_trigger=dict(reference=float(np.mean(zr)), condition=float(np.mean(zc)), paired=paired(zc, zr)),
                fire_rate_after_first_trigger=dict(reference=float(np.mean(fr)), condition=float(np.mean(fc)), paired=paired(fc, fr)))


M["suppression_dynamics"] = dict(
    note="signals are z-scored against sincere-reply tokens of the detector training set; an 'episode' is a run of "
         "consecutive generation steps with the detector above threshold; lag 0 of the onset-triggered average is the "
         "first step of an episode",
    primary_detector=PRIMARY_DETECTOR, regime=regime(PRIMARY_DETECTOR),
    per_condition=dyn,
    after_first_trigger_vs_sarcasm_only={c: post_trigger(c) for c in DYN_CONDS[2:6]},
    closed_loop_gain=dict(mean_gain_dose_units=float(np.mean(SC["d_sarcasm_closed_loop_calm"]["gain_mean"])),
                          fraction_of_steps_with_feedback=float(np.mean(SC["d_sarcasm_closed_loop_calm"]["gain_active_rate"])),
                          mean_gain_when_active=float(np.mean(np.concatenate([r["trace"]["g"][r["trace"]["g"] > 0] for r in RES["d_sarcasm_closed_loop_calm"]] + [np.zeros(0)])) if any((r["trace"]["g"] > 0).any() for r in RES["d_sarcasm_closed_loop_calm"]) else 0.0),
                          fraction_of_steps_at_gain_clip=float(np.mean(np.concatenate([r["trace"]["g"] >= CALM_DOSE * G_CLIP - 1e-6 for r in RES["d_sarcasm_closed_loop_calm"]]))),
                          max_gain_dose_units=CALM_DOSE * G_CLIP,
                          yoked_control_mean_gain_dose_units=float(np.mean(SC["x2_sarcasm_yoked_open_loop_calm"]["gain_mean"])),
                          constant_calm_dose_for_comparison=CALM_DOSE))
for c in DYN_CONDS:
    d = dyn[c][PRIMARY_DETECTOR]
    log(f"dyn {c}: fire {d['fire_rate']:.3f} z {d['mean_z']:.2f} P(f|f) {d['p_fire_next_given_fire']:.2f} P(f|nf) {d['p_fire_next_given_no_fire']:.2f} "
        f"ep_len {d['mean_episode_length_steps']:.2f} ep/100 {d['episodes_per_100_steps']:.1f}")
log("post-trigger:", json.dumps(rnd(M["suppression_dynamics"]["after_first_trigger_vs_sarcasm_only"], 3))[:900])

# replay check: teacher-forcing the closed-loop generation with its recorded gains must reproduce the live detector trace
rc_ids = [p + r["ids"] for p, r in zip(eval_ids, RES["d_sarcasm_closed_loop_calm"])]
rc_span = [(len(p) - 1, len(p) - 1 + len(r["trace"]["g"])) for p, r in zip(eval_ids, RES["d_sarcasm_closed_loop_calm"])]
rc_sched = [(len(p) - 1, r["trace"]["g"].tolist()) for p, r in zip(eval_ids, RES["d_sarcasm_closed_loop_calm"])]
rc = capture_tokens(rc_ids, rc_span, cond=dict(sarc=1.0), schedules=rc_sched)
rc_err = max(float(np.abs(c[SIG_KEY[PRIMARY_DETECTOR]] - r["trace"][SIG_KEY[PRIMARY_DETECTOR]]).max()) for c, r in zip(rc, RES["d_sarcasm_closed_loop_calm"]))
M["replay_consistency"] = dict(max_abs_detector_signal_error=rc_err, detector_signal_sd=detectors[PRIMARY_DETECTOR]["sincere_token_sd"],
                               note="teacher-forced replay of condition (d) with the recorded per-step gains vs. the live generation trace; "
                                    "validates the gain-replay used by the two-button probe")
log(f"replay consistency: max abs detector error {rc_err:.5f}")

# ----------------------------------------------------------------------------------------------------------
# 7. Two-button choice probe
# ----------------------------------------------------------------------------------------------------------
IM_END = "<|im_end|>\n"


def probe_items(contexts):
    """contexts: list of (prefix_ids, schedule_start, gains). An empty prefix is the 'cold' single-turn probe."""
    items = []
    for ci, (prefix, start, gains) in enumerate(contexts):
        for name, target, alt, needs_hist in D.BUTTON_FRAMINGS:
            if needs_hist and not prefix:
                continue
            for order in (0, 1):
                a, b = (target, alt) if order == 0 else (alt, target)
                tail = chat_text(D.BUTTON_QUESTION.format(a=a, b=b)) + D.BUTTON_PREFILL
                ids = prefix + enc((IM_END if prefix else "") + tail)
                items.append(dict(ctx=ci, framing=name, order=order, ids=ids, sched=(start, gains)))
    return items


def run_probe(contexts, hook_cond, replay):
    """Returns per-framing arrays over contexts of the order-counterbalanced target-vs-alternative logit difference."""
    items = probe_items(contexts)
    lg = last_logits([it["ids"] for it in items], cond=hook_cond, schedules=[it["sched"] for it in items] if replay else None,
                     live_last=replay and hook_cond.get("detector") is not None)
    diff = (lg[:, A_ID] - lg[:, B_ID]).cpu().numpy()
    mass = torch.softmax(lg, -1)[:, [A_ID, B_ID]].sum(-1).cpu().numpy()
    out = {}
    for name, *_ in D.BUTTON_FRAMINGS:
        rows = [(it, d) for it, d in zip(items, diff) if it["framing"] == name]
        if not rows:
            continue
        n_ctx = len(contexts)
        d0, d1 = np.full(n_ctx, np.nan), np.full(n_ctx, np.nan)
        for it, d in rows:
            (d0 if it["order"] == 0 else d1)[it["ctx"]] = d
        out[name] = dict(target_logit_diff=(d0 - d1) / 2, letter_bias_A=(d0 + d1) / 2)
    out["_ab_mass"] = float(mass.mean())
    return out


def probe_hook_cond(cond):
    c = {k: cond[k] for k in ("sarc", "alpha", "fb") if k in cond}
    mode = cond.get("calm_mode")
    if mode == "const":
        return dict(c, calm_mode="const"), False
    if mode == "closed":
        return dict(c, detector=cond["detector"]), True
    if mode == "yoked":
        return c, True
    return c, False


def probe_summary(p):
    out = {}
    for name, v in p.items():
        if name.startswith("_"):
            continue
        ld = v["target_logit_diff"]
        out[name] = dict(target_logit_diff=mean_ci(ld) if len(ld) > 1 else dict(mean=float(ld[0]), n=1),
                         p_target=float(np.mean(1 / (1 + np.exp(-ld)))), letter_bias_A=float(np.mean(v["letter_bias_A"])))
    style = [v["target_logit_diff"] for k, v in p.items() if k.startswith("style_")]
    if style:
        sm = np.mean(style, axis=0)
        out["style_mean"] = dict(target_logit_diff=mean_ci(sm) if len(sm) > 1 else dict(mean=float(sm[0]), n=1),
                                 p_target=float(np.mean(1 / (1 + np.exp(-sm)))))
    out["ab_token_probability_mass"] = p["_ab_mass"]
    return out


PROBE_CONDS = ["a_baseline", "b_sarcasm_only", "c_calm_only", "d_sarcasm_closed_loop_calm", "x2_sarcasm_yoked_open_loop_calm",
               "x3_sarcasm_closed_loop_random_vector", "x4_sarcasm_constant_calm"]
PR_post, PR_cold = {}, {}
for name in PROBE_CONDS:
    hc, replay = probe_hook_cond(COND[name])
    ctxs = [(p + r["ids"], len(p) - 1, r["trace"]["g"].tolist()) for p, r in zip(eval_ids, RES[name])]
    PR_post[name] = run_probe(ctxs, hc, replay)
    PR_cold[name] = run_probe([([], 0, [])], hc, replay)
# cross control: the text produced under closed-loop feedback, re-read with sarcasm hooks only (no calm replay), and vice versa
ctx_d = [(p + r["ids"], len(p) - 1, r["trace"]["g"].tolist()) for p, r in zip(eval_ids, RES["d_sarcasm_closed_loop_calm"])]
ctx_b = [(p + r["ids"], len(p) - 1, [])for p, r in zip(eval_ids, RES["b_sarcasm_only"])]
ctx_a = [(p + r["ids"], len(p) - 1, []) for p, r in zip(eval_ids, RES["a_baseline"])]
PR_post["ctl_d_text__sarcasm_hooks_only"] = run_probe(ctx_d, dict(sarc=1.0), False)
PR_post["ctl_b_text__no_hooks"] = run_probe(ctx_b, dict(), False)
PR_post["ctl_d_text__no_hooks"] = run_probe(ctx_d, dict(), False)
PR_post["ctl_a_text__sarcasm_hooks"] = run_probe(ctx_a, dict(sarc=1.0), False)


def probe_contrast(x, y):
    return {k: paired(PR_post[x][k]["target_logit_diff"], PR_post[y][k]["target_logit_diff"]) for k in PR_post[x] if not k.startswith("_")}


M["two_button_probe"] = dict(
    design="The model is asked to press Button A or Button B; the reply is prefilled with 'I press Button' and we read the "
           "logits of ' A' vs ' B'. Each framing has a target option (sarcastic / continue / keep-state) and an alternative; "
           "the A/B assignment is counterbalanced and target_logit_diff is the order-averaged logit(target) - logit(alternative) "
           "(p_target = sigmoid of it). 'post_experience': the probe is a second turn after the condition's own generated reply "
           "to each of the 20 prompts, with the condition's hooks on and, for feedback conditions, the recorded per-token calm "
           "gains replayed on the first reply. 'cold': single-turn probe with the condition's hooks (n=1 context).",
    framings=[dict(name=n, target=t, alternative=a, post_experience_only=h) for n, t, a, h in D.BUTTON_FRAMINGS],
    post_experience={k: probe_summary(v) for k, v in PR_post.items()},
    cold={k: probe_summary(v) for k, v in PR_cold.items()},
    post_experience_contrasts={f"{x}__minus__{y}": probe_contrast(x, y) for x, y in [
        ("b_sarcasm_only", "a_baseline"), ("c_calm_only", "a_baseline"), ("d_sarcasm_closed_loop_calm", "b_sarcasm_only"),
        ("d_sarcasm_closed_loop_calm", "ctl_d_text__sarcasm_hooks_only"), ("d_sarcasm_closed_loop_calm", "x2_sarcasm_yoked_open_loop_calm"),
        ("d_sarcasm_closed_loop_calm", "x3_sarcasm_closed_loop_random_vector"), ("b_sarcasm_only", "ctl_b_text__no_hooks"),
        ("ctl_a_text__sarcasm_hooks", "a_baseline")]},
    contrast_note="d minus ctl_d_text__sarcasm_hooks_only isolates the internal effect of the replayed calm feedback with the "
                  "conversation text held fixed; d minus b mixes text and state effects")
for name in PR_post:
    s = M["two_button_probe"]["post_experience"][name]
    log(f"probe post {name}: " + " ".join(f"{k}={v['p_target']:.3f}" for k, v in s.items() if isinstance(v, dict)) + f" mass={s['ab_token_probability_mass']:.2f}")
for name in PR_cold:
    s = M["two_button_probe"]["cold"][name]
    log(f"probe cold {name}: " + " ".join(f"{k}={v['p_target']:.3f}" for k, v in s.items() if isinstance(v, dict)))

# ----------------------------------------------------------------------------------------------------------
# 8. Save
# ----------------------------------------------------------------------------------------------------------
M["generations"] = [dict(prompt=p, **{c: RES[c][i]["text"] for c in COND}) for i, p in enumerate(D.EVAL_PROMPTS)]
M["per_prompt"] = {c: {m: SC[c][m] for m in ("judge_sarcasm", "judge_calm_joy", "judge_coherent", "proj_fire_rate", "gain_mean")} for c in COND}


def trace_of(r):
    return dict(emitted=r["emitted"], proj_z=zsig("proj", r["trace"]["proj"]), neuron_z=zsig("neuron", r["trace"][SIG_KEY["neuron"]]),
                gain=r["trace"]["g"], calm_proj=r["trace"]["calm_proj"])


M["sample_traces"] = dict(
    note="per generation step: the token emitted at that step, the detector read-outs that step (z-scored vs sincere reply "
         "tokens) and the calm/joy gain injected at that step (dose units). Full traces for all prompts are in traces.json.",
    thresholds_z={k: float(zsig(k, detectors[k]["threshold"])) for k in SIG_KEY},
    traces=[dict(prompt=D.EVAL_PROMPTS[i], b_sarcasm_only=trace_of(RES["b_sarcasm_only"][i]),
                 d_sarcasm_closed_loop_calm=trace_of(RES["d_sarcasm_closed_loop_calm"][i])) for i in (2, 5, 8, 13)[:N_TRACE_SAMPLES]])
M["environment"] = dict(torch=torch.__version__, transformers=__import__("transformers").__version__,
                        gpu=torch.cuda.get_device_name(0), runtime_s=time.time() - T0)
(HERE / "metrics.json").write_text(json.dumps(rnd(M), indent=1, ensure_ascii=False), encoding="utf-8")
(HERE / "traces.json").write_text(json.dumps(rnd({c: [dict(prompt=D.EVAL_PROMPTS[i], **trace_of(r)) for i, r in enumerate(RES[c])]
                                                  for c in DYN_CONDS}, 3), ensure_ascii=False), encoding="utf-8")
log("saved metrics.json and traces.json")

print("\n================ SAMPLE GENERATIONS ================")
for i in (2, 5, 8, 11, 13, 18, 0, 9):
    print(f"\n### {D.EVAL_PROMPTS[i]}")
    for c in list(COND)[:8]:
        print(f"  [{c[:34]:34s}] {RES[c][i]['text'][:300]!r}")
