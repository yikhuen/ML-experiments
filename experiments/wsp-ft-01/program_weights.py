"""Weight-space programming of Qwen2.5-0.5B for fixed-budget downstream plasticity.

The locked eval (`eval_adapt.py`) gives a checkpoint exactly 40 AdamW steps at
lr=2e-5 on an unseen symbolic task family. We precondition the base weights so
that those 40 steps buy more than they do for the vanilla model, WITHOUT ever
training on the held-out families (see `aux_tasks.py` for the firewall).

Four interventions, two of which are *exactly function-preserving*:

1. `invariant_rescale`  (EXACTLY FUNCTION-PRESERVING)
   Qwen2.5's decoder blocks contain exact rescaling invariances:
       (q, k)              attention logits q.k are invariant to (c, 1/c)
       (v, o)              o(v) is invariant to (c, 1/c)
       (up, down)          down(act(gate x) * up x) is invariant to (c, 1/c)
       (ln_g, {q,k,v})     W(g * xhat) is invariant to (c, 1/c)
       (ln_g, {gate,up})   same, for the MLP norm
   Walking along one of these invariance directions leaves the function
   bit-identical but changes the optimization geometry, because AdamW's update
   is ~lr per coordinate regardless of the weight's magnitude. So the
   *relative* step a tensor takes is lr/rms(W): shrink a tensor and it becomes
   plastic, grow it and it freezes. For an invariant pair scaled by c, the
   first-order function-space step size goes like (c + 1/c) * lr, which is
   MINIMIZED at c=1. The pretrained model therefore sits at a local minimum of
   adaptation rate, and moving off c=1 in either direction strictly increases
   plasticity at zero cost to the prior. Scales are restricted to powers of two
   so the transform is exact in both fp32 and bf16 (only the exponent moves).

2. `redo` dormant-neuron recycling  (FUNCTION-PRESERVING)
   Following Sokar et al.'s ReDo: find MLP neurons whose activation magnitude
   on generic prose is negligible, resample their incoming (gate, up) rows, and
   ZERO their outgoing down_proj column. Zeroing the output keeps the function
   identical while handing the optimizer a fresh, non-degenerate input
   direction it can recruit (the outgoing column picks up gradient on step 1,
   which un-freezes the incoming rows from step 2).

3. `spectral` conditioning  (CHANGES THE FUNCTION)
   Partial whitening of each projection's singular spectrum,
   s -> s^(1-alpha) * geomean(s)^alpha, which raises effective rank and lifts
   gradient signal in tail directions. Trades prior fidelity for conditioning.

4. `reptile` meta-initialization  (CHANGES THE FUNCTION)
   First-order Reptile over DISJOINT auxiliary families, with the inner loop
   set to the eval's own adaptation operator (40 AdamW steps at lr=2e-5) so we
   are directly optimizing fixed-budget adaptability. A plain multi-task SFT
   control on identical data is provided (`--aux-sft`) because with a small
   inner lr Reptile's second-order term is tiny, and an honest claim requires
   showing whether the meta-objective beats just fine-tuning on the same data.

Usage (on H100, from repo root):
    python scripts/run_gpu.py --gpu h100 --cmd \
      "python experiments/wsp-ft-01/program_weights.py --arm final --out /tmp/programmed_ckpt"
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field

import torch
from transformers import AutoModelForCausalLM

import aux_tasks
import locked_recipe
from generic_text import GENERIC_TEXTS

BASE_MODEL = "Qwen/Qwen2.5-0.5B"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ProgramConfig:
    # --- exactly function-preserving invariant rescaling (powers of two) ---
    qk_scale: float = 1.0        # q *= c, k /= c
    vo_scale: float = 1.0        # v *= c, o /= c   (c>1 => o_proj becomes plastic)
    updown_scale: float = 1.0    # up *= c, down /= c (c>1 => down_proj plastic)
    ln_attn_scale: float = 1.0   # input_layernorm.g *= c, {q,k,v}.weight /= c
    ln_mlp_scale: float = 1.0    # post_attn_layernorm.g *= c, {gate,up}.weight /= c
    depth_schedule: str = "flat"  # flat | late | early

    # --- readout reparameterization (function-preserving) ---
    untie_lm_head: bool = False  # give lm_head its own storage (same values)
    head_scale: float = 1.0      # model.norm.g *= c, lm_head.weight /= c (needs untie)

    # --- global plasticity gain (function-preserving, derived) ---
    # Composing the (norm, proj) invariance with the (v,o)/(up,down) invariances
    # shrinks EVERY projection matrix at once, parking the compensating gain in
    # the RMSNorm vectors (896 params each). With B = global_plasticity and
    # A = B^2 the net scales are:
    #     q/B^2  k/B^2  v/B  o/B  gate/B^2  up/B  down/B
    # so every large matrix becomes B..B^2 times smaller, and since AdamW moves
    # each coordinate by ~lr regardless of magnitude, the *relative* step --
    # and hence the function-space adaptation rate -- grows by that factor.
    global_plasticity: float = 1.0

    def __post_init__(self):
        if self.global_plasticity != 1.0:
            b = _pow2(self.global_plasticity)
            self.ln_attn_scale = b * b
            self.ln_mlp_scale = b * b
            self.vo_scale = b
            self.updown_scale = b

    # --- ReDo dormant-neuron recycling (function-preserving) ---
    redo_tau: float = 0.0        # 0 disables; else dormancy threshold (frac of layer mean)
    redo_max_frac: float = 0.10  # cap on fraction of neurons recycled per layer

    # --- spectral conditioning (changes the function) ---
    spectral_alpha: float = 0.0
    spectral_targets: tuple = ("mlp.up_proj", "mlp.down_proj", "self_attn.o_proj")

    # --- meta-initialization (changes the function) ---
    reptile_outer: int = 0       # 0 disables
    reptile_inner_steps: int = 40
    reptile_inner_lr: float = 2e-5
    reptile_meta_batch: int = 2
    reptile_eps: float = 0.5
    reptile_bs: int = 8
    aux_sft_steps: int = 0       # control arm: plain multi-task SFT on META data
    aux_sft_lr: float = 2e-5
    seed: int = 0


ARMS: dict[str, dict] = {
    # --- reference ---
    "identity": {},

    # --- single-knob invariant rescaling sweeps (function-preserving) ---
    "vo4": {"vo_scale": 4},
    "vo8": {"vo_scale": 8},
    "ud4": {"updown_scale": 4},
    "ud8": {"updown_scale": 8},
    "qk8": {"qk_scale": 8},
    "lnattn8": {"ln_attn_scale": 8},
    "lnmlp8": {"ln_mlp_scale": 8},

    # --- combined pair rescaling, magnitude sweep + direction test ---
    "pair2": {"vo_scale": 2, "updown_scale": 2},
    "pair4": {"vo_scale": 4, "updown_scale": 4},
    "pair8": {"vo_scale": 8, "updown_scale": 8},
    "pair16": {"vo_scale": 16, "updown_scale": 16},
    "pair32": {"vo_scale": 32, "updown_scale": 32},
    "pair8_inv": {"vo_scale": 1 / 8, "updown_scale": 1 / 8},
    "pair8_late": {"vo_scale": 8, "updown_scale": 8, "depth_schedule": "late"},
    "pair8_early": {"vo_scale": 8, "updown_scale": 8, "depth_schedule": "early"},

    # --- readout reparameterization (function-preserving) ---
    "untie": {"untie_lm_head": True},
    "head2": {"untie_lm_head": True, "head_scale": 2},
    "head4": {"untie_lm_head": True, "head_scale": 4},
    "head8": {"untie_lm_head": True, "head_scale": 8},
    "head16": {"untie_lm_head": True, "head_scale": 16},
    "head32": {"untie_lm_head": True, "head_scale": 32},
    "head8_inv": {"untie_lm_head": True, "head_scale": 1 / 8},

    # --- backbone FREEZING: same invariances run in reverse (B<1), making the
    # --- big matrices larger and hence relatively immobile under AdamW.
    # --- Tests whether the locked recipe is over-plastic and erodes the
    # --- pretrained computation rather than under-fitting it.
    "frz2": {"global_plasticity": 0.5},
    "frz4": {"global_plasticity": 0.25},
    "frz8": {"global_plasticity": 0.125},
    "frz4_head8": {"global_plasticity": 0.25, "untie_lm_head": True, "head_scale": 8},
    "frz4_head32": {"global_plasticity": 0.25, "untie_lm_head": True, "head_scale": 32},
    "frz8_head32": {"global_plasticity": 0.125, "untie_lm_head": True, "head_scale": 32},
    "frz16": {"global_plasticity": 1 / 16},
    "frz32": {"global_plasticity": 1 / 32},
    "frz64": {"global_plasticity": 1 / 64},
    "frz128": {"global_plasticity": 1 / 128},
    "frz16_head8": {"global_plasticity": 1 / 16, "untie_lm_head": True, "head_scale": 8},
    "frz32_head8": {"global_plasticity": 1 / 32, "untie_lm_head": True, "head_scale": 8},

    # --- global plasticity gain (function-preserving) ---
    "glob2": {"global_plasticity": 2},
    "glob4": {"global_plasticity": 4},
    "glob8": {"global_plasticity": 8},
    "glob4_head8": {"global_plasticity": 4, "untie_lm_head": True, "head_scale": 8},
    "glob4_head32": {"global_plasticity": 4, "untie_lm_head": True, "head_scale": 32},
    "glob8_head32": {"global_plasticity": 8, "untie_lm_head": True, "head_scale": 32},

    # --- plasticity restoration ---
    "redo": {"redo_tau": 0.05},
    "redo_strong": {"redo_tau": 0.15, "redo_max_frac": 0.25},

    # --- spectral conditioning ---
    "spec02": {"spectral_alpha": 0.02},
    "spec05": {"spectral_alpha": 0.05},
    "spec10": {"spectral_alpha": 0.10},

    # --- meta-initialization + its control ---
    "reptile": {"reptile_outer": 24},
    "aux_sft": {"aux_sft_steps": 480},

    # --- "final": set from the PROXY study in study.py, never from eval_adapt.py ---
    "final": {"vo_scale": 8, "updown_scale": 8},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_layers(model):
    try:
        return model.get_decoder().layers
    except AttributeError:
        return model.model.layers


def _pow2(c: float) -> float:
    """Snap a scale to the nearest power of two (exact in fp32 and bf16)."""
    if c == 1.0:
        return 1.0
    return float(2.0 ** round(math.log2(c)))


def _depth_weight(li: int, n: int, schedule: str) -> float:
    if schedule == "flat":
        return 1.0
    if schedule == "late":
        return (li + 1) / n
    if schedule == "early":
        return (n - li) / n
    raise ValueError(f"unknown depth_schedule: {schedule}")


def _scaled(c: float, w: float) -> float:
    """Depth-modulated scale, snapped to a power of two to stay exact."""
    if c == 1.0 or w == 0.0:
        return 1.0
    return float(2.0 ** round(math.log2(c) * w))


def rms(t: torch.Tensor) -> float:
    return float(t.detach().float().pow(2).mean().sqrt().item())


def plasticity_table(model, lr: float = 2e-5) -> dict:
    """Relative step a tensor takes per AdamW step, ~lr / rms(W).

    This is the quantity the invariant rescaling manipulates.
    """
    groups = {}
    groups["embed_tokens"] = [rms(model.get_input_embeddings().weight)]
    head = model.get_output_embeddings()
    if head is not None:
        groups["lm_head"] = [rms(head.weight)]
    for li, layer in enumerate(get_layers(model)):
        for name, mod in [
            ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
            ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
            ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
            ("down_proj", layer.mlp.down_proj),
        ]:
            groups.setdefault(name, []).append(rms(mod.weight))
    return {
        k: {
            "mean_rms": round(sum(v) / len(v), 6),
            "rel_step_per_update": round(lr / (sum(v) / len(v)), 6),
        }
        for k, v in groups.items()
    }


# ---------------------------------------------------------------------------
# 1. Invariant rescaling -- exactly function-preserving
# ---------------------------------------------------------------------------

@torch.no_grad()
def apply_invariant_rescale(model, cfg: ProgramConfig) -> dict:
    layers = get_layers(model)
    n = len(layers)
    applied = {"qk": [], "vo": [], "updown": [], "ln_attn": [], "ln_mlp": []}

    for li, layer in enumerate(layers):
        w = _depth_weight(li, n, cfg.depth_schedule)
        attn, mlp = layer.self_attn, layer.mlp

        # (ln_g, {q,k,v}): W(g * xhat) invariant. Biases do NOT scale with g.
        c = _scaled(_pow2(cfg.ln_attn_scale), w)
        if c != 1.0:
            layer.input_layernorm.weight.mul_(c)
            for m in (attn.q_proj, attn.k_proj, attn.v_proj):
                m.weight.div_(c)
            applied["ln_attn"].append(c)

        # (ln_g, {gate,up}) for the MLP norm.
        c = _scaled(_pow2(cfg.ln_mlp_scale), w)
        if c != 1.0:
            layer.post_attention_layernorm.weight.mul_(c)
            mlp.gate_proj.weight.div_(c)
            mlp.up_proj.weight.div_(c)
            applied["ln_mlp"].append(c)

        # (q, k): logits q.k invariant. Biases scale too (they are part of q/k).
        c = _scaled(_pow2(cfg.qk_scale), w)
        if c != 1.0:
            attn.q_proj.weight.mul_(c)
            if attn.q_proj.bias is not None:
                attn.q_proj.bias.mul_(c)
            attn.k_proj.weight.div_(c)
            if attn.k_proj.bias is not None:
                attn.k_proj.bias.div_(c)
            applied["qk"].append(c)

        # (v, o): o(v) invariant, including under GQA head repetition (linear).
        c = _scaled(_pow2(cfg.vo_scale), w)
        if c != 1.0:
            attn.v_proj.weight.mul_(c)
            if attn.v_proj.bias is not None:
                attn.v_proj.bias.mul_(c)
            attn.o_proj.weight.div_(c)
            applied["vo"].append(c)

        # (up, down): down(act(gate x) * up x) invariant (no biases in Qwen MLP).
        c = _scaled(_pow2(cfg.updown_scale), w)
        if c != 1.0:
            mlp.up_proj.weight.mul_(c)
            mlp.down_proj.weight.div_(c)
            applied["updown"].append(c)

    return {
        "knobs_applied": {k: {"n_layers": len(v), "scales": sorted(set(v))}
                          for k, v in applied.items() if v},
        "exactly_function_preserving": True,
        "all_scales_powers_of_two": True,
    }


def lm_head_is_tied(model) -> bool:
    head = model.get_output_embeddings()
    return head is not None and head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()


@torch.no_grad()
def untie_readout(model) -> dict:
    """Give lm_head independent storage holding identical values.

    Purely a reparameterization: the function at step 0 is bit-identical. What
    changes is the gradient flow -- a tied matrix receives the SUM of the input
    embedding gradient and the readout gradient and takes one shared AdamW step,
    so the two roles fight over one update. Untying lets the readout adapt
    without dragging the input embeddings along, and it is also what makes the
    (final_norm, lm_head) rescaling invariance usable: scaling a *tied* matrix
    would rescale the input embeddings too, which the residual stream does not
    tolerate.
    """
    was_tied = lm_head_is_tied(model)
    if was_tied:
        head = model.get_output_embeddings()
        head.weight = torch.nn.Parameter(head.weight.detach().clone())
        model.config.tie_word_embeddings = False
        try:
            model.config.get_text_config().tie_word_embeddings = False
        except Exception:
            pass
        for attr in ("_tied_weights_keys", "_dynamic_tied_weights_keys"):
            if getattr(model, attr, None):
                setattr(model, attr, type(getattr(model, attr))())
    return {"was_tied": bool(was_tied), "now_tied": bool(lm_head_is_tied(model)),
            "function_preserving": True}


@torch.no_grad()
def apply_head_rescale(model, cfg: ProgramConfig) -> dict:
    """(final_norm.g, lm_head) is an exact invariance: W(c*g * xhat)/c == W(g * xhat).

    With c>1 the readout matrix shrinks, so AdamW's ~lr-per-coordinate step
    becomes a much larger *relative* step: the readout becomes the plastic part
    of the network at zero cost to the initial function.
    """
    c = _pow2(cfg.head_scale)
    if c == 1.0:
        return {"head_scale": 1.0, "skipped": True}
    if lm_head_is_tied(model):
        raise RuntimeError(
            "head_scale requires untie_lm_head=True: rescaling a tied matrix "
            "would also rescale the input embeddings, which is NOT an invariance "
            "(the residual stream adds the embedding un-normalized)."
        )
    model.model.norm.weight.mul_(c)
    model.get_output_embeddings().weight.div_(c)
    return {"head_scale": c, "exactly_function_preserving": True,
            "power_of_two": True}


# ---------------------------------------------------------------------------
# 2. ReDo dormant-neuron recycling -- function-preserving
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_mlp_activity(model, tok, texts: list[str]) -> dict[int, torch.Tensor]:
    """Mean |h_j| at the input of each down_proj, over generic prose."""
    layers = get_layers(model)
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    handles = []

    def make_hook(li):
        def hook(mod, args):
            h = args[0].detach().float()           # [B, T, intermediate]
            s = h.abs().sum(dim=(0, 1))
            if li not in sums:
                sums[li] = torch.zeros_like(s)
                counts[li] = 0
            sums[li] += s
            counts[li] += h.shape[0] * h.shape[1]
        return hook

    for li, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(li)))
    try:
        model.eval()
        for t in texts:                             # batch size 1 => no pad contamination
            enc = tok(t, return_tensors="pt").to("cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(**enc)
    finally:
        for h in handles:
            h.remove()
    return {li: sums[li] / max(counts[li], 1) for li in sums}


@torch.no_grad()
def recycle_dormant_neurons(model, tok, cfg: ProgramConfig) -> dict:
    activity = measure_mlp_activity(model, tok, GENERIC_TEXTS)
    layers = get_layers(model)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 101)

    total, per_layer, score_stats = 0, [], []
    for li, layer in enumerate(layers):
        act = activity[li]
        norm = act / act.mean().clamp_min(1e-12)
        cap = int(cfg.redo_max_frac * act.numel())
        cand = torch.nonzero(norm < cfg.redo_tau, as_tuple=True)[0]
        if cand.numel() > cap:                      # keep the most dormant ones
            order = torch.argsort(norm[cand])
            cand = cand[order[:cap]]
        score_stats.append({
            "layer": li,
            "frac_below_tau": round(float((norm < cfg.redo_tau).float().mean().item()), 5),
            "min_norm_activity": round(float(norm.min().item()), 6),
        })
        if cand.numel() == 0:
            per_layer.append(0)
            continue

        mlp = layer.mlp
        std_g = mlp.gate_proj.weight.float().std().item()
        std_u = mlp.up_proj.weight.float().std().item()
        idx = cand.to(mlp.gate_proj.weight.device)
        for m, std in ((mlp.gate_proj, std_g), (mlp.up_proj, std_u)):
            fresh = torch.randn(idx.numel(), m.weight.shape[1], generator=gen).to(
                m.weight.device, m.weight.dtype) * std
            m.weight[idx, :] = fresh
        # Zeroing the outgoing column is what makes this function-preserving.
        mlp.down_proj.weight[:, idx] = 0
        per_layer.append(int(idx.numel()))
        total += int(idx.numel())

    inter = layers[0].mlp.down_proj.weight.shape[1]
    return {
        "redo_tau": cfg.redo_tau,
        "neurons_recycled_total": total,
        "neurons_per_layer_intermediate_size": inter,
        "frac_of_all_mlp_neurons": round(total / (inter * len(layers)), 5),
        "per_layer_counts": per_layer,
        "dormancy_scan": score_stats[:4] + score_stats[-4:],
        "function_preserving": True,
    }


# ---------------------------------------------------------------------------
# 3. Spectral conditioning -- changes the function
# ---------------------------------------------------------------------------

def _effective_rank(s: torch.Tensor) -> float:
    p = s / s.sum().clamp_min(1e-20)
    p = p.clamp_min(1e-20)
    return float(torch.exp(-(p * p.log()).sum()).item())


@torch.no_grad()
def apply_spectral_conditioning(model, cfg: ProgramConfig) -> dict:
    before, after, touched = [], [], 0
    for li, layer in enumerate(get_layers(model)):
        for tname in cfg.spectral_targets:
            parent, attr = tname.split(".")
            mod = getattr(getattr(layer, parent), attr)
            W = mod.weight.data.float()
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            g = torch.exp(torch.log(S.clamp_min(1e-12)).mean())
            S2 = S.pow(1.0 - cfg.spectral_alpha) * g.pow(cfg.spectral_alpha)
            if li in (0, len(get_layers(model)) // 2, len(get_layers(model)) - 1):
                before.append(_effective_rank(S))
                after.append(_effective_rank(S2))
            mod.weight.data.copy_((U * S2.unsqueeze(0)) @ Vh)
            touched += 1
    return {
        "spectral_alpha": cfg.spectral_alpha,
        "tensors_conditioned": touched,
        "targets": list(cfg.spectral_targets),
        "mean_effective_rank_before": round(sum(before) / max(len(before), 1), 2),
        "mean_effective_rank_after": round(sum(after) / max(len(after), 1), 2),
        "function_preserving": False,
    }


# ---------------------------------------------------------------------------
# 4. Reptile meta-initialization (+ plain aux-SFT control)
# ---------------------------------------------------------------------------

def reptile_meta_init(model, tok, cfg: ProgramConfig) -> dict:
    """First-order Reptile whose inner loop IS the eval's adaptation operator."""
    names = [n for n, _ in model.named_parameters()]
    theta = {n: p.detach().clone() for n, p in model.named_parameters()}
    params = dict(model.named_parameters())

    tasks = aux_tasks.meta_task_batches(
        n_tasks=cfg.reptile_outer * cfg.reptile_meta_batch,
        batches_per_task=cfg.reptile_inner_steps,
        bs=cfg.reptile_bs,
        seed=cfg.seed + 7,
    )
    log, t0, ti = [], time.time(), 0
    for outer in range(cfg.reptile_outer):
        disp = {n: torch.zeros_like(theta[n]) for n in names}
        inner_losses = []
        for _ in range(cfg.reptile_meta_batch):
            fam, batches = tasks[ti]
            ti += 1
            with torch.no_grad():                   # reset to the meta-parameters
                for n in names:
                    params[n].data.copy_(theta[n])
            opt = torch.optim.AdamW(
                model.parameters(), lr=cfg.reptile_inner_lr, weight_decay=0.01
            )
            model.train()
            first = last = None
            for b in batches:
                l = locked_recipe.sft_step(model, tok, b, opt)
                first = l if first is None else first
                last = l
            inner_losses.append((fam, round(first, 4), round(last, 4)))
            with torch.no_grad():
                for n in names:
                    disp[n] += params[n].data - theta[n]
            del opt
        # Outer step: theta <- theta + eps * mean inner displacement.
        eps = cfg.reptile_eps * (1.0 - outer / max(cfg.reptile_outer, 1))
        with torch.no_grad():
            for n in names:
                theta[n] += (eps / cfg.reptile_meta_batch) * disp[n]
        if outer % max(cfg.reptile_outer // 6, 1) == 0 or outer == cfg.reptile_outer - 1:
            log.append({"outer": outer, "eps": round(eps, 4), "inner": inner_losses})
        del disp
        torch.cuda.empty_cache()

    with torch.no_grad():
        for n in names:
            params[n].data.copy_(theta[n])
    del theta
    torch.cuda.empty_cache()
    return {
        "algorithm": "first-order Reptile",
        "outer_iters": cfg.reptile_outer,
        "inner_steps": cfg.reptile_inner_steps,
        "inner_lr": cfg.reptile_inner_lr,
        "meta_batch": cfg.reptile_meta_batch,
        "eps0": cfg.reptile_eps,
        "total_inner_grad_steps": cfg.reptile_outer * cfg.reptile_meta_batch * cfg.reptile_inner_steps,
        "families": sorted(aux_tasks.META_FAMILIES),
        "trained_on_heldout_families": False,
        "wall_s": round(time.time() - t0, 1),
        "trace": log,
        "function_preserving": False,
    }


def aux_sft_control(model, tok, cfg: ProgramConfig) -> dict:
    """Control: plain multi-task SFT on the same auxiliary data, no meta-objective."""
    data = aux_tasks.sample_pool(
        aux_tasks.META_FAMILIES, cfg.aux_sft_steps * cfg.reptile_bs, cfg.seed + 7
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.aux_sft_lr, weight_decay=0.01)
    model.train()
    t0, losses = time.time(), []
    for step in range(cfg.aux_sft_steps):
        batch = data[step * cfg.reptile_bs : (step + 1) * cfg.reptile_bs]
        l = locked_recipe.sft_step(model, tok, batch, opt)
        if step % max(cfg.aux_sft_steps // 6, 1) == 0 or step == cfg.aux_sft_steps - 1:
            losses.append({"step": step, "loss": round(l, 4)})
    del opt
    torch.cuda.empty_cache()
    return {
        "algorithm": "multi-task SFT control (same aux data, no meta-objective)",
        "steps": cfg.aux_sft_steps,
        "lr": cfg.aux_sft_lr,
        "families": sorted(aux_tasks.META_FAMILIES),
        "trained_on_heldout_families": False,
        "wall_s": round(time.time() - t0, 1),
        "losses": losses,
        "function_preserving": False,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def load_base(dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=dtype, device_map="cuda"
    )


def apply_program(model, tok, cfg: ProgramConfig) -> dict:
    """Apply the program in place. Order: prior-changing first, geometry last."""
    report: dict = {"config": asdict(cfg), "stages": []}
    report["plasticity_before"] = plasticity_table(model)

    if cfg.reptile_outer > 0:
        report["stages"].append({"reptile": reptile_meta_init(model, tok, cfg)})
    if cfg.aux_sft_steps > 0:
        report["stages"].append({"aux_sft": aux_sft_control(model, tok, cfg)})
    if cfg.redo_tau > 0:
        report["stages"].append({"redo": recycle_dormant_neurons(model, tok, cfg)})
    if cfg.spectral_alpha > 0:
        report["stages"].append({"spectral": apply_spectral_conditioning(model, cfg)})
    if cfg.untie_lm_head or cfg.head_scale != 1.0:
        report["stages"].append({"untie_readout": untie_readout(model)})
    if cfg.head_scale != 1.0:
        report["stages"].append({"head_rescale": apply_head_rescale(model, cfg)})
    if any(s != 1.0 for s in (cfg.qk_scale, cfg.vo_scale, cfg.updown_scale,
                              cfg.ln_attn_scale, cfg.ln_mlp_scale)):
        report["stages"].append({"invariant_rescale": apply_invariant_rescale(model, cfg)})

    report["plasticity_after"] = plasticity_table(model)
    report["exactly_function_preserving_program"] = (
        cfg.reptile_outer == 0 and cfg.aux_sft_steps == 0 and cfg.spectral_alpha == 0
    )
    return report


def build_config(arm: str, **overrides) -> ProgramConfig:
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    kw = dict(ARMS[arm])
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return ProgramConfig(**kw)


def save_checkpoint(model, tok, out: str) -> None:
    model_bf16 = model.to(torch.bfloat16)
    model_bf16.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="final", help=f"one of {sorted(ARMS)}")
    ap.add_argument("--out", default="/tmp/programmed_ckpt")
    ap.add_argument("--report", default=None, help="write the program report here")
    ap.add_argument("--verify-invariance", action="store_true",
                    help="measure pre-adapt NLL on generic prose before and after")
    args = ap.parse_args()

    cfg = build_config(args.arm)
    tok = locked_recipe.load_tokenizer()
    model = load_base()

    nll_before = locked_recipe.pre_adapt_nll(model, tok, GENERIC_TEXTS) if args.verify_invariance else None
    report = apply_program(model, tok, cfg)
    report["arm"] = args.arm
    if args.verify_invariance:
        nll_after = locked_recipe.pre_adapt_nll(model, tok, GENERIC_TEXTS)
        report["invariance_check"] = {
            "pre_adapt_nll_before": round(nll_before, 8),
            "pre_adapt_nll_after": round(nll_after, 8),
            "abs_delta": round(abs(nll_after - nll_before), 8),
        }

    save_checkpoint(model, tok, args.out)
    report["saved_to"] = args.out
    print(json.dumps(report, indent=2, default=str))
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2, default=str)


if __name__ == "__main__":
    main()
