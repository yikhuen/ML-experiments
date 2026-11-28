"""90-second H100 LLM pretraining: post-Muon optimizer search harness.

`python train_opt.py` with no arguments reproduces the original Muon+AdamW
baseline bit-for-bit (variant "baseline").  `--variant NAME` / `--variants
A,B,C` run registered hypotheses; several variants in one process share the
tokenization cost and give an in-process control for GPU clock drift.

The time-budget accounting is identical to the shipped baseline: the first
`WARMUP_FREE` steps are excluded, then wall-clock step time accumulates until
TIME_BUDGET_S.  `wall_total_s` is also reported so any warmup/compile cost is
visible and auditable.

DO NOT MODIFY prepare_eval.py or the TinyGPT architecture.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare_eval import SEQ_LEN, TIME_BUDGET_S, evaluate_bpb, load_token_streams

WARMUP_FREE = 5  # steps excluded from the budget, same as the shipped baseline


# ----------------------------------------------------------------------------
# Model (FIXED ARCHITECTURE - do not change)
# ----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


class Block(nn.Module):
    def __init__(self, d: int = 512, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d * 4, bias=False)
        self.w2 = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        g, u = self.w1(self.n2(x)).chunk(2, dim=-1)
        x = x + self.w2(F.silu(g) * u)
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int = 151936, d: int = 512, depth: int = 8, n_heads: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(SEQ_LEN, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(depth)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


# ----------------------------------------------------------------------------
# Orthogonalization: Jordan quintic Newton-Schulz vs Polar Express
# ----------------------------------------------------------------------------
JORDAN_ABC = (3.4445, -4.7750, 2.0315)

# Polar Express (Amsel et al. 2025) per-iteration coefficient schedule: each
# step uses the optimal odd quintic for the current singular-value interval
# instead of reusing one fixed polynomial, so orthogonality converges in
# noticeably fewer matmuls.  Tail converges to (15/8, -10/8, 3/8), the exact
# order-5 Newton-Schulz polar iteration.
PE_COEFFS = [
    (8.28721201814563, -23.595886519098837, 13.012276529422698),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]


def _coeff_schedule(mode: str, steps: int):
    if mode == "jordan":
        return [JORDAN_ABC] * steps
    if mode == "pe":
        if steps <= len(PE_COEFFS):
            return PE_COEFFS[:steps]
        return PE_COEFFS + [PE_COEFFS[-1]] * (steps - len(PE_COEFFS))
    raise ValueError(f"unknown ns mode {mode}")


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, mode: str = "jordan") -> torch.Tensor:
    """Odd-quintic Newton-Schulz / Polar Express orthogonalization.

    The Polar Express early coefficients only contract when sigma_max sits well
    below 1 (its first polynomial has p(1) = -2.30, vs 0.70 for the Jordan
    quintic), so under Frobenius normalization they can diverge to inf in
    bf16.  `mode="pe_safe"` keeps the fast PE schedule but projects each
    iterate back onto the Frobenius ball of a perfectly orthogonal matrix
    (||X||_F = sqrt(min(m, n))), which is a hard upper bound no orthogonal
    factor can exceed.  Costs one norm + one scalar scale per iteration.
    """
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    safeguard = mode == "pe_safe"
    sched = _coeff_schedule("pe" if safeguard else mode, steps)
    cap = float(min(X.size(-2), X.size(-1))) ** 0.5
    for a, b, c in sched:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
        if safeguard:
            nrm = X.norm(dim=(-2, -1), keepdim=True)
            X = X * (cap / nrm.clamp_min(1e-7)).clamp(max=1.0)
    if transposed:
        X = X.mT
    return X.to(G.dtype)


# ----------------------------------------------------------------------------
# Muon++ : one optimizer with every hypothesis behind a flag
# ----------------------------------------------------------------------------
def _muon_direction(upd, g, st, group, t: int):
    """Muon update direction for a 2-D matrix OR a 3-D stack of same-shape
    matrices. Every reduction below uses dim=-1/(-2,-1) with keepdim, so the
    batched and per-param paths execute identical math."""
    eps = group["eps"]
    orth = zeropower_via_newtonschulz5(upd, group["ns_steps"], group["ns_mode"])

    if group["ns_renorm"]:
        # Make step size invariant to orthogonalization quality: a perfect
        # orthogonal factor has ||X||_F = sqrt(min(m, n)). Without this, a
        # *better* orthogonalizer silently acts as a higher learning rate,
        # which is exactly what made raw Polar Express diverge here.
        cap = float(min(orth.size(-2), orth.size(-1))) ** 0.5
        orth = orth * (cap / orth.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

    # NorMuon and Cautious are NORM-PRESERVING: they redistribute the update
    # across coordinates but keep ||upd||_F fixed, so neither silently
    # rescales the effective learning rate.
    if group["normuon"]:
        b2 = group["normuon_beta"]
        if "v" not in st:
            st["v"] = torch.zeros(*orth.shape[:-1], 1, device=orth.device, dtype=torch.float32)
        v = st["v"]
        v.mul_(b2).add_(orth.float().pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - b2)
        denom = (v / (1.0 - b2 ** t)).sqrt().add_(eps)
        pre = orth.norm(dim=(-2, -1), keepdim=True)
        orth = orth / denom.to(orth.dtype)
        orth = orth * (pre / orth.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

    if group["cautious"]:
        m = (orth * g > 0).to(orth.dtype)
        pre = orth.norm(dim=(-2, -1), keepdim=True)
        orth = orth * m
        orth = orth * (pre / orth.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

    return orth


def _mars_correct(g, st, group):
    """MARS scaled stochastic recursive momentum with a gradient-norm safeguard."""
    mars, mom, eps = group["mars"], group["momentum"], group["eps"]
    if "prev_g" not in st:
        st["prev_g"] = torch.zeros_like(g)
    prev = st["prev_g"]
    c = g.add(g - prev, alpha=mars * mom / (1.0 - mom))
    cn = c.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    gn = g.norm(dim=(-2, -1), keepdim=True)
    c = c * (gn * 2.0 / cn).clamp(max=1.0)
    prev.copy_(g)
    return c


class MuonPlus(torch.optim.Optimizer):
    """Muon with optional safeguarded Polar Express coefficients, Nesterov vs
    heavy-ball momentum, MARS variance reduction, cautious sign-agreement
    masking, NorMuon per-row second-moment normalization, orthogonalization-
    quality-invariant step renormalization, and Hyperball spherical weight-norm
    projection in place of decoupled weight decay.

    grouped=True stacks same-shape matrices and runs ONE batched Newton-Schulz
    per shape group -- a pure throughput win on identical math.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        wd: float = 0.01,
        ns_steps: int = 5,
        ns_mode: str = "jordan",
        ns_renorm: bool = False,
        grouped: bool = False,
        nesterov: bool = True,
        cautious: bool = False,
        normuon: bool = False,
        normuon_beta: float = 0.95,
        mars: float = 0.0,
        hyperball: float = 0.0,
        hyperball_hard: bool = False,
        eps: float = 1e-8,
    ):
        super().__init__(
            params,
            dict(
                lr=lr, momentum=momentum, wd=wd, ns_steps=ns_steps, ns_mode=ns_mode,
                ns_renorm=ns_renorm, nesterov=nesterov, cautious=cautious,
                normuon=normuon, normuon_beta=normuon_beta, mars=mars,
                hyperball=hyperball, hyperball_hard=hyperball_hard, eps=eps,
            ),
        )
        self._t = 0
        self._grouped = grouped
        if hyperball > 0.0:
            for group in self.param_groups:
                for p in group["params"]:
                    # per-output-row L2 radius at initialization
                    self.state[p]["r0"] = p.detach().norm(dim=-1, keepdim=True).clone()
        # stack same-shape matrices so Newton-Schulz runs once per shape group
        self._shape_groups: list[tuple] = []
        if grouped:
            for gi, group in enumerate(self.param_groups):
                by_shape: dict[tuple, list] = {}
                for p in group["params"]:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
                for ps in by_shape.values():
                    self._shape_groups.append((gi, ps, {}))

    @torch.no_grad()
    def step(self, lr_mult: float = 1.0, wd_mult: float = 1.0):
        self._t += 1
        if self._grouped:
            self._step_grouped(lr_mult, wd_mult)
        else:
            self._step_plain(lr_mult, wd_mult)

    def _step_plain(self, lr_mult: float, wd_mult: float):
        for group in self.param_groups:
            lr, wd = group["lr"] * lr_mult, group["wd"] * wd_mult
            mom = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                g_eff = _mars_correct(g, st, group) if group["mars"] > 0.0 else g
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(mom).add_(g_eff)
                upd = g_eff.add(buf, alpha=mom) if group["nesterov"] else buf
                orth = _muon_direction(upd, g, st, group, self._t)
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if group["hyperball"] > 0.0:
                    p.add_(orth, alpha=-lr * scale)
                    rn = p.norm(dim=-1, keepdim=True).clamp_min(group["eps"])
                    ratio = group["hyperball"] * st["r0"] / rn
                    p.mul_(ratio if group["hyperball_hard"] else ratio.clamp(max=1.0))
                else:
                    p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)

    def _step_grouped(self, lr_mult: float, wd_mult: float):
        """Same math as _step_plain, but one batched Newton-Schulz per shape
        group instead of one per matrix (4 bmm chains instead of 32 here)."""
        for gi, ps, st in self._shape_groups:
            group = self.param_groups[gi]
            if ps[0].grad is None:
                continue
            lr, wd = group["lr"] * lr_mult, group["wd"] * wd_mult
            mom = group["momentum"]
            g = torch.stack([p.grad for p in ps])
            g_eff = _mars_correct(g, st, group) if group["mars"] > 0.0 else g
            if "buf" not in st:
                st["buf"] = torch.zeros_like(g)
            buf = st["buf"]
            buf.mul_(mom).add_(g_eff)
            upd = g_eff.add(buf, alpha=mom) if group["nesterov"] else buf
            orth = _muon_direction(upd, g, st, group, self._t)
            scale = max(1.0, ps[0].size(-2) / ps[0].size(-1)) ** 0.5
            views = list(orth.unbind(0))
            if group["hyperball"] > 0.0:
                torch._foreach_add_(ps, views, alpha=-lr * scale)
                if "r0s" not in st:
                    st["r0s"] = torch.stack([self.state[p]["r0"] for p in ps])
                rn = torch.stack([p.detach() for p in ps]).norm(dim=-1, keepdim=True)
                ratio = group["hyperball"] * st["r0s"] / rn.clamp_min(group["eps"])
                if not group["hyperball_hard"]:
                    ratio = ratio.clamp(max=1.0)
                # _foreach_mul_ does not broadcast (m,1) against (m,n); the
                # expensive part (Newton-Schulz) is already batched, so a short
                # per-matrix loop here costs nothing measurable.
                for p, r in zip(ps, ratio.unbind(0)):
                    p.mul_(r)
            else:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, views, alpha=-lr * scale)


# ----------------------------------------------------------------------------
# Config / variant registry
# ----------------------------------------------------------------------------
@dataclass
class Cfg:
    name: str = "baseline"
    note: str = ""
    bs: int = 32
    # Muon
    muon_lr: float = 0.02
    muon_mom: float = 0.95
    muon_wd: float = 0.01
    ns_steps: int = 5
    ns_mode: str = "jordan"
    ns_renorm: bool = False
    grouped: bool = False
    nesterov: bool = True
    cautious: bool = False
    normuon: bool = False
    mars: float = 0.0
    hyperball: float = 0.0
    hyperball_hard: bool = False
    # AdamW (embeddings / positions / norm gains)
    adam_lr: float = 3e-3
    emb_lr: float | None = None
    gain_lr: float | None = None
    adam_b1: float = 0.85
    adam_b2: float = 0.95
    adam_wd: float = 0.01
    emb_wd: float | None = None
    # schedule (driven by elapsed-time fraction of the 90s budget)
    sched: str = "const"            # const | wsd
    warmup_frac: float = 0.0
    decay_frac: float = 0.0
    final_mult: float = 0.0
    # efficiency
    loss_mode: str = "fp32"         # fp32 | bf16
    clip_mode: str = "all"          # all | adam | none
    clip: float = 1.0
    compile: bool = False
    seed: int = 42


def _wsd(prog: float, cfg: Cfg) -> float:
    wu, dec = cfg.warmup_frac, cfg.decay_frac
    if wu > 0.0 and prog < wu:
        # floor so the first step is not an exact no-op (prog starts at 0)
        return max(prog / wu, 1e-2)
    if dec > 0.0 and prog > 1.0 - dec:
        t = min((prog - (1.0 - dec)) / dec, 1.0)
        return cfg.final_mult + (1.0 - cfg.final_mult) * (1.0 - t)
    return 1.0


def lr_mult_at(prog: float, cfg: Cfg) -> float:
    return 1.0 if cfg.sched == "const" else _wsd(prog, cfg)


BASE = Cfg()

VARIANTS: dict[str, Cfg] = {
    "baseline": BASE,
}


def register(name: str, note: str, **kw) -> None:
    VARIANTS[name] = replace(BASE, name=name, note=note, **kw)


def stack(name: str, parent: str, note: str, **kw) -> None:
    """Register a variant that inherits a parent stack plus further changes."""
    VARIANTS[name] = replace(VARIANTS[parent], name=name, note=note, **kw)


# Each variant below is ONE change off the baseline so deltas are attributable.
# Winners get stacked explicitly in the "sX_*" stage variants.

# --- H1 numerical efficiency: skip the 2.5e9-element fp32 logit copy ---------
register("eff_bf16loss", "bf16 cross-entropy (no fp32 logit materialization)", loss_mode="bf16")
register("eff_clipadam", "clip only AdamW params (Muon is scale-invariant)", clip_mode="adam")
register("eff_noclip", "no gradient clipping", clip_mode="none")

# --- H2 Polar Express orthogonalization -------------------------------------
register("pe5", "Safeguarded Polar Express coeffs, 5 steps", ns_mode="pe_safe")
register("pe3", "Safeguarded Polar Express, 3 steps (cheaper)", ns_mode="pe_safe", ns_steps=3)

# --- H3 WSD time-based schedule ---------------------------------------------
register("wsd", "WSD: 3% warmup + 40% linear cooldown on wall-clock fraction",
         sched="wsd", warmup_frac=0.03, decay_frac=0.40)

# --- H4 Cautious Muon --------------------------------------------------------
register("cautious", "Cautious Muon (mask coords disagreeing with grad)", cautious=True)

# --- H5 NorMuon --------------------------------------------------------------
register("normuon", "NorMuon per-row second-moment normalization", normuon=True)

# --- H6 MARS variance reduction ---------------------------------------------
register("mars", "MARS variance-reduced Muon (gamma=0.025)", mars=0.025)

# --- H7 Hyperball spherical weight-norm constraint --------------------------
register("hyperball", "Hyperball row-norm ball (1.5x init radius), no weight decay",
         hyperball=1.5, muon_wd=0.0)

# --- H8 tied-embedding LR ----------------------------------------------------
register("emblr", "Higher tied-embedding LR, no embedding weight decay",
         emb_lr=6e-3, emb_wd=0.0)

# --- H9 learning-rate scale (run is underfit, so probe higher) --------------
register("lr2x", "2x Muon LR", muon_lr=0.04)
register("lrhalf", "0.5x Muon LR", muon_lr=0.01)

# --- H10 batched Newton-Schulz (throughput; identical math) -----------------
register("grouped", "one batched NS per shape group (4 bmm vs 32 matmul chains)", grouped=True)

# --- H11 orthogonalization-quality-invariant step renormalization ----------
register("nsrenorm", "renormalize update to ||X||_F=sqrt(min(m,n))", ns_renorm=True)
register("pe5_renorm", "safeguarded Polar Express + step renormalization",
         ns_mode="pe_safe", ns_renorm=True)
register("bs16", "half batch (2x optimizer steps per token)", bs=16)
register("bs24", "bs=24", bs=24)
register("bs48", "bs=48", bs=48)

# --- H12 torch.compile fusion of RMSNorm/SiLU/cross-entropy -----------------
register("compile", "torch.compile the model+loss (fuses logit/softmax passes)",
         loss_mode="bf16", compile=True)



# ----------------------------------------------------------------------------
# Stage 1 stack: the three confirmed batch-A winners combined.
#   bf16 CE (-0.016), bs16 (-0.041), emblr (-0.041); WSD regressed, excluded.
# ----------------------------------------------------------------------------
register("s1", "STACK bf16 CE + bs16 + emb_lr 6e-3/no emb wd",
         loss_mode="bf16", bs=16, emb_lr=6e-3, emb_wd=0.0)
stack("s1g", "s1", "s1 + batched Newton-Schulz", grouped=True)
stack("s1g_bs8", "s1g", "s1g with bs=8", bs=8)
stack("s1g_bs24", "s1g", "s1g with bs=24", bs=24)
stack("s1g_wd0", "s1g", "s1g with all weight decay off", muon_wd=0.0, adam_wd=0.0)
stack("s1g_wsdmild", "s1g", "s1g + mild cooldown (15%, floor 0.1)",
      sched="wsd", warmup_frac=0.02, decay_frac=0.15, final_mult=0.1)

# Disentangle the two changes bundled inside "emblr"
register("emb_lronly", "emb_lr=6e-3 only (keep emb weight decay)", emb_lr=6e-3)
register("emb_wdonly", "emb weight decay 0 only (keep lr 3e-3)", emb_wd=0.0)

# ----------------------------------------------------------------------------
# Stage 2: optimizer / update-rule innovations evaluated ON TOP of the fast
# stack, so each is judged in the regime we actually ship rather than against
# the slow baseline (where a throughput cost would be hidden).
# ----------------------------------------------------------------------------
stack("s1g_cautious", "s1g", "s1g + Cautious Muon (norm-preserving mask)", cautious=True)
stack("s1g_normuon", "s1g", "s1g + NorMuon per-row second moment", normuon=True)
stack("s1g_mars", "s1g", "s1g + MARS variance reduction (gamma=0.025)", mars=0.025)
stack("s1g_hyperball", "s1g", "s1g + Hyperball row-norm ball, no Muon wd",
      hyperball=1.5, muon_wd=0.0)
stack("s1g_hyperball_sphere", "s1g", "s1g + Hyperball hard sphere, no Muon wd",
      hyperball=1.0, hyperball_hard=True, muon_wd=0.0)
stack("s1g_nsrenorm", "s1g", "s1g + step renormalization to sqrt(min(m,n))",
      ns_renorm=True)
stack("s1g_pe5renorm", "s1g", "s1g + safeguarded Polar Express + step renorm",
      ns_mode="pe_safe", ns_renorm=True)
stack("s1g_heavyball", "s1g", "s1g with heavy-ball instead of Nesterov", nesterov=False)

# learning-rate / momentum sweeps in the fast regime
stack("s1g_mlr03", "s1g", "s1g Muon lr 0.03", muon_lr=0.03)
stack("s1g_mlr015", "s1g", "s1g Muon lr 0.015", muon_lr=0.015)
stack("s1g_mom98", "s1g", "s1g momentum 0.98", muon_mom=0.98)
stack("s1g_mom90", "s1g", "s1g momentum 0.90", muon_mom=0.90)
stack("s1g_emblr10", "s1g", "s1g emb_lr 1e-2", emb_lr=1e-2)
stack("s1g_emblr15", "s1g", "s1g emb_lr 1.5e-2", emb_lr=1.5e-2)
stack("s1g_compile", "s1g", "s1g + torch.compile", compile=True)

# ----------------------------------------------------------------------------
# Stage 3: separate "orthogonalization quality" from "step size".
#
# probe_orth.py measures mean|sigma-1| at 5 steps = 0.34 (Jordan) vs 0.20 (PE),
# i.e. the Jordan quintic leaves mean sigma ~= 0.66 and PE ~= 0.80.  Because the
# update is used unnormalized, Muon's tuned lr=0.02 has silently absorbed
# Jordan's ~0.66 shrinkage: turning on ns_renorm (||X||_F -> sqrt(min(m,n)))
# is therefore a ~1/0.66 = 1.5x effective LR increase, and swapping in PE is a
# further ~1.21x.  That confound is almost certainly why s1g_nsrenorm regressed
# and s1g_pe5renorm diverged outright rather than either being a clean test of
# whether better orthogonality helps.
#
# These variants hold step size fixed by dividing the LR by the same factor
# renorm multiplies it, so the ONLY remaining difference is spectral quality.
# ----------------------------------------------------------------------------
stack("s1g_renorm_lr13", "s1g", "s1g + step renorm, LR compensated 0.02->0.0133",
      ns_renorm=True, muon_lr=0.0133)
stack("s1g_pe5", "s1g", "s1g + safeguarded Polar Express, no renorm", ns_mode="pe_safe")
stack("s1g_pe5renorm_lr13", "s1g", "s1g + PE + step renorm, LR compensated to 0.0133",
      ns_mode="pe_safe", ns_renorm=True, muon_lr=0.0133)
stack("s1g_pe5renorm_lr10", "s1g", "s1g + PE + step renorm, LR 0.010",
      ns_mode="pe_safe", ns_renorm=True, muon_lr=0.010)

# If step size is what matters and not spectral quality, then buying steps/sec
# by cutting Newton-Schulz iterations should be free once renorm removes the
# shrinkage confound.  NS is a fixed ~12 ms of every step regardless of batch
# size, so at bs=16 it is a large fraction of the budget.
stack("s1g_ns3", "s1g", "s1g with 3 Newton-Schulz steps (Jordan, cheaper)", ns_steps=3)
stack("s1g_pe3renorm_lr13", "s1g", "s1g + PE 3 steps + renorm, LR 0.0133",
      ns_mode="pe_safe", ns_steps=3, ns_renorm=True, muon_lr=0.0133)

# ----------------------------------------------------------------------------
# Stage 2b: rebuild the stack after batch B corrected the batch-A attribution.
#
# Batch A credited "emblr" (-0.041), but that variant bundled TWO changes.
# Splitting them shows the credit was misassigned:
#   emb_lronly (lr 6e-3, keep emb wd)   1.745706   <- the real winner
#   emblr      (lr 6e-3, emb wd 0)      1.758209
#   emb_wdonly (emb wd 0 only)          1.796068   <- ~neutral alone
# so emb_wd=0 *costs* ~+0.0125, and every s1* stack inherited that harmful
# half.  Worse, the stack is worse than its parts: bs16 alone is 1.758525 and
# emblr alone 1.758209, but s1 (both) is 1.773012.  Halving the batch doubles
# the number of optimizer steps, so a raised embedding LR is applied twice as
# often -- the tied embedding over-updates.  The two winners are competing for
# the same effective-LR headroom rather than composing.
#
# These variants probe batch size x embedding LR jointly in the fast
# (bf16 CE + batched NS) regime, with emb_wd left at its default.
# ----------------------------------------------------------------------------
_FAST = dict(loss_mode="bf16", grouped=True)

register("s2_bs32_emb6", "FAST bs32, emb_lr 6e-3 (best single, now sped up)",
         bs=32, emb_lr=6e-3, **_FAST)
register("s2_bs32_emb9", "FAST bs32, emb_lr 9e-3 (push emb LR where it helped)",
         bs=32, emb_lr=9e-3, **_FAST)
register("s2_bs16_emb6", "FAST bs16, emb_lr 6e-3 (= s1g but emb wd restored)",
         bs=16, emb_lr=6e-3, **_FAST)
register("s2_bs16_emb45", "FAST bs16, emb_lr 4.5e-3 (emb LR scaled down for 2x steps)",
         bs=16, emb_lr=4.5e-3, **_FAST)
register("s2_bs16_emb3", "FAST bs16, default emb_lr 3e-3 (does emb LR help at all here)",
         bs=16, **_FAST)
register("s2_bs8_emb45", "FAST bs8, emb_lr 4.5e-3", bs=8, emb_lr=4.5e-3, **_FAST)

# ----------------------------------------------------------------------------
# Stage 3b: bf16 CE is a *step-count* win, not a quality win -- and the fp32
# logit copy it removes gets cheap at small batch.
#
# Batch C showed bf16 CE reverses sign once steps are plentiful:
#   bs32, emb_lr 6e-3:  fp32 CE 1.745706 -> bf16 CE 1.818449  (+354 steps)
#   bs16, emb_lr 3e-3:  fp32 CE 1.758525 -> bf16 CE 1.778566  (+656 steps)
# Off the slow baseline bf16 CE looked like a -0.0157 win, but that was its
# step gain (1172 -> 1412) outrunning a precision cost it was hiding.  With
# 2.6k+ steps the extra steps buy little and the lost logit precision
# dominates.  (grouped cannot be responsible: test_equiv.py shows it is
# bit-identical, and it only ever adds steps.)
#
# The fp32 logit materialization is bs*SEQ_LEN*vocab floats -- 10 GB at bs=32
# but only 2.5 GB at bs=8 -- so its throughput penalty shrinks with the batch.
# At small batch we should be able to keep fp32 precision AND the step count,
# which is the combination no variant has tested.
# ----------------------------------------------------------------------------
_FP32FAST = dict(loss_mode="fp32", grouped=True)

register("s3_bs8_emb45", "fp32 CE + batched NS, bs8, emb_lr 4.5e-3",
         bs=8, emb_lr=4.5e-3, **_FP32FAST)
register("s3_bs8_emb6", "fp32 CE + batched NS, bs8, emb_lr 6e-3",
         bs=8, emb_lr=6e-3, **_FP32FAST)
register("s3_bs8_emb3", "fp32 CE + batched NS, bs8, default emb_lr",
         bs=8, **_FP32FAST)
register("s3_bs4_emb45", "fp32 CE + batched NS, bs4, emb_lr 4.5e-3",
         bs=4, emb_lr=4.5e-3, **_FP32FAST)
register("s3_bs12_emb45", "fp32 CE + batched NS, bs12, emb_lr 4.5e-3",
         bs=12, emb_lr=4.5e-3, **_FP32FAST)
register("s3_bs16_emb45", "fp32 CE + batched NS, bs16, emb_lr 4.5e-3",
         bs=16, emb_lr=4.5e-3, **_FP32FAST)

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def build_optimizers(model: nn.Module, cfg: Cfg):
    matrix_params, emb_params, gain_params = [], [], []
    for n, p in model.named_parameters():
        if p.ndim == 2 and "tok_emb" not in n and "pos_emb" not in n:
            matrix_params.append(p)
        elif p.ndim == 2:
            emb_params.append(p)
        else:
            gain_params.append(p)

    opt_muon = MuonPlus(
        matrix_params, lr=cfg.muon_lr, momentum=cfg.muon_mom, wd=cfg.muon_wd,
        ns_steps=cfg.ns_steps, ns_mode=cfg.ns_mode, ns_renorm=cfg.ns_renorm,
        grouped=cfg.grouped, nesterov=cfg.nesterov, cautious=cfg.cautious,
        normuon=cfg.normuon, mars=cfg.mars, hyperball=cfg.hyperball,
        hyperball_hard=cfg.hyperball_hard,
    )
    emb_lr = cfg.adam_lr if cfg.emb_lr is None else cfg.emb_lr
    gain_lr = cfg.adam_lr if cfg.gain_lr is None else cfg.gain_lr
    emb_wd = cfg.adam_wd if cfg.emb_wd is None else cfg.emb_wd
    groups = [
        dict(params=emb_params, lr=emb_lr, weight_decay=emb_wd),
        dict(params=gain_params, lr=gain_lr, weight_decay=cfg.adam_wd),
    ]
    opt_adam = torch.optim.AdamW(groups, lr=cfg.adam_lr, betas=(cfg.adam_b1, cfg.adam_b2),
                                 weight_decay=cfg.adam_wd)
    for g in opt_adam.param_groups:
        g["base_lr"] = g["lr"]
    return opt_muon, opt_adam, matrix_params, emb_params + gain_params


def run_trial(cfg: Cfg, train_ids: torch.Tensor, val_ids: torch.Tensor,
              bytes_per_tok: float, device: str = "cuda", budget_s: float = TIME_BUDGET_S) -> dict:
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats()

    model = TinyGPT().to(device)
    opt_muon, opt_adam, matrix_params, adam_params = build_optimizers(model, cfg)

    fwd = model
    if cfg.compile:
        fwd = torch.compile(model)

    use_fp32_logits = cfg.loss_mode == "fp32"

    batch_size = cfg.bs
    max_start = len(train_ids) - SEQ_LEN - 2
    offs = torch.arange(SEQ_LEN + 1, device=device)[None, :]
    t_train = 0.0
    step = 0
    losses: list[dict] = []
    wall0 = time.perf_counter()

    while t_train < budget_s:
        t0 = time.perf_counter()
        prog = min(t_train / budget_s, 1.0)
        lm = lr_mult_at(prog, cfg)

        starts = torch.randint(0, max_start, (batch_size,), device=device)
        chunk = train_ids[starts[:, None] + offs]
        x, y = chunk[:, :-1], chunk[:, 1:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(x)
            flat = logits.reshape(-1, logits.size(-1))
            if use_fp32_logits:
                flat = flat.float()
            loss = F.cross_entropy(flat, y.reshape(-1))

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        loss.backward()

        if cfg.clip_mode == "all":
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        elif cfg.clip_mode == "adam":
            torch.nn.utils.clip_grad_norm_(adam_params, cfg.clip)

        for g in opt_adam.param_groups:
            g["lr"] = g["base_lr"] * lm
        opt_muon.step(lr_mult=lm)
        opt_adam.step()
        torch.cuda.synchronize()

        dt = time.perf_counter() - t0
        if step >= WARMUP_FREE:
            t_train += dt
        step += 1
        if step % 50 == 0:
            losses.append({"step": step, "train_loss": round(float(loss.item()), 4),
                           "t_s": round(t_train, 2), "lr_mult": round(lm, 4)})

    wall_train = time.perf_counter() - wall0
    val_bpb = evaluate_bpb(model, val_ids, bytes_per_tok, device=device)

    out = {
        "variant": cfg.name,
        "budget_s": budget_s,
        "note": cfg.note,
        "gpu": torch.cuda.get_device_name(0),
        "val_bpb": round(val_bpb, 6),
        "steps": step,
        "train_time_s": round(t_train, 2),
        "wall_total_s": round(wall_train, 2),
        "tokens_M": round(step * batch_size * SEQ_LEN / 1e6, 3),
        "ms_per_step": round(1000.0 * t_train / max(step - WARMUP_FREE, 1), 2),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "train_curve": losses[-10:],
    }

    del model, opt_muon, opt_adam, matrix_params, adam_params, fwd
    gc.collect()
    torch.cuda.empty_cache()
    return out


_FIELD_TYPES = {f.name: f.type for f in fields(Cfg)}


def _coerce(field_name: str, raw: str):
    """Parse a --set override against the declared Cfg field type."""
    t = str(_FIELD_TYPES[field_name])
    if "bool" in t:
        if raw.lower() in ("true", "1", "yes"):
            return True
        if raw.lower() in ("false", "0", "no"):
            return False
        raise SystemExit(f"--set {field_name}: expected bool, got {raw!r}")
    if "int" in t and "float" not in t:
        return int(raw)
    if "float" in t:
        return None if raw.lower() == "none" else float(raw)
    return raw


def apply_overrides(cfg: Cfg, spec: str | None) -> Cfg:
    """`--set loss_mode=bf16,grouped=true,muon_lr=0.03` -> a modified Cfg.
    Lets winners be stacked and hyperparameters swept without editing code."""
    if not spec:
        return cfg
    kw, tags = {}, []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"--set expects k=v, got {item!r}")
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in _FIELD_TYPES:
            raise SystemExit(f"--set: unknown Cfg field {k!r}")
        kw[k] = _coerce(k, v)
        tags.append(f"{k}={v}")
    name = cfg.name + "+" + "+".join(tags)
    note = (cfg.note + " | " if cfg.note else "") + "set " + ",".join(tags)
    return replace(cfg, name=name, note=note, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--variants", default=None, help="comma-separated list")
    ap.add_argument("--set", dest="overrides", default=None,
                    help="comma-separated Cfg overrides applied to every variant, "
                         "e.g. --set loss_mode=bf16,grouped=true,muon_lr=0.03")
    ap.add_argument("--tag", default=None, help="override the recorded variant name")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--budget", type=float, default=TIME_BUDGET_S,
                    help="DEBUG ONLY: shorten the time budget for smoke tests. "
                         "Reported results must use the default 90s.")
    args = ap.parse_args()

    if args.list:
        for k, v in VARIANTS.items():
            print(f"{k:24s} {v.note}")
        return

    names = ["baseline"]
    if args.variants:
        names = [s.strip() for s in args.variants.split(",") if s.strip()]
    elif args.variant:
        names = [args.variant]
    for n in names:
        if n not in VARIANTS:
            raise SystemExit(f"unknown variant {n!r}; --list to see options")

    device = "cuda"
    torch.manual_seed(42)
    train_ids, val_ids, bytes_per_tok = load_token_streams()
    print(f"[data] train_tokens={len(train_ids)} val_tokens={len(val_ids)} "
          f"bytes_per_tok={bytes_per_tok:.4f}", flush=True)
    train_ids = train_ids.to(device)

    all_metrics = []
    for n in names:
        cfg = VARIANTS[n]
        if args.seed is not None:
            cfg = replace(cfg, seed=args.seed)
        cfg = apply_overrides(cfg, args.overrides)
        if args.tag:
            cfg = replace(cfg, name=args.tag)
        m = run_trial(cfg, train_ids, val_ids, bytes_per_tok, device=device, budget_s=args.budget)
        all_metrics.append(m)
        print(f"val_bpb: {m['val_bpb']} | variant: {n} | steps: {m['steps']} | "
              f"ms/step: {m['ms_per_step']} | tokens_M: {m['tokens_M']}", flush=True)
        print("RESULT\t" + json.dumps(m), flush=True)

    out = all_metrics[0] if len(all_metrics) == 1 else {"runs": all_metrics}
    Path(__file__).with_name("metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
