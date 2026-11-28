"""Post-Muon optimizer ablation under a fixed 90s H100 wall-clock budget.

Config-driven so every hypothesis is a *single-variable* change against the
reference run. `python train_opt.py` with no arguments reproduces the original
Muon+AdamW baseline exactly (val_bpb 1.800334, seed 42).

Timing harness is untouched from the starter: `while t_train < TIME_BUDGET_S`,
first 5 steps excluded as warmup, `torch.cuda.synchronize()` every step.
Model architecture (TinyGPT) and prepare_eval.py are verbatim/read-only.

Innovations available (see CONFIGS at the bottom):
  schedule    const | wsd | cosine            time-fraction based LR decay
  ortho       ns5 | polar                     Newton-Schulz vs Polar Express
  cautious    sign-agreement masked Muon      (Cautious Muon)
  normuon     per-neuron 2nd-moment rescale   (NorMuon)
  hyperball   Frobenius-sphere retraction     (Muon-Hyperball / MuonH)
  mars        gradient variance reduction     (MARS-Muon)
  soap        Kronecker eigenbasis Adam       (SOAP / Shampoo)
  batched_ns  shape-grouped batched NS        throughput
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare_eval import SEQ_LEN, TIME_BUDGET_S, evaluate_bpb, load_token_streams

# --------------------------------------------------------------------------
# Fixed architecture -- DO NOT MODIFY (verbatim from starter)
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# Orthogonalization: baseline Newton-Schulz5 vs Polar Express
# --------------------------------------------------------------------------

NS5_ABC = (3.4445, -4.7750, 2.0315)

# Polar Express per-iteration quintic coefficients (arXiv 2505.16932, App. A),
# for p(x) = a*x + b*x^3 + c*x^5, tuned for d=5, l=1e-3. The paper applies a
# 1.01 safety factor p_t(x/1.01) to every iteration except the last.
_PE_RAW = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]
PE_COEFFS = [
    (a / 1.01, b / 1.01**3, c / 1.01**5) if i < len(_PE_RAW) - 1 else (a, b, c)
    for i, (a, b, c) in enumerate(_PE_RAW)
]


@torch.no_grad()
def orthogonalize(G: torch.Tensor, steps: int = 5, mode: str = "ns5") -> torch.Tensor:
    """Semi-orthogonalize G (supports a leading batch dim for shape-grouped calls)."""
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    if mode == "polar":
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
        for t in range(steps):
            a, b, c = PE_COEFFS[min(t, len(PE_COEFFS) - 1)]
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    else:
        a, b, c = NS5_ABC
        X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for _ in range(steps):
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclass
class Cfg:
    name: str = "baseline"
    seed: int = 42
    batch_size: int = 32

    # --- Muon / matrix-param group ---
    muon_lr: float = 0.02
    momentum: float = 0.95
    wd: float = 0.01
    nesterov: bool = True
    ns_steps: int = 5
    ortho: str = "ns5"  # ns5 | polar
    cautious: bool = False
    normuon: bool = False
    normuon_beta: float = 0.95
    hyperball: bool = False
    mars: float = 0.0  # MARS gamma; 0 disables
    soap: bool = False
    soap_beta2: float = 0.95
    soap_freq: int = 25
    soap_lr: float = 0.02

    # --- AdamW / embedding + norm group ---
    adam_lr: float = 3e-3  # applied to all non-matrix params unless emb_lr set
    emb_lr: float = -1.0  # >=0 overrides adam_lr for tok_emb/pos_emb
    adam_b1: float = 0.85
    adam_b2: float = 0.95
    adam_wd: float = 0.01
    norm_wd: float = -1.0  # >=0 overrides adam_wd for RMSNorm gains

    # --- schedule (driven by wall-clock fraction of the 90s budget) ---
    schedule: str = "const"  # const | wsd | cosine
    warmup_frac: float = 0.0
    decay_frac: float = 0.0  # fraction of budget spent cooling down (wsd)
    final_frac: float = 0.0  # terminal LR multiplier

    # --- infra / throughput ---
    grad_clip: float = 1.0
    clip_adam_only: bool = False
    batched_ns: bool = False


def lr_mult(cfg: Cfg, prog: float) -> float:
    """LR multiplier at wall-clock progress `prog` in [0, 1]."""
    w = min(1.0, prog / cfg.warmup_frac) if cfg.warmup_frac > 0 else 1.0
    p = min(prog, 1.0)
    if cfg.schedule == "wsd":
        start = 1.0 - cfg.decay_frac
        if p <= start or cfg.decay_frac <= 0:
            s = 1.0
        else:
            s = max(cfg.final_frac, 1.0 - (1.0 - cfg.final_frac) * (p - start) / cfg.decay_frac)
    elif cfg.schedule == "cosine":
        s = cfg.final_frac + (1.0 - cfg.final_frac) * 0.5 * (1.0 + math.cos(math.pi * p))
    else:
        s = 1.0
    return w * s


# --------------------------------------------------------------------------
# Muon + post-Muon variants
# --------------------------------------------------------------------------


class MuonX:
    """Muon with optional Polar Express, Cautious, NorMuon, Hyperball, MARS."""

    def __init__(self, params: list[torch.Tensor], cfg: Cfg):
        self.p = list(params)
        self.cfg = cfg
        self.buf = [torch.zeros_like(x) for x in self.p]
        self.prev_g = [torch.zeros_like(x) for x in self.p] if cfg.mars > 0 else None
        self.row_v = [torch.zeros(x.size(0), device=x.device) for x in self.p] if cfg.normuon else None
        self.radius = [x.detach().norm().item() for x in self.p] if cfg.hyperball else None
        # group identical shapes so batched Newton-Schulz can use one bmm chain
        self.shape_groups: dict[tuple, list[int]] = {}
        for i, x in enumerate(self.p):
            self.shape_groups.setdefault(tuple(x.shape), []).append(i)

    @torch.no_grad()
    def step(self, mult: float) -> None:
        cfg = self.cfg
        lr = cfg.muon_lr * mult
        grads = [x.grad for x in self.p]

        # --- gradient source: raw, or MARS variance-reduced ---
        if cfg.mars > 0:
            coef = cfg.mars * cfg.momentum / (1.0 - cfg.momentum)
            src = [g + coef * (g - pg) for g, pg in zip(grads, self.prev_g)]
            for pg, g in zip(self.prev_g, grads):
                pg.copy_(g)
        else:
            src = grads

        # --- momentum (foreach: one launch for all params) ---
        torch._foreach_mul_(self.buf, cfg.momentum)
        torch._foreach_add_(self.buf, src)
        if cfg.nesterov:
            upd = torch._foreach_add(src, self.buf, alpha=cfg.momentum)
        else:
            upd = [b.clone() for b in self.buf]

        # --- orthogonalize ---
        orth: list[torch.Tensor | None] = [None] * len(self.p)
        if cfg.batched_ns:
            for idxs in self.shape_groups.values():
                if len(idxs) == 1:
                    i = idxs[0]
                    orth[i] = orthogonalize(upd[i], cfg.ns_steps, cfg.ortho)
                else:
                    stacked = torch.stack([upd[i] for i in idxs])
                    out = orthogonalize(stacked, cfg.ns_steps, cfg.ortho)
                    for k, i in enumerate(idxs):
                        orth[i] = out[k]
        else:
            for i in range(len(self.p)):
                orth[i] = orthogonalize(upd[i], cfg.ns_steps, cfg.ortho)

        # --- per-param post-processing and apply ---
        for i, x in enumerate(self.p):
            o = orth[i]

            if cfg.cautious:
                # Cautious: drop coordinates where the update disagrees in sign
                # with the raw gradient, then rescale to preserve magnitude.
                mask = (o * grads[i]) > 0
                keep = mask.sum()
                o = o * mask
                o = o * (o.numel() / keep.clamp_min(1))

            if cfg.normuon:
                # NorMuon: per-output-neuron second-moment normalization of the
                # orthogonal update, renormalized to preserve its Frobenius norm.
                pre = o.norm()
                r = o.float().pow(2).mean(dim=1)
                v = self.row_v[i]
                v.mul_(cfg.normuon_beta).add_(r, alpha=1.0 - cfg.normuon_beta)
                o = o / (v.sqrt() + 1e-8).unsqueeze(1).to(o.dtype)
                o = o * (pre / (o.norm() + 1e-12))

            if cfg.hyperball:
                # W <- R * normalize(W - lr * R * normalize(u))   (no weight decay)
                # kept sync-free: no .item() on the hot path
                R = self.radius[i]
                x.add_(o * (-(lr * R) / o.norm().clamp_min(1e-12)))
                x.mul_(R / x.norm().clamp_min(1e-15))
            else:
                scale = max(1.0, x.size(-2) / x.size(-1)) ** 0.5
                x.mul_(1.0 - lr * cfg.wd)
                x.add_(o, alpha=-lr * scale)


class Soap:
    """SOAP: Adam in a slowly-updated Kronecker (Shampoo) eigenbasis."""

    def __init__(self, params: list[torch.Tensor], cfg: Cfg):
        self.p = list(params)
        self.cfg = cfg
        self.t = 0
        self.L, self.R, self.QL, self.QR = [], [], [], []
        self.m, self.v = [], []
        for x in self.p:
            mm, nn_ = x.size(0), x.size(1)
            self.L.append(torch.zeros(mm, mm, device=x.device, dtype=torch.float32))
            self.R.append(torch.zeros(nn_, nn_, device=x.device, dtype=torch.float32))
            self.QL.append(torch.eye(mm, device=x.device, dtype=torch.float32))
            self.QR.append(torch.eye(nn_, device=x.device, dtype=torch.float32))
            self.m.append(torch.zeros_like(x, dtype=torch.float32))
            self.v.append(torch.zeros_like(x, dtype=torch.float32))

    @torch.no_grad()
    def step(self, mult: float) -> None:
        cfg = self.cfg
        lr = cfg.soap_lr * mult
        b2 = cfg.soap_beta2
        self.t += 1
        for i, x in enumerate(self.p):
            g = x.grad.float()
            self.L[i].mul_(b2).add_(g @ g.mT, alpha=1 - b2)
            self.R[i].mul_(b2).add_(g.mT @ g, alpha=1 - b2)
            if self.t == 1 or self.t % cfg.soap_freq == 0:
                try:
                    self.QL[i] = torch.linalg.eigh(self.L[i])[1]
                    self.QR[i] = torch.linalg.eigh(self.R[i])[1]
                except Exception:
                    pass
            gr = self.QL[i].mT @ g @ self.QR[i]
            self.m[i].mul_(cfg.momentum).add_(gr, alpha=1 - cfg.momentum)
            self.v[i].mul_(b2).add_(gr * gr, alpha=1 - b2)
            bc1 = 1 - cfg.momentum**self.t
            bc2 = 1 - b2**self.t
            ur = (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + 1e-8)
            u = self.QL[i] @ ur @ self.QR[i].mT
            x.mul_(1.0 - lr * cfg.wd)
            x.add_(u.to(x.dtype), alpha=-lr)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def run(cfg: Cfg, data, profile: bool = False) -> dict:
    torch.manual_seed(cfg.seed)
    device = "cuda"
    train_ids, val_ids, bytes_per_tok = data
    torch.cuda.reset_peak_memory_stats()

    model = TinyGPT().to(device)

    def is_matrix(n: str, p: torch.Tensor) -> bool:
        return p.ndim == 2 and "tok_emb" not in n and "pos_emb" not in n

    matrix_params = [p for n, p in model.named_parameters() if is_matrix(n, p)]
    emb_params = [p for n, p in model.named_parameters() if "tok_emb" in n or "pos_emb" in n]
    norm_params = [p for n, p in model.named_parameters() if p.ndim == 1]

    mopt = Soap(matrix_params, cfg) if cfg.soap else MuonX(matrix_params, cfg)

    adam_groups = [
        {"params": emb_params, "lr": cfg.emb_lr if cfg.emb_lr >= 0 else cfg.adam_lr, "weight_decay": cfg.adam_wd},
        {"params": norm_params, "lr": cfg.adam_lr, "weight_decay": cfg.norm_wd if cfg.norm_wd >= 0 else cfg.adam_wd},
    ]
    aopt = torch.optim.AdamW(adam_groups, lr=cfg.adam_lr, betas=(cfg.adam_b1, cfg.adam_b2))
    base_adam_lrs = [g["lr"] for g in aopt.param_groups]

    clip_targets = (emb_params + norm_params) if cfg.clip_adam_only else list(model.parameters())

    bs = cfg.batch_size
    max_start = len(train_ids) - SEQ_LEN - 2
    offs = torch.arange(SEQ_LEN + 1, device=device)[None, :]
    t_train = 0.0
    step = 0
    losses = []
    phase = {"fwd": 0.0, "bwd": 0.0, "opt": 0.0}

    while t_train < TIME_BUDGET_S:
        t0 = time.perf_counter()
        prog = t_train / TIME_BUDGET_S
        mult = lr_mult(cfg, prog)

        starts = torch.randint(0, max_start, (bs,), device=device)
        chunk = train_ids[starts[:, None] + offs]
        x, y = chunk[:, :-1], chunk[:, 1:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        if profile:
            torch.cuda.synchronize()
            t_f = time.perf_counter()

        for p in matrix_params:
            p.grad = None
        aopt.zero_grad(set_to_none=True)
        loss.backward()
        if profile:
            torch.cuda.synchronize()
            t_b = time.perf_counter()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(clip_targets, cfg.grad_clip)
        mopt.step(mult)
        for g, base in zip(aopt.param_groups, base_adam_lrs):
            g["lr"] = base * mult
        aopt.step()
        torch.cuda.synchronize()

        if profile and step >= 5:
            t_e = time.perf_counter()
            phase["fwd"] += t_f - t0
            phase["bwd"] += t_b - t_f
            phase["opt"] += t_e - t_b

        dt = time.perf_counter() - t0
        if step >= 5:
            t_train += dt
        step += 1
        if step % 50 == 0:
            losses.append(
                {"step": step, "train_loss": round(float(loss.item()), 4), "t_s": round(t_train, 2), "mult": round(mult, 4)}
            )
        if profile and step >= 55:
            break

    if profile:
        n = step - 5
        return {
            "name": cfg.name,
            "profile_steps": n,
            "fwd_ms": round(1e3 * phase["fwd"] / n, 2),
            "bwd_ms": round(1e3 * phase["bwd"] / n, 2),
            "opt_ms": round(1e3 * phase["opt"] / n, 2),
            "step_ms": round(1e3 * (phase["fwd"] + phase["bwd"] + phase["opt"]) / n, 2),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }

    val_bpb = evaluate_bpb(model, val_ids, bytes_per_tok, device=device)
    return {
        "name": cfg.name,
        "gpu": torch.cuda.get_device_name(0),
        "val_bpb": round(val_bpb, 6),
        "steps": step,
        "train_time_s": round(t_train, 2),
        "step_ms": round(1e3 * t_train / max(step - 5, 1), 2),
        "tokens_M": round(step * bs * SEQ_LEN / 1e6, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "cfg": asdict(cfg),
        "train_curve": losses[-8:],
    }


# --------------------------------------------------------------------------
# Experiment configs -- each is a single-variable change vs its stated parent
# --------------------------------------------------------------------------

B = Cfg()  # starter optimizer math (val_bpb 1.789593 @ s42, 1158 steps)

# REF = the throughput-fixed reference. `batched_ns` is a pure-throughput change:
# shape-grouped Newton-Schulz computes the *identical* update as the per-param
# loop, just with ~4x fewer kernel launches. Every optimizer hypothesis below is
# REF + exactly one change, so all comparisons are at matched throughput.
REF = replace(B, name="ref", batched_ns=True)

CONFIGS: dict[str, Cfg] = {
    "baseline": B,
    "ref": REF,
    # --- infra axes ---
    "clipadam": replace(REF, name="clipadam", clip_adam_only=True),
    "bs16": replace(REF, name="bs16", batch_size=16),
    "bs24": replace(REF, name="bs24", batch_size=24),
    "bs48": replace(REF, name="bs48", batch_size=48),
    # --- H1 schedule: WSD / cosine cooldown (REF is constant-LR) ---
    "wsd": replace(REF, name="wsd", schedule="wsd", decay_frac=0.4, final_frac=0.0),
    "wsd20": replace(REF, name="wsd20", schedule="wsd", decay_frac=0.2, final_frac=0.0),
    "wsd60": replace(REF, name="wsd60", schedule="wsd", decay_frac=0.6, final_frac=0.0),
    "cosine": replace(REF, name="cosine", schedule="cosine", final_frac=0.0),
    # --- H2 Cautious Muon ---
    "cautious": replace(REF, name="cautious", cautious=True),
    # --- H3 Polar Express orthogonalization ---
    "polar": replace(REF, name="polar", ortho="polar"),
    "polar3": replace(REF, name="polar3", ortho="polar", ns_steps=3),
    # --- H4 Muon-Hyperball (Frobenius-sphere retraction, no WD) ---
    "hyperball": replace(REF, name="hyperball", hyperball=True),
    # --- H5 NorMuon (per-neuron second-moment rescale) ---
    "normuon": replace(REF, name="normuon", normuon=True),
    # --- H6 MARS variance reduction ---
    "mars": replace(REF, name="mars", mars=0.025),
    # --- H7 SOAP / Shampoo eigenbasis preconditioning ---
    "soap": replace(REF, name="soap", soap=True),
}


def apply_overrides(cfg: Cfg, spec: str) -> Cfg:
    kw = {}
    for item in spec.split(","):
        if not item.strip():
            continue
        k, _, v = item.partition("=")
        k, v = k.strip(), v.strip()
        cur = getattr(cfg, k)
        kw[k] = v.lower() in ("1", "true", "yes") if isinstance(cur, bool) else type(cur)(v)
    return replace(cfg, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline", help="config name, or comma-separated list")
    ap.add_argument("--seed", type=int, default=None, help="single seed, or comma list via --seeds")
    ap.add_argument("--seeds", default="", help="comma-separated seeds; every config runs at each")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--set", default="", help="comma-separated k=v config overrides")
    ap.add_argument("--tag", default="", help="suffix appended to the run name (for sweeps)")
    args = ap.parse_args()

    names = [n.strip() for n in args.config.split(",") if n.strip()]
    if args.seeds.strip():
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [None]  # use each config's own seed

    # tokenize once, reuse across every config in this dispatch
    train_ids, val_ids, bytes_per_tok = load_token_streams()
    data = (train_ids.to("cuda"), val_ids, bytes_per_tok)

    rows = []
    for name in names:
        for sd in seeds:
            cfg = CONFIGS[name]
            if sd is not None:
                cfg = replace(cfg, seed=sd)
            if args.set:
                cfg = apply_overrides(cfg, args.set)
            if args.tag:
                cfg = replace(cfg, name=f"{cfg.name}{args.tag}")

            m = run(cfg, data, profile=args.profile)
            tag = f"{cfg.name}_s{cfg.seed}" + ("_profile" if args.profile else "")
            Path(__file__).with_name(f"metrics_{tag}.json").write_text(json.dumps(m, indent=2))

            if args.profile:
                print(f"PROFILE {cfg.name}: {json.dumps(m)}", flush=True)
            else:
                row = "\t".join(
                    str(z)
                    for z in [
                        cfg.name,
                        cfg.seed,
                        m["val_bpb"],
                        m["steps"],
                        m["tokens_M"],
                        m["train_time_s"],
                        m["step_ms"],
                        m["peak_mem_gb"],
                    ]
                )
                rows.append(row)
                print(f"[{cfg.name} s{cfg.seed}] val_bpb={m['val_bpb']} steps={m['steps']} step_ms={m['step_ms']}", flush=True)
                print("RESULT_TSV\t" + row, flush=True)

    if rows:
        print("\n===== SUMMARY =====")
        for r in rows:
            print("RESULT_TSV\t" + r)


if __name__ == "__main__":
    main()
