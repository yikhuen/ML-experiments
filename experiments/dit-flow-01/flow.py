"""Rectified-flow pieces: shifted timestep sampling, interpolation, Euler+CFG sampler (DESIGN §3.3, §5, §7)."""

from __future__ import annotations

import math

import torch


def res_shift(r: int, base: float = 128.0) -> float:
    return max(1.0, r / base)


def shift_t(t0: torch.Tensor, s: float) -> torch.Tensor:
    return s * t0 / (1 + (s - 1) * t0)


def sample_t(B: int, r: int, device, base: float = 128.0, stratified: bool = False) -> torch.Tensor:
    """Shifted logit-normal(0, 1). ``stratified`` draws one t per equal-probability stratum, so even the 8-sample
    512px micro-batch covers the whole noise range every step instead of clumping by chance."""
    if stratified:
        u = (torch.arange(B, device=device) + torch.rand(B, device=device)) / B
        z = math.sqrt(2.0) * torch.erfinv((2 * u - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    else:
        z = torch.randn(B, device=device)
    return shift_t(torch.sigmoid(z), res_shift(r, base))


def interpolate(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor):
    """t=1 is pure noise. Returns (x_t, target velocity v = eps - x0)."""
    tt = t.view(-1, 1, 1, 1)
    return (1 - tt) * x0 + tt * eps, eps - x0


@torch.no_grad()
def euler_sample(model, noise, res_id, cond, uncond, r: int, steps: int = 50, cfg: float = 4.0, base: float = 128.0):
    """cond/uncond: (tokens, mask, pooled), batch-aligned with noise."""
    B = noise.shape[0]
    ts = shift_t(torch.linspace(1.0, 0.0, steps + 1, device=noise.device), res_shift(r, base))
    tok = torch.cat([cond[0], uncond[0]])
    mask = torch.cat([cond[1], uncond[1]])
    pooled = torch.cat([cond[2], uncond[2]])
    rid = torch.cat([res_id, res_id])
    x = noise
    for i in range(steps):
        t = ts[i].expand(2 * B)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(torch.cat([x, x]), t, tok, mask, pooled, rid).float()
        vc, vu = v.chunk(2)
        x = x + (ts[i + 1] - ts[i]) * (vu + cfg * (vc - vu))
    return x
