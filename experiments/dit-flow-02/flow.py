"""Rectified-flow objective, resolution-dependent timestep shift, Euler sampler (DESIGN.md §5).

Convention: x_t = (1 - t) * x0 + t * eps, t=1 is pure noise, target velocity v = eps - x0.
"""

from __future__ import annotations

import math

import torch


def num_image_tokens(res: int, vae_factor: int = 8, patch: int = 2) -> int:
    return (res // vae_factor // patch) ** 2


def resolution_shift(res: int, ref_tokens: int = 256, vae_factor: int = 8, patch: int = 2) -> float:
    """s = sqrt(N_img / N_ref): 64->0.25, 128->0.5, 256->1, 512->2."""
    return math.sqrt(num_image_tokens(res, vae_factor, patch) / ref_tokens)


def shift_t(u: torch.Tensor, s: float) -> torch.Tensor:
    return s * u / (1 + (s - 1) * u)


def sample_t(n: int, s: float, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Logit-normal(0, 1) then resolution shift."""
    u = torch.sigmoid(torch.randn(n, device=device, generator=generator))
    return shift_t(u, s)


def flow_loss(model, x0, t, eps, txt_tok, txt_mask, pooled, res_idx) -> torch.Tensor:
    """Per-sample MSE on velocity, averaged over C,H,W -> shape [B] (fp32)."""
    tb = t.view(-1, 1, 1, 1).to(x0.dtype)
    xt = (1 - tb) * x0 + tb * eps
    v = eps - x0
    pred = model(xt, t, txt_tok, txt_mask, pooled, res_idx)
    return (pred.float() - v.float()).pow(2).mean(dim=(1, 2, 3))


@torch.no_grad()
def euler_sample(model, shape, s, txt_tok, txt_mask, pooled, res_idx, null, cfg_scale=4.0, steps=28,
                 generator=None):
    """ODE t: 1 -> 0 on the shifted grid with classifier-free guidance. `null` = (tok, mask, pooled)."""
    device = txt_tok.device
    x = torch.randn(shape, device=device, generator=generator)
    ts = shift_t(torch.linspace(1.0, 0.0, steps + 1, device=device), s)
    B = shape[0]
    tok2 = torch.cat([txt_tok, null[0].expand_as(txt_tok)])
    mask2 = torch.cat([txt_mask, null[1].expand_as(txt_mask)])
    pooled2 = torch.cat([pooled, null[2].expand_as(pooled)])
    res2 = torch.cat([res_idx, res_idx])
    for i in range(steps):
        t = ts[i].expand(2 * B)
        v = model(torch.cat([x, x]), t, tok2, mask2, pooled2, res2).float()
        v_c, v_u = v[:B], v[B:]
        v = v_u + cfg_scale * (v_c - v_u)
        x = x + (ts[i + 1] - ts[i]) * v
    return x
