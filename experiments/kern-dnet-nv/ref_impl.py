"""READ-ONLY Reference Implementation: Gated Delta-Rule Associative Recurrence (BF16).
DO NOT MODIFY THIS FILE.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Model(nn.Module):
    """Exact gated delta-rule recurrence:
      S_t = exp(g_t) * S_{t-1} @ (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
      o_t = S_t @ q_t
    Shapes: q, k, v: (B, H, T, D) bf16; g: (B, H, T) float32 <= 0; beta: (B, H, T) float32 in (0, 1).
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        B, H, T, D = q.shape
        qf = q.float()
        kf = k.float()
        vf = v.float()
        gf = g.float()
        bf = beta.float()

        S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
        out = torch.empty(B, H, T, D, device=q.device, dtype=torch.float32)
        for t in range(T):
            q_t = qf[:, :, t, :]                          # (B, H, D)
            k_t = kf[:, :, t, :]                          # (B, H, D)
            v_t = vf[:, :, t, :]                          # (B, H, D)
            decay = torch.exp(gf[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            b_t = bf[:, :, t].unsqueeze(-1)               # (B, H, 1)

            S = S * decay
            # S @ k_t -> (B, H, D)
            Sk = torch.einsum("bhij,bhj->bhi", S, k_t)
            delta = (v_t - Sk) * b_t                      # (B, H, D)
            S = S + torch.einsum("bhi,bhj->bhij", delta, k_t)
            out[:, :, t, :] = torch.einsum("bhij,bhj->bhi", S, q_t)
        return out.to(q.dtype)


def get_inputs(B: int = 4, H: int = 16, T: int = 1024, D: int = 128, seed: int = 0, device: str = "cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, generator=gen) * (D ** -0.5)
    k = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, generator=gen)
    k = torch.nn.functional.normalize(k.float(), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, generator=gen)
    g = -torch.rand(B, H, T, device=device, dtype=torch.float32, generator=gen) * 0.25 - 0.01
    beta = torch.sigmoid(torch.randn(B, H, T, device=device, dtype=torch.float32, generator=gen) - 0.5)
    return q, k, v, g, beta
