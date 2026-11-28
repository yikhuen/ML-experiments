"""READ-ONLY KernelBench Level-3/4 Reference Block:
Fused Causal Depthwise Conv1D -> SiLU -> Selective Diagonal State-Space Scan -> Gated RMSNorm.
DO NOT MODIFY THIS FILE.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, d_model: int = 512, d_state: int = 16, conv_k: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.conv_k = conv_k
        self.conv_weight = nn.Parameter(torch.randn(d_model, 1, conv_k) * 0.25)
        self.conv_bias = nn.Parameter(torch.zeros(d_model))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.norm_weight = nn.Parameter(torch.ones(d_model))

    def forward(
        self,
        x: torch.Tensor,      # (B, L, D) bf16
        z: torch.Tensor,      # (B, L, D) bf16 gate
        dt: torch.Tensor,     # (B, L, D) bf16 positive step size
        B_in: torch.Tensor,   # (B, L, N) bf16
        C_in: torch.Tensor,   # (B, L, N) bf16
    ) -> torch.Tensor:
        B, L, D = x.shape
        N = self.d_state

        # 1. Causal depthwise conv1d + SiLU
        xt = x.transpose(1, 2)  # (B, D, L)
        xt_pad = F.pad(xt, (self.conv_k - 1, 0))
        u = F.silu(F.conv1d(xt_pad, self.conv_weight.to(x.dtype), self.conv_bias.to(x.dtype), groups=D)).transpose(1, 2)

        # 2. Selective diagonal state-space scan (FP32 state)
        u_f = u.float()
        dt_f = F.softplus(dt.float())
        A = -torch.exp(self.A_log.float())  # (D, N)
        B_f = B_in.float()
        C_f = C_in.float()

        h = torch.zeros(B, D, N, device=x.device, dtype=torch.float32)
        ys = torch.empty(B, L, D, device=x.device, dtype=torch.float32)
        for t in range(L):
            dA = torch.exp(dt_f[:, t, :, None] * A[None, :, :])        # (B, D, N)
            dBu = (dt_f[:, t, :] * u_f[:, t, :]).unsqueeze(-1) * B_f[:, t, None, :]  # (B, D, N)
            h = h * dA + dBu
            ys[:, t, :] = (h * C_f[:, t, None, :]).sum(dim=-1) + u_f[:, t, :] * self.D_skip.float()

        # 3. Gated RMSNorm
        gated = ys * F.silu(z.float())
        rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        out = gated * rms * self.norm_weight.float()
        return out.to(x.dtype)


def get_inputs(B: int = 8, L: int = 1024, D: int = 512, N: int = 16, seed: int = 0, device: str = "cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    z = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    dt = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, generator=gen) * 0.3 - 2.0
    B_in = torch.randn(B, L, N, device=device, dtype=torch.bfloat16, generator=gen) * 0.2
    C_in = torch.randn(B, L, N, device=device, dtype=torch.bfloat16, generator=gen) * 0.2
    return x, z, dt, B_in, C_in
