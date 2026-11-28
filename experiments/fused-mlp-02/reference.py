"""Reference PyTorch implementation of a pre-norm SwiGLU Transformer MLP block."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, hidden_size: int = 2048, intermediate_size: int = 5632, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.w_gate = nn.Parameter(torch.empty(intermediate_size, hidden_size))
        self.w_up = nn.Parameter(torch.empty(intermediate_size, hidden_size))
        self.w_down = nn.Parameter(torch.empty(hidden_size, intermediate_size))
        nn.init.normal_(self.w_gate, std=0.02)
        nn.init.normal_(self.w_up, std=0.02)
        nn.init.normal_(self.w_down, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D] in bf16/fp16
        residual = x
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * rms).to(x.dtype) * self.norm_weight.to(x.dtype)
        gate = F.linear(normed, self.w_gate.to(x.dtype))
        up = F.linear(normed, self.w_up.to(x.dtype))
        act = F.silu(gate) * up
        out = F.linear(act, self.w_down.to(x.dtype))
        return residual + out


def get_init_inputs():
    return [2048, 5632, 1e-6]


def get_inputs(batch_size: int = 8, seq_len: int = 1024, hidden_size: int = 2048, device: str = "cuda"):
    return [torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.bfloat16)]
