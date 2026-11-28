"""Reference PyTorch Top-2 Sparse Mixture-of-Experts forward pass."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1024,
        intermediate_size: int = 2048,
        num_experts: int = 8,
        top_k: int = 2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k

        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_experts, intermediate_size * 2, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, D] bf16
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)
        logits = self.router(x_flat.float())
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1).to(x.dtype)

        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            for k in range(self.top_k):
                mask = topk_idx[:, k] == e
                if not mask.any():
                    continue
                x_e = x_flat[mask]
                h = F.linear(x_e, self.w1[e].to(x.dtype))
                gate, up = h.chunk(2, dim=-1)
                act = F.silu(gate) * up
                y_e = F.linear(act, self.w2[e].to(x.dtype))
                out[mask] += y_e * topk_weights[mask, k : k + 1]
        return out.reshape(orig_shape)


def get_init_inputs():
    return [1024, 2048, 8, 2]


def get_inputs(num_tokens: int = 4096, hidden_size: int = 1024, device: str = "cuda"):
    return [torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)]
