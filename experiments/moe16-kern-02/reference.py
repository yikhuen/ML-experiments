"""Reference PyTorch Fine-Grained Top-4 Sparse MoE + Shared Expert (DeepSeek-V3 style)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        moe_intermediate_size: int = 1408,
        shared_intermediate_size: int = 2816,
        num_experts: int = 16,
        top_k: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k

        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_experts, moe_intermediate_size * 2, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, moe_intermediate_size))

        self.shared_w1 = nn.Parameter(torch.empty(shared_intermediate_size * 2, hidden_size))
        self.shared_w2 = nn.Parameter(torch.empty(hidden_size, shared_intermediate_size))

        for p in (self.w1, self.w2, self.shared_w1, self.shared_w2):
            nn.init.normal_(p, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)

        # Shared expert
        sh = F.linear(x_flat, self.shared_w1.to(x.dtype))
        s_gate, s_up = sh.chunk(2, dim=-1)
        shared_out = F.linear(F.silu(s_gate) * s_up, self.shared_w2.to(x.dtype))

        # Sigmoid routing with top-k normalization (DeepSeek-V3 style)
        scores = torch.sigmoid(self.router(x_flat.float()))
        topk_vals, topk_idx = torch.topk(scores, self.top_k, dim=-1)
        topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

        routed_out = torch.zeros_like(x_flat)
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
                routed_out[mask] += y_e * topk_weights[mask, k : k + 1]

        return (routed_out + shared_out).reshape(orig_shape)


def get_init_inputs():
    return [2048, 1408, 2816, 16, 4]


def get_inputs(num_tokens: int = 8192, hidden_size: int = 2048, device: str = "cuda"):
    return [torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)]
