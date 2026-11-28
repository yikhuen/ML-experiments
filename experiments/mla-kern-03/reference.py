"""Reference PyTorch Multi-Head Latent Attention (MLA) with decoupled RoPE."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D_rope], cos/sin: [1, 1, S, D_rope // 2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class Model(nn.Module):
    def __init__(
        self,
        d_model: int = 2048,
        num_heads: int = 16,
        q_lora_rank: int = 512,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)

        self.q_a_proj = nn.Linear(d_model, q_lora_rank, bias=False)
        self.q_a_norm = nn.RMSNorm(q_lora_rank, eps=1e-6)
        self.q_b_proj = nn.Linear(q_lora_rank, num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(d_model, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_a_norm = nn.RMSNorm(kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(kv_lora_rank, num_heads * (qk_nope_head_dim + v_head_dim), bias=False)

        self.o_proj = nn.Linear(num_heads * v_head_dim, d_model, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, qk_rope_head_dim, 2).float() / qk_rope_head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos().view(1, 1, max_seq_len, -1), persistent=False)
        self.register_buffer("sin_cached", freqs.sin().view(1, 1, max_seq_len, -1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        cos = self.cos_cached[:, :, :seqlen, :].to(x.dtype)
        sin = self.sin_cached[:, :, :seqlen, :].to(x.dtype)

        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
        q = q.view(bsz, seqlen, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = apply_rope(q_pe, cos, sin)
        q = torch.cat([q_nope, q_pe], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        c_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_b_proj(self.kv_a_norm(c_kv))
        kv = kv.view(bsz, seqlen, self.num_heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_pe = apply_rope(k_pe.view(bsz, 1, seqlen, self.qk_rope_head_dim), cos, sin)
        k_pe = k_pe.expand(bsz, self.num_heads, seqlen, self.qk_rope_head_dim)
        k = torch.cat([k_nope, k_pe], dim=-1)

        # Explicit reference attention (unfused softmax + matmul)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.v_head_dim)
        return self.o_proj(out)


def get_init_inputs():
    return [2048, 16, 512, 512, 128, 64, 128, 2048]


def get_inputs(batch_size: int = 4, seq_len: int = 2048, d_model: int = 2048, device: str = "cuda"):
    return [torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.bfloat16)]
