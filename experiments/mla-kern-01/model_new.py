"""Optimized Multi-Head Latent Attention using custom Triton kernels.

Pipeline (identical math to ``reference.Model``, identical ``state_dict``):

  x ──► [fused q_a | kv_a | k_pe down-projection]           (1 GEMM instead of 2)
        └─► Triton: 2x RMSNorm + decoupled RoPE on k_pe     (1 launch, no splits/copies)
  ├─► q_b GEMM  ─► Triton in-place RoPE on the q pe slice
  └─► kv_b GEMM ─► kept as interleaved [B,S,H,(k_nope|v)], never permuted
        └─► Triton fused causal flash-attention (d_qk=192, d_v=128, head-shared k_pe)
            writing straight into [B,S,H,d_v] layout
  └─► o_proj GEMM

The reference materialises a [B, H, S, S] fp32 score tensor (1 GiB at B=4,S=2048) plus
an fp32 softmax over it; the fused kernel keeps all of that in registers/SMEM.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mla_kernels import fused_norm_rope_k, mla_attention


class ModelNew(nn.Module):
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
        # kernel-side tables: flat [max_seq_len, d_rope/2], rounded to the activation
        # dtype exactly like the reference's `.to(x.dtype)` so RoPE matches bit-for-bit.
        self._rope_tables: dict[torch.dtype, tuple[torch.Tensor, ...]] = {}
        self._w_a: torch.Tensor | None = None
        self._w_qb: torch.Tensor | None = None

        try:  # invalidate the fused weight cache whenever parameters are overwritten
            self.register_load_state_dict_post_hook(lambda mod, _inc: mod._reset_cache())
        except AttributeError:  # pragma: no cover - older torch
            pass

    # ------------------------------------------------------------------
    def _reset_cache(self, *_) -> None:
        self._w_a = None
        self._w_qb = None
        self._rope_tables = {}

    def _apply(self, *args, **kwargs):  # dtype/device moves rebuild the caches
        self._reset_cache()
        return super()._apply(*args, **kwargs)

    def _fused_a_weight(self) -> torch.Tensor:
        """[q_lora_rank + kv_lora_rank + d_rope, d_model] = cat(q_a, kv_a_with_mqa)."""
        w = self._w_a
        wq = self.q_a_proj.weight
        if w is None or w.dtype != wq.dtype or w.device != wq.device:
            w = torch.cat([wq, self.kv_a_proj_with_mqa.weight], dim=0).contiguous()
            self._w_a = w
        return w

    def _q_b_weight(self) -> torch.Tensor:
        """q_b_proj.weight with each head's rotary rows de-interleaved (evens, then odds).

        Makes the GEMM emit q_pe in the layout the attention kernel wants, so the
        in-kernel RoPE is a plain rotate-half with no cross-lane shuffle.
        """
        w = self._w_qb
        wq = self.q_b_proj.weight
        if w is None or w.dtype != wq.dtype or w.device != wq.device:
            half = self.qk_rope_head_dim // 2
            dev = wq.device
            head = torch.arange(self.num_heads, device=dev).view(-1, 1) * self.qk_head_dim
            nope = torch.arange(self.qk_nope_head_dim, device=dev).view(1, -1)
            ar = torch.arange(half, device=dev)
            pe = self.qk_nope_head_dim + torch.cat([2 * ar, 2 * ar + 1]).view(1, -1)
            rows = torch.cat([head + nope, head + pe], dim=1).reshape(-1)
            w = wq[rows].contiguous()
            self._w_qb = w
        return w

    def _rope_table(self, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """(cos, sin) half tables for the k_pe kernel, (cos_f, sin_f) rotate-half
        tables for the attention kernel -- all rounded to `dtype` exactly like the
        reference's `.to(x.dtype)` so the rotation matches bit for bit."""
        tbl = self._rope_tables.get(dtype)
        if tbl is None:
            half = self.qk_rope_head_dim // 2
            cos = self.cos_cached.reshape(-1, half).to(dtype).contiguous()
            sin = self.sin_cached.reshape(-1, half).to(dtype).contiguous()
            cos_f = torch.cat([cos, cos], dim=1).contiguous()
            sin_f = torch.cat([-sin, sin], dim=1).contiguous()
            tbl = (cos, sin, cos_f, sin_f)
            self._rope_tables[dtype] = tbl
        return tbl

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        H, dn, dp, dv = self.num_heads, self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        if x.dtype not in (torch.float16, torch.bfloat16) or not x.is_cuda:
            return self._forward_eager(x)

        cos, sin, cos_f, sin_f = self._rope_table(x.dtype)
        xf = x.reshape(-1, self.d_model)

        # fused down-projections: [M, q_lora | kv_lora | d_rope]
        ca = F.linear(xf, self._fused_a_weight())
        q_lat, kv_lat, k_pe = fused_norm_rope_k(
            ca, self.q_a_norm.weight, self.kv_a_norm.weight, cos, sin,
            self.q_lora_rank, self.kv_lora_rank, dp, seqlen, self.q_a_norm.eps,
        )

        q = F.linear(q_lat, self._q_b_weight())       # [M, H * (dn + dp)]
        kv = F.linear(kv_lat, self.kv_b_proj.weight)  # [M, H * (dn + dv)]

        out = mla_attention(
            q.view(bsz, seqlen, H, dn + dp),
            kv.view(bsz, seqlen, H, dn + dv),
            k_pe.view(bsz, seqlen, dp),
            cos_f, sin_f,
            H, dn, dp, dv, self.scale,
        )
        return F.linear(out.view(-1, H * dv), self.o_proj.weight).view(bsz, seqlen, self.d_model)

    # ------------------------------------------------------------------
    def _forward_eager(self, x: torch.Tensor) -> torch.Tensor:
        """Reference-equivalent fallback for cpu / fp32 / unsupported shapes."""
        bsz, seqlen, _ = x.shape
        cos = self.cos_cached[:, :, :seqlen, :].to(x.dtype)
        sin = self.sin_cached[:, :, :seqlen, :].to(x.dtype)

        def rope(t):
            t1, t2 = t[..., ::2], t[..., 1::2]
            return torch.stack((t1 * cos - t2 * sin, t1 * sin + t2 * cos), dim=-1).flatten(-2)

        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
        q = q.view(bsz, seqlen, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q = torch.cat([q_nope, rope(q_pe)], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        c_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_b_proj(self.kv_a_norm(c_kv))
        kv = kv.view(bsz, seqlen, self.num_heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_pe = rope(k_pe.view(bsz, 1, seqlen, self.qk_rope_head_dim))
        k = torch.cat([k_nope, k_pe.expand(bsz, self.num_heads, seqlen, self.qk_rope_head_dim)], dim=-1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.v_head_dim)
        return self.o_proj(out)
