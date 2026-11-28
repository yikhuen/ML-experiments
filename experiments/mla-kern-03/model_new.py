"""Optimized Multi-Head Latent Attention (MLA) with fused Triton kernels.

Design notes
------------
The reference implementation materializes a ``[B, H, S, S]`` fp32 score tensor
(1 GB at B=4, S=2048, H=16), runs the QK matmul in fp32, and builds an
explicit ``[B, H, S, 192]`` key tensor via ``cat`` + 16x ``expand``.

``ModelNew`` keeps the exact same parameters/state_dict but restructures the
computation around three custom kernels plus four cuBLAS GEMMs:

1. ``q_a_proj`` and ``kv_a_proj_with_mqa`` both read ``x``, so their weights are
   concatenated into a single ``[1088, 2048]`` GEMM (one pass over ``x``).
2. ``_fused_norm_rope`` does, in one pass over that output: the q-side RMSNorm,
   the kv-side RMSNorm, and the decoupled RoPE on ``k_pe``.  ``k_pe`` is stored
   *de-interleaved* (``[even_half | odd_half]``) which removes the
   stack/flatten shuffle -- a dot product is invariant to a shared permutation
   of its contraction axis, and the query side uses the same layout.
3. ``_mla_attn_fwd`` is a FlashAttention-2 style kernel specialized for the
   non-power-of-two ``d_qk = 128 (nope) + 64 (rope)`` / ``d_v = 128`` shape.
   It reads ``k_nope`` and ``v`` directly out of the ``kv_b_proj`` output
   (``[B, S, H, 256]``) and the head-shared ``k_pe`` (``[B, S, 64]``), so no
   key tensor is ever materialized, nothing is concatenated or expanded, and
   no ``[B, H, S, S]`` scores hit HBM.  The query RoPE is folded into the
   kernel prologue (q is resident in registers anyway), and the score is
   accumulated as three tensor-core dots (128 + 32 + 32) into one fp32 tile.

Numerics are kept bit-faithful to the reference where it is free to do so: the
RoPE rounds its intermediate products to bf16 exactly like the bf16 reference
arithmetic, and the attention probabilities are rounded to bf16 before the PV
dot, matching the reference's ``softmax(...).to(bf16) @ v``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU / no-triton fallback
    _HAS_TRITON = False


_LOG2E = 1.4426950408889634

if _HAS_TRITON:

    @triton.jit
    def _rope_pair(x1, x2, c, s):
        """Decoupled-RoPE rotation, rounding intermediates to bf16.

        Mirrors the reference ``apply_rope`` executed in bf16: every product and
        every sum is rounded to bfloat16, so the result matches bit-for-bit.
        """
        o1 = (x1 * c).to(tl.bfloat16).to(tl.float32) - (x2 * s).to(tl.bfloat16).to(tl.float32)
        o2 = (x1 * s).to(tl.bfloat16).to(tl.float32) + (x2 * c).to(tl.bfloat16).to(tl.float32)
        return o1.to(tl.bfloat16), o2.to(tl.bfloat16)

    @triton.jit
    def _fused_norm_rope(
        AB,  # [M, OFF_PE + D_ROPE] fused q_a/kv_a projection output
        WQ,  # [R_Q]   q_a_norm weight
        WKV,  # [R_KV]  kv_a_norm weight
        COS,  # [max_seq, D_ROPE // 2]
        SIN,  # [max_seq, D_ROPE // 2]
        QN,  # [M, R_Q]      out: normalized q latent
        CKV,  # [M, R_KV]     out: normalized kv latent
        KPE,  # [M, D_ROPE]   out: de-interleaved roped k_pe
        ab_s,
        qn_s,
        ckv_s,
        kpe_s,
        cos_s,
        n_rows,
        seqlen,
        eps,
        R_Q: tl.constexpr,
        R_KV: tl.constexpr,
        OFF_KV: tl.constexpr,
        OFF_PE: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        D_HALF: tl.constexpr,
        EVEN_ROWS: tl.constexpr,
    ):
        # A tile of rows per program: a single 512-wide row per program leaves
        # this bandwidth-bound kernel launch/reduction limited at ~1 TB/s.
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        if EVEN_ROWS:
            rmask = tl.full([BLOCK_ROWS], 1, tl.int1)
        else:
            rmask = rows < n_rows
        ab_row = AB + rows[:, None] * ab_s

        # ---- q-side RMSNorm -------------------------------------------------
        oq = tl.arange(0, BLOCK_Q)
        mq = rmask[:, None] & (oq < R_Q)[None, :]
        xq = tl.load(ab_row + oq[None, :], mask=mq, other=0.0).to(tl.float32)
        wq = tl.load(WQ + oq, mask=oq < R_Q, other=0.0).to(tl.float32)
        rq = tl.rsqrt(tl.sum(xq * xq, 1) / R_Q + eps)
        tl.store(
            QN + rows[:, None] * qn_s + oq[None, :],
            (xq * rq[:, None] * wq[None, :]).to(tl.bfloat16),
            mask=mq,
        )

        # ---- kv-side RMSNorm ------------------------------------------------
        ok = tl.arange(0, BLOCK_KV)
        mk = rmask[:, None] & (ok < R_KV)[None, :]
        xk = tl.load(ab_row + (OFF_KV + ok)[None, :], mask=mk, other=0.0).to(tl.float32)
        wk = tl.load(WKV + ok, mask=ok < R_KV, other=0.0).to(tl.float32)
        rk = tl.rsqrt(tl.sum(xk * xk, 1) / R_KV + eps)
        tl.store(
            CKV + rows[:, None] * ckv_s + ok[None, :],
            (xk * rk[:, None] * wk[None, :]).to(tl.bfloat16),
            mask=mk,
        )

        # ---- decoupled RoPE on the shared k_pe ------------------------------
        oh = tl.arange(0, D_HALF)
        pos = rows % seqlen
        pe = ab_row + OFF_PE
        x1 = tl.load(pe + (2 * oh)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(pe + (2 * oh + 1)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        c = tl.load(COS + pos[:, None] * cos_s + oh[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        s = tl.load(SIN + pos[:, None] * cos_s + oh[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        o1, o2 = _rope_pair(x1, x2, c, s)
        kp = KPE + rows[:, None] * kpe_s
        tl.store(kp + oh[None, :], o1, mask=rmask[:, None])
        tl.store(kp + (D_HALF + oh)[None, :], o2, mask=rmask[:, None])

    @triton.jit
    def _attn_inner(
        acc,
        l_i,
        m_i,
        qn,
        q_pe,
        KVP,
        KPP,
        kv_s,
        kpe_s,
        offs_m,
        offs_n0,
        offs_dn,
        offs_dr,
        offs_dv,
        qk_scale,
        lo,
        hi,
        seqlen,
        MASKED: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_HALF: tl.constexpr,
        D_V: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        # Hopper warp specialization splits the loop into producer (TMA/cp.async)
        # and consumer (wgmma + softmax) warp groups, which is what lets the
        # MMA pipeline stay fed at only 1 CTA/SM.
        for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=WARP_SPEC):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + offs_n0

            # K tiles are loaded [head_dim, BLOCK_N] so the contiguous axis
            # (head_dim, stride 1) is the fastest varying one -> coalesced, and
            # already in the layout tl.dot wants for operand B.
            if EVEN_N:
                kn = tl.load(KVP + offs_dn[:, None] + offs_n[None, :] * kv_s)
                kp = tl.load(KPP + offs_dr[:, None] + offs_n[None, :] * kpe_s)
            else:
                nm = offs_n < seqlen
                kn = tl.load(
                    KVP + offs_dn[:, None] + offs_n[None, :] * kv_s,
                    mask=nm[None, :],
                    other=0.0,
                )
                kp = tl.load(
                    KPP + offs_dr[:, None] + offs_n[None, :] * kpe_s,
                    mask=nm[None, :],
                    other=0.0,
                )

            # d_qk = 192 as one 128-wide (nope) and one 64-wide (rope) dot,
            # both accumulated into a single fp32 score tile.
            qk = tl.dot(qn, kn)
            qk = tl.dot(q_pe, kp, qk)
            qk = qk * qk_scale

            if MASKED:
                qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e38)
            if not EVEN_N:
                qk = tl.where(offs_n[None, :] < seqlen, qk, -1.0e38)

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.exp2(qk - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            if EVEN_N:
                v = tl.load(KVP + offs_n[:, None] * kv_s + (D_NOPE + offs_dv)[None, :])
            else:
                v = tl.load(
                    KVP + offs_n[:, None] * kv_s + (D_NOPE + offs_dv)[None, :],
                    mask=(offs_n < seqlen)[:, None],
                    other=0.0,
                )
            # Rounding p to bf16 before the PV dot matches the reference's
            # softmax(...).to(bf16) @ v.
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
            m_i = m_new
        return acc, l_i, m_i

    @triton.jit
    def _mla_attn_fwd(
        Q,  # [B, S, H, D_NOPE + 2 * D_HALF]  (rope half still un-rotated)
        KV,  # [B, S, H, D_NOPE + D_V]        (k_nope | v)
        KPE,  # [B, S, 2 * D_HALF]             (de-interleaved roped k_pe)
        COS,
        SIN,
        O,  # [B, S, H, D_V]
        q_b,
        q_s,
        q_h,
        kv_b,
        kv_s,
        kv_h,
        kpe_b,
        kpe_s,
        o_b,
        o_s,
        o_h,
        cos_s,
        seqlen,
        qk_scale,
        H: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_HALF: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        WARP_SPEC: tl.constexpr,
    ):
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n0 = tl.arange(0, BLOCK_N)
        offs_dn = tl.arange(0, D_NOPE)
        offs_dr = tl.arange(0, 2 * D_HALF)
        offs_dv = tl.arange(0, D_V)

        # ---- load q and fold the query RoPE into the prologue ---------------
        # The rope half arrives from the GEMM interleaved as [x1_0, x2_0, ...].
        # k_pe is stored half-split ([even | odd] rotated halves), so q_pe must
        # match; the de-interleave is pure index arithmetic, so one gather load
        # materializes the half-split tile and a second one materializes the
        # half-swapped tile. That turns the rotation into
        #     q_pe = x * cos_dup + swap(x) * (sin_dup * sign)
        # over a full 64-wide tile -> a single tensor-core dot per K block
        # instead of two 32-wide ones. q is loaded once per program, so the
        # strided gather costs nothing in the steady state.
        in_lo = offs_dr < D_HALF
        half = tl.where(in_lo, offs_dr, offs_dr - D_HALF)
        off_r = D_NOPE + tl.where(in_lo, 2 * half, 2 * half + 1)
        off_s = D_NOPE + tl.where(in_lo, 2 * half + 1, 2 * half)
        sgn = tl.where(in_lo, -1.0, 1.0)

        qp = Q + b * q_b + h * q_h + offs_m[:, None] * q_s
        cp = offs_m[:, None] * cos_s + half[None, :]
        if EVEN_M:
            qn = tl.load(qp + offs_dn[None, :])
            xr = tl.load(qp + off_r[None, :]).to(tl.float32)
            xs = tl.load(qp + off_s[None, :]).to(tl.float32)
            c = tl.load(COS + cp).to(tl.float32)
            s = tl.load(SIN + cp).to(tl.float32)
        else:
            mm = offs_m[:, None] < seqlen
            qn = tl.load(qp + offs_dn[None, :], mask=mm, other=0.0)
            xr = tl.load(qp + off_r[None, :], mask=mm, other=0.0).to(tl.float32)
            xs = tl.load(qp + off_s[None, :], mask=mm, other=0.0).to(tl.float32)
            c = tl.load(COS + cp, mask=mm, other=0.0).to(tl.float32)
            s = tl.load(SIN + cp, mask=mm, other=0.0).to(tl.float32)
        q_pe = (
            (xr * c).to(tl.bfloat16).to(tl.float32)
            + (xs * (s * sgn[None, :])).to(tl.bfloat16).to(tl.float32)
        ).to(tl.bfloat16)

        m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D_V], tl.float32)

        KVP = KV + b * kv_b + h * kv_h
        KPP = KPE + b * kpe_b

        # Phase 1: fully-visible key blocks (no causal mask, no bounds check).
        acc, l_i, m_i = _attn_inner(
            acc, l_i, m_i, qn, q_pe, KVP, KPP, kv_s, kpe_s,
            offs_m, offs_n0, offs_dn, offs_dr, offs_dv, qk_scale,
            0, start_m * BLOCK_M, seqlen,
            MASKED=False, EVEN_N=True, BLOCK_N=BLOCK_N,
            D_NOPE=D_NOPE, D_HALF=D_HALF, D_V=D_V, WARP_SPEC=WARP_SPEC,
        )
        # Phase 2: the diagonal band.
        acc, l_i, m_i = _attn_inner(
            acc, l_i, m_i, qn, q_pe, KVP, KPP, kv_s, kpe_s,
            offs_m, offs_n0, offs_dn, offs_dr, offs_dv, qk_scale,
            start_m * BLOCK_M, tl.minimum((start_m + 1) * BLOCK_M, seqlen), seqlen,
            MASKED=True, EVEN_N=EVEN_N, BLOCK_N=BLOCK_N,
            D_NOPE=D_NOPE, D_HALF=D_HALF, D_V=D_V, WARP_SPEC=False,
        )

        acc = acc / l_i[:, None]
        op = O + b * o_b + h * o_h + offs_m[:, None] * o_s
        if EVEN_M:
            tl.store(op + offs_dv[None, :], acc.to(tl.bfloat16))
        else:
            tl.store(op + offs_dv[None, :], acc.to(tl.bfloat16), mask=offs_m[:, None] < seqlen)


# Tuned on H100 SXM (see tune.py).
_ATTN_CFG = {"BLOCK_M": 128, "BLOCK_N": 64, "WARP_SPEC": True, "num_warps": 8, "num_stages": 3}
_NORM_CFG = {"BLOCK_ROWS": 4, "num_warps": 4, "num_stages": 2}


def _launch_norm_rope(ab, w_q, w_kv, cos, sin, q_lat, kv_lat, k_pe, seqlen, eps, cfg=_NORM_CFG):
    """Dual RMSNorm + de-interleaved k_pe RoPE over the fused down-projection."""
    cfg = dict(cfg)
    block_rows = cfg.pop("BLOCK_ROWS")
    m, r_q = q_lat.shape
    r_kv = kv_lat.shape[1]
    _fused_norm_rope[(triton.cdiv(m, block_rows),)](
        ab, w_q, w_kv, cos, sin, q_lat, kv_lat, k_pe,
        ab.stride(0), q_lat.stride(0), kv_lat.stride(0), k_pe.stride(-2), cos.stride(0),
        m, seqlen, eps,
        R_Q=r_q, R_KV=r_kv, OFF_KV=r_q, OFF_PE=r_q + r_kv,
        BLOCK_Q=triton.next_power_of_2(r_q),
        BLOCK_KV=triton.next_power_of_2(r_kv),
        BLOCK_ROWS=block_rows,
        D_HALF=k_pe.shape[-1] // 2,
        EVEN_ROWS=(m % block_rows == 0),
        **cfg,
    )


def _launch_attn(q, kv, k_pe, cos, sin, out, qk_scale, cfg=_ATTN_CFG):
    """Causal flash attention over (k_nope | v) and the head-shared k_pe."""
    cfg = dict(cfg)
    block_m = cfg.pop("BLOCK_M")
    block_n = cfg.pop("BLOCK_N")
    warp_spec = cfg.pop("WARP_SPEC")
    bsz, seqlen, heads, d_v = out.shape
    d_nope = kv.shape[-1] - d_v
    _mla_attn_fwd[(triton.cdiv(seqlen, block_m), bsz * heads)](
        q, kv, k_pe, cos, sin, out,
        q.stride(0), q.stride(1), q.stride(2),
        kv.stride(0), kv.stride(1), kv.stride(2),
        k_pe.stride(0), k_pe.stride(-2),
        out.stride(0), out.stride(1), out.stride(2),
        cos.stride(0), seqlen, qk_scale,
        H=heads, D_NOPE=d_nope, D_HALF=k_pe.shape[-1] // 2, D_V=d_v,
        BLOCK_M=block_m, BLOCK_N=block_n,
        EVEN_M=(seqlen % block_m == 0), EVEN_N=(seqlen % block_n == 0),
        WARP_SPEC=warp_spec,
        **cfg,
    )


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

        self._wa_fused: torch.Tensor | None = None
        self._wa_key: tuple | None = None

    # ------------------------------------------------------------------
    # q_a_proj and kv_a_proj_with_mqa both consume x, so they are served by a
    # single [q_lora_rank + kv_lora_rank + qk_rope_head_dim, d_model] GEMM.
    # The concatenation is cached and invalidated via the weights' version
    # counters (load_state_dict / in-place writes bump them).
    # ------------------------------------------------------------------
    def _fused_a_weight(self) -> torch.Tensor:
        wq = self.q_a_proj.weight
        wkv = self.kv_a_proj_with_mqa.weight
        key = (wq.data_ptr(), wkv.data_ptr(), wq._version, wkv._version, wq.dtype, wq.device)
        if self._wa_key != key:
            self._wa_fused = torch.cat([wq, wkv], dim=0).contiguous()
            self._wa_key = key
        return self._wa_fused

    def _rope_tables(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self.cos_cached, self.sin_cached
        if cos.dtype != dtype:
            cos, sin = cos.to(dtype), sin.to(dtype)
        half = self.qk_rope_head_dim // 2
        return cos.view(-1, half), sin.view(-1, half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (_HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
            return self._torch_forward(x)

        bsz, seqlen, _ = x.shape
        H = self.num_heads
        d_nope, d_rope, d_v = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        r_q, r_kv = self.q_lora_rank, self.kv_lora_rank
        m = bsz * seqlen

        cos, sin = self._rope_tables(x.dtype)
        x2 = x.reshape(m, self.d_model)

        # --- fused down-projection: [m, r_q + r_kv + d_rope] -----------------
        ab = F.linear(x2, self._fused_a_weight())

        # --- fused dual RMSNorm + k_pe RoPE ----------------------------------
        q_lat = torch.empty((m, r_q), device=x.device, dtype=x.dtype)
        kv_lat = torch.empty((m, r_kv), device=x.device, dtype=x.dtype)
        k_pe = torch.empty((bsz, seqlen, d_rope), device=x.device, dtype=x.dtype)
        _launch_norm_rope(
            ab, self.q_a_norm.weight, self.kv_a_norm.weight, cos, sin,
            q_lat, kv_lat, k_pe, seqlen, self.q_a_norm.eps,
        )

        # --- up-projections (cuBLAS); nothing is concatenated or expanded ----
        q = F.linear(q_lat, self.q_b_proj.weight).view(bsz, seqlen, H, self.qk_head_dim)
        kv = F.linear(kv_lat, self.kv_b_proj.weight).view(bsz, seqlen, H, d_nope + d_v)

        # --- fused q-RoPE + causal flash attention ---------------------------
        out = torch.empty((bsz, seqlen, H, d_v), device=x.device, dtype=x.dtype)
        _launch_attn(q, kv, k_pe, cos, sin, out, self.scale * _LOG2E)

        return F.linear(out.view(m, H * d_v), self.o_proj.weight).view(bsz, seqlen, self.d_model)

    # ------------------------------------------------------------------
    def _torch_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Portable fallback (no Triton / non-CUDA / fp32)."""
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
