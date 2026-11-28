"""Triton kernels for DeepSeek-style Multi-Head Latent Attention (MLA).

Three kernels replace the whole eager pipeline except the dense GEMMs:

1. ``fused_norm_rope_k`` : one pass over the fused ``[q_a | kv_a | k_pe]`` down-projection
   output that emits (a) RMSNorm'd q-latent, (b) RMSNorm'd kv-latent and
   (c) RoPE'd shared key-pe, i.e. 2 RMSNorms + 1 RoPE + 3 splits in a single launch.
2. ``rope_q_``            : in-place interleaved RoPE on the pe slice of every q head.
3. ``mla_attention``      : FlashAttention-2 style fused causal attention specialised for
   MLA's ragged head dims (d_qk = 128 nope + 64 rope, d_v = 128).  It reads the
   un-permuted ``[B, S, H, 256]`` kv_b output in place (k_nope and v are interleaved
   column blocks of the same tensor), broadcasts the shared 64-dim key-pe across heads
   without ever materialising it, and scatters the result straight into ``[B, S, H, 128]``
   so o_proj needs no transpose.  Scores never hit HBM.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

LOG2E: tl.constexpr = 1.4426950408889634


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# 1. fused double RMSNorm + shared-key RoPE
# ---------------------------------------------------------------------------
@triton.jit
def _fused_norm_rope_k_kernel(
    CA,  # [M, RQ + RKV + DP] fused down-projection output
    QN,  # [M, RQ]  out: RMSNorm(q latent)
    CN,  # [M, RKV] out: RMSNorm(kv latent)
    KPE,  # [M, DP]  out: RoPE(shared key pe)
    WQ,
    WKV,
    COS,
    SIN,
    stride_ca,
    S,
    EPS: tl.constexpr,
    RQ: tl.constexpr,
    RKV: tl.constexpr,
    DP: tl.constexpr,
):
    m = tl.program_id(0)
    row = CA + m * stride_ca

    # --- RMSNorm over the q-latent -----------------------------------------
    o_q = tl.arange(0, RQ)
    a = tl.load(row + o_q).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a) / RQ + EPS)
    wq = tl.load(WQ + o_q).to(tl.float32)
    tl.store(QN + m * RQ + o_q, (a * inv * wq).to(QN.dtype.element_ty))

    # --- RMSNorm over the kv-latent ----------------------------------------
    o_kv = tl.arange(0, RKV)
    c = tl.load(row + RQ + o_kv).to(tl.float32)
    inv2 = tl.rsqrt(tl.sum(c * c) / RKV + EPS)
    wkv = tl.load(WKV + o_kv).to(tl.float32)
    tl.store(CN + m * RKV + o_kv, (c * inv2 * wkv).to(CN.dtype.element_ty))

    # --- interleaved RoPE on the shared key pe ------------------------------
    hd = tl.arange(0, DP // 2)
    pe = row + RQ + RKV
    x1 = tl.load(pe + 2 * hd).to(tl.float32)
    x2 = tl.load(pe + 2 * hd + 1).to(tl.float32)
    pos = m % S
    cos = tl.load(COS + pos * (DP // 2) + hd).to(tl.float32)
    sin = tl.load(SIN + pos * (DP // 2) + hd).to(tl.float32)
    out = KPE + m * DP
    tl.store(out + 2 * hd, (x1 * cos - x2 * sin).to(KPE.dtype.element_ty))
    tl.store(out + 2 * hd + 1, (x1 * sin + x2 * cos).to(KPE.dtype.element_ty))


def fused_norm_rope_k(ca, w_q, w_kv, cos, sin, r_q, r_kv, d_pe, seqlen, eps=1e-6):
    """ca: [M, r_q + r_kv + d_pe] -> (q_norm [M, r_q], kv_norm [M, r_kv], k_pe [M, d_pe])."""
    m = ca.shape[0]
    qn = torch.empty((m, r_q), device=ca.device, dtype=ca.dtype)
    cn = torch.empty((m, r_kv), device=ca.device, dtype=ca.dtype)
    kpe = torch.empty((m, d_pe), device=ca.device, dtype=ca.dtype)
    _fused_norm_rope_k_kernel[(m,)](
        ca, qn, cn, kpe, w_q, w_kv, cos, sin,
        ca.stride(0), seqlen,
        EPS=eps, RQ=r_q, RKV=r_kv, DP=d_pe,
        num_warps=4,
    )
    return qn, cn, kpe


# ---------------------------------------------------------------------------
# 2. in-place interleaved RoPE on the q pe slice (all heads per program)
# ---------------------------------------------------------------------------
@triton.jit
def _rope_q_kernel(
    Q, COS, SIN,
    stride_qm, S, H,
    HP: tl.constexpr,
    DQK: tl.constexpr,
    DN: tl.constexpr,
    DP: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.arange(0, HP)
    hd = tl.arange(0, DP // 2)
    base = Q + m * stride_qm + h[:, None] * DQK + DN
    p1 = base + 2 * hd[None, :]
    mask = (h < H)[:, None]
    x1 = tl.load(p1, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(p1 + 1, mask=mask, other=0.0).to(tl.float32)
    pos = m % S
    cos = tl.load(COS + pos * (DP // 2) + hd).to(tl.float32)[None, :]
    sin = tl.load(SIN + pos * (DP // 2) + hd).to(tl.float32)[None, :]
    tl.store(p1, (x1 * cos - x2 * sin).to(Q.dtype.element_ty), mask=mask)
    tl.store(p1 + 1, (x1 * sin + x2 * cos).to(Q.dtype.element_ty), mask=mask)


def rope_q_(q, cos, sin, num_heads, d_qk, d_nope, d_pe, seqlen):
    """q: [M, num_heads * d_qk]; rotates q[..., d_nope:] in place."""
    m = q.shape[0]
    _rope_q_kernel[(m,)](
        q, cos, sin, q.stride(0), seqlen, num_heads,
        HP=_next_pow2(num_heads), DQK=d_qk, DN=d_nope, DP=d_pe,
        num_warps=4,
    )
    return q


# ---------------------------------------------------------------------------
# 3. fused causal MLA attention (d_qk = DN + DP, d_v = DV)
# ---------------------------------------------------------------------------
def _attn_configs():
    cfgs = []
    for bm, bn, w, st in [
        (128, 64, 8, 3),
        (128, 64, 8, 2),
        (128, 32, 8, 3),
        (128, 128, 8, 2),
        (64, 64, 4, 3),
        (64, 64, 8, 3),
        (64, 32, 4, 4),
        (256, 64, 8, 2),
    ]:
        cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=st))
    return cfgs


@triton.autotune(configs=_attn_configs(), key=["S", "H", "DN", "DP", "DV"])
@triton.jit
def _mla_attn_kernel(
    Q,  # [B, S, H, DN + DP]
    KV,  # [B, S, H, DN + DV]  (k_nope | v)
    KPE,  # [B, S, DP]          (shared across heads)
    O,  # [B, S, H, DV]
    qk_scale,  # 1/sqrt(d_qk) * log2(e)
    stride_qb, stride_qm, stride_qh,
    stride_kb, stride_kn, stride_kh,
    stride_pb, stride_pn,
    stride_ob, stride_om, stride_oh,
    S,
    H: tl.constexpr,
    DN: tl.constexpr,
    DP: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_dn = tl.arange(0, DN)
    o_dp = tl.arange(0, DP)
    o_dv = tl.arange(0, DV)

    # ---- load the query tile once (strided over the [B, S, H, D] layout) ----
    q_row = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm
    mmask = (offs_m < S)[:, None]
    q_nope = tl.load(q_row + o_dn[None, :], mask=mmask, other=0.0)
    q_pe = tl.load(q_row + (DN + o_dp)[None, :], mask=mmask, other=0.0)

    k_base = KV + b * stride_kb + h * stride_kh
    p_base = KPE + b * stride_pb

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, DV], dtype=tl.float32)

    # ---- fully unmasked key blocks (strictly below the diagonal) -----------
    n_full = start_m * BLOCK_M
    for start_n in range(0, n_full, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kt = tl.load(k_base + offs_n[None, :] * stride_kn + o_dn[:, None])
        qk = tl.dot(q_nope, kt)
        pt = tl.load(p_base + offs_n[None, :] * stride_pn + o_dp[:, None])
        qk = tl.dot(q_pe, pt, qk) * qk_scale

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(k_base + offs_n[:, None] * stride_kn + (DN + o_dv)[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    # ---- diagonal blocks: causal mask (+ seq tail guard) -------------------
    for start_n in range(n_full, (start_m + 1) * BLOCK_M, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        nmask = offs_n < S
        kt = tl.load(k_base + offs_n[None, :] * stride_kn + o_dn[:, None],
                     mask=nmask[None, :], other=0.0)
        qk = tl.dot(q_nope, kt)
        pt = tl.load(p_base + offs_n[None, :] * stride_pn + o_dp[:, None],
                     mask=nmask[None, :], other=0.0)
        qk = tl.dot(q_pe, pt, qk) * qk_scale
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(k_base + offs_n[:, None] * stride_kn + (DN + o_dv)[None, :],
                    mask=nmask[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_row = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om
    tl.store(o_row + o_dv[None, :], acc.to(O.dtype.element_ty), mask=(offs_m < S)[:, None])


def mla_attention(q, kv, k_pe, num_heads, d_nope, d_pe, d_v, scale, out=None):
    """q: [B, S, H, d_nope+d_pe], kv: [B, S, H, d_nope+d_v], k_pe: [B, S, d_pe]."""
    b, s = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty((b, s, num_heads, d_v), device=q.device, dtype=q.dtype)
    grid = lambda meta: (triton.cdiv(s, meta["BLOCK_M"]), b * num_heads)  # noqa: E731
    _mla_attn_kernel[grid](
        q, kv, k_pe, out,
        scale * 1.4426950408889634,
        q.stride(0), q.stride(1), q.stride(2),
        kv.stride(0), kv.stride(1), kv.stride(2),
        k_pe.stride(0), k_pe.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        s,
        H=num_heads, DN=d_nope, DP=d_pe, DV=d_v,
    )
    return out
