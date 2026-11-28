"""Triton kernels for DeepSeek-style Multi-Head Latent Attention (MLA).

Two kernels replace the whole eager pipeline except the dense GEMMs:

1. ``fused_norm_rope_k``: one pass over the fused ``[q_a | kv_a | k_pe]`` down-projection
   output that emits (a) RMSNorm'd q-latent, (b) RMSNorm'd kv-latent and (c) RoPE'd
   shared key-pe -- 2 RMSNorms + 1 RoPE + 3 splits in a single launch.

2. ``mla_attention``: FlashAttention-2 style fused causal attention specialised for MLA's
   ragged head dims (d_qk = 128 nope + 64 rope, d_v = 128).  It
     * applies decoupled RoPE to the query tile *inside* the kernel (no separate pass
       over q at all) using the rotate-half identity,
     * reads the un-permuted ``[B, S, H, 256]`` kv_b output in place (k_nope and v are
       interleaved column blocks of one tensor), so kv is never split or transposed,
     * broadcasts the head-shared 64-dim key-pe without ever materialising it per head,
     * scatters the result straight into ``[B, S, H, d_v]`` so o_proj needs no transpose,
     * walks causal tiles longest-first so the greedy CTA scheduler stays balanced.
   Scores never touch HBM.

RoPE layout trick: the reference interleaves rotary pairs (``x[::2]``/``x[1::2]``).  A dot
product is invariant to a shared permutation of its contraction dim, so both q_pe and
k_pe are kept de-interleaved (all "even" lanes, then all "odd" lanes).  For k_pe that is
free (kernel 1 chooses where to write); for q_pe it is free as well, by permuting the
rows of ``q_b_proj.weight`` once.  RoPE then becomes the branch-free
``x * cos_f + rotate_half(x) * sin_f`` with ``rotate_half`` expressed as a second,
still fully coalesced, load of the same q tile.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# 1. fused double RMSNorm + shared-key RoPE (de-interleaved output)
# ---------------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({"ROWS": r}, num_warps=w, num_stages=s)
        for r, w, s in [
            (1, 4, 1), (1, 2, 1), (1, 8, 1),
            (2, 4, 1), (2, 8, 1),
            (4, 4, 1), (4, 8, 1), (4, 16, 1),
            (8, 8, 1), (8, 16, 1),
        ]
    ],
    key=["M", "RQ", "RKV", "DP"],
)
@triton.jit
def _fused_norm_rope_k_kernel(
    CA,  # [M, RQ + RKV + DP] fused down-projection output
    QN,  # [M, RQ]  out: RMSNorm(q latent)
    CN,  # [M, RKV] out: RMSNorm(kv latent)
    KPE,  # [M, DP]  out: RoPE(shared key pe), de-interleaved
    WQ, WKV, COS, SIN,
    stride_ca, M, S,
    EPS: tl.constexpr,
    RQ: tl.constexpr,
    RKV: tl.constexpr,
    DP: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = (rows < M)[:, None]
    base = CA + rows[:, None] * stride_ca

    # --- RMSNorm over the q-latent -----------------------------------------
    o_q = tl.arange(0, RQ)[None, :]
    a = tl.load(base + o_q, mask=rmask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, 1) / RQ + EPS)[:, None]
    wq = tl.load(WQ + o_q).to(tl.float32)
    tl.store(QN + rows[:, None] * RQ + o_q, (a * inv * wq).to(QN.dtype.element_ty), mask=rmask)

    # --- RMSNorm over the kv-latent ----------------------------------------
    o_kv = tl.arange(0, RKV)[None, :]
    c = tl.load(base + RQ + o_kv, mask=rmask, other=0.0).to(tl.float32)
    inv2 = tl.rsqrt(tl.sum(c * c, 1) / RKV + EPS)[:, None]
    wkv = tl.load(WKV + o_kv).to(tl.float32)
    tl.store(CN + rows[:, None] * RKV + o_kv, (c * inv2 * wkv).to(CN.dtype.element_ty), mask=rmask)

    # --- interleaved RoPE on the shared key pe, stored de-interleaved -------
    hd = tl.arange(0, DP // 2)[None, :]
    pe = base + (RQ + RKV)
    x1 = tl.load(pe + 2 * hd, mask=rmask, other=0.0).to(tl.float32)
    x2 = tl.load(pe + 2 * hd + 1, mask=rmask, other=0.0).to(tl.float32)
    pos = (rows % S)[:, None]
    cos = tl.load(COS + pos * (DP // 2) + hd, mask=rmask, other=0.0).to(tl.float32)
    sin = tl.load(SIN + pos * (DP // 2) + hd, mask=rmask, other=0.0).to(tl.float32)
    out = KPE + rows[:, None] * DP
    tl.store(out + hd, (x1 * cos - x2 * sin).to(KPE.dtype.element_ty), mask=rmask)
    tl.store(out + DP // 2 + hd, (x1 * sin + x2 * cos).to(KPE.dtype.element_ty), mask=rmask)


def fused_norm_rope_k(ca, w_q, w_kv, cos, sin, r_q, r_kv, d_pe, seqlen, eps=1e-6):
    """ca: [M, r_q + r_kv + d_pe] -> (q_norm [M, r_q], kv_norm [M, r_kv], k_pe [M, d_pe])."""
    m = ca.shape[0]
    qn = torch.empty((m, r_q), device=ca.device, dtype=ca.dtype)
    cn = torch.empty((m, r_kv), device=ca.device, dtype=ca.dtype)
    kpe = torch.empty((m, d_pe), device=ca.device, dtype=ca.dtype)
    grid = lambda meta: (triton.cdiv(m, meta["ROWS"]),)  # noqa: E731
    _fused_norm_rope_k_kernel[grid](
        ca, qn, cn, kpe, w_q, w_kv, cos, sin,
        ca.stride(0), m, seqlen,
        EPS=eps, RQ=r_q, RKV=r_kv, DP=d_pe,
    )
    return qn, cn, kpe


# ---------------------------------------------------------------------------
# 2. fused causal MLA attention with in-kernel query RoPE
# ---------------------------------------------------------------------------
def _attn_configs():
    out = []
    for bm, bn, w, st in [
        (128, 64, 8, 3),
        (128, 64, 8, 4),
        (128, 64, 8, 2),
        (128, 128, 8, 2),
        (128, 128, 8, 3),
        (128, 32, 8, 3),
        (128, 32, 4, 4),
        (64, 64, 4, 3),
        (64, 64, 4, 4),
        (64, 64, 8, 3),
        (64, 32, 4, 4),
        (256, 64, 8, 2),
        (256, 128, 8, 2),
    ]:
        out.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=st))
    return out


@triton.autotune(configs=_attn_configs(), key=["S", "H", "DN", "DP", "DV"])
@triton.jit
def _mla_attn_kernel(
    Q,  # [B, S, H, DN + DP]  (pe block de-interleaved, pre-RoPE)
    KV,  # [B, S, H, DN + DV]  (k_nope | v)
    KPE,  # [B, S, DP]          head-shared, post-RoPE, de-interleaved
    O,  # [B, S, H, DV]
    COSF, SINF,  # [S, DP] rotate-half RoPE tables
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
    bh = tl.program_id(0)
    # longest-first: the greedy CTA scheduler sees the heavy causal tiles up front
    start_m = tl.num_programs(1) - 1 - tl.program_id(1)
    b = bh // H
    h = bh % H

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_dn = tl.arange(0, DN)
    o_dp = tl.arange(0, DP)
    o_dv = tl.arange(0, DV)
    mmask = (offs_m < S)[:, None]

    # ---- query tile: load once, RoPE the pe block in registers -------------
    q_row = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm
    q_nope = tl.load(q_row + o_dn[None, :], mask=mmask, other=0.0)
    pe_ptr = q_row + DN
    x_nat = tl.load(pe_ptr + o_dp[None, :], mask=mmask, other=0.0).to(tl.float32)
    # rotate_half: second coalesced read of the same 64 lanes, halves swapped
    x_rot = tl.load(pe_ptr + ((o_dp + DP // 2) % DP)[None, :], mask=mmask, other=0.0).to(tl.float32)
    cosf = tl.load(COSF + offs_m[:, None] * DP + o_dp[None, :], mask=mmask, other=0.0).to(tl.float32)
    sinf = tl.load(SINF + offs_m[:, None] * DP + o_dp[None, :], mask=mmask, other=0.0).to(tl.float32)
    q_pe = (x_nat * cosf + x_rot * sinf).to(q_nope.dtype)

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
    tl.store(o_row + o_dv[None, :], acc.to(O.dtype.element_ty), mask=mmask)


def mla_attention(q, kv, k_pe, cos_f, sin_f, num_heads, d_nope, d_pe, d_v, scale, out=None):
    """q: [B,S,H,d_nope+d_pe] (pe de-interleaved, pre-RoPE), kv: [B,S,H,d_nope+d_v],
    k_pe: [B,S,d_pe] (post-RoPE, de-interleaved)."""
    b, s = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty((b, s, num_heads, d_v), device=q.device, dtype=q.dtype)
    grid = lambda meta: (b * num_heads, triton.cdiv(s, meta["BLOCK_M"]))  # noqa: E731
    _mla_attn_kernel[grid](
        q, kv, k_pe, out, cos_f, sin_f,
        scale * 1.4426950408889634,
        q.stride(0), q.stride(1), q.stride(2),
        kv.stride(0), kv.stride(1), kv.stride(2),
        k_pe.stride(0), k_pe.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        s,
        H=num_heads, DN=d_nope, DP=d_pe, DV=d_v,
    )
    return out
