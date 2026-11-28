"""Experimental MLA attention kernel variants (pointer vs TMA loads, warp
specialization, tile ordering).  The winner gets folded into mla_kernels.py."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_scratch: dict[int, torch.Tensor] = {}


def _alloc(size: int, align: int, stream):
    buf = _scratch.get(size)
    if buf is None:
        buf = torch.empty(size, device="cuda", dtype=torch.int8)
        _scratch[size] = buf
    return buf


triton.set_allocator(_alloc)


@triton.jit
def _rope_q_tile(Q_row, COSF, SINF, offs_m, mmask, DN: tl.constexpr, DP: tl.constexpr, DT: tl.constexpr):
    o_dp = tl.arange(0, DP)
    pe = Q_row + DN
    x_nat = tl.load(pe + o_dp[None, :], mask=mmask, other=0.0).to(tl.float32)
    x_rot = tl.load(pe + ((o_dp + DP // 2) % DP)[None, :], mask=mmask, other=0.0).to(tl.float32)
    cosf = tl.load(COSF + offs_m[:, None] * DP + o_dp[None, :], mask=mmask, other=0.0).to(tl.float32)
    sinf = tl.load(SINF + offs_m[:, None] * DP + o_dp[None, :], mask=mmask, other=0.0).to(tl.float32)
    return (x_nat * cosf + x_rot * sinf).to(DT)


# ---------------------------------------------------------------------------
# variant A: plain pointer loads, optional warp specialization / tile order
# ---------------------------------------------------------------------------
@triton.jit
def _attn_ptr(
    Q, KV, KPE, O, COSF, SINF, qk_scale,
    stride_qb, stride_qm, stride_qh,
    stride_kb, stride_kn, stride_kh,
    stride_pb, stride_pn,
    stride_ob, stride_om, stride_oh,
    S,
    H: tl.constexpr, DN: tl.constexpr, DP: tl.constexpr, DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    WS: tl.constexpr, M_MAJOR: tl.constexpr,
):
    if M_MAJOR:
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
    else:
        bh = tl.program_id(0)
        start_m = tl.num_programs(1) - 1 - tl.program_id(1)
    b = bh // H
    h = bh % H

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_dn = tl.arange(0, DN)
    o_dp = tl.arange(0, DP)
    o_dv = tl.arange(0, DV)
    mmask = (offs_m < S)[:, None]

    q_row = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm
    q_nope = tl.load(q_row + o_dn[None, :], mask=mmask, other=0.0)
    q_pe = _rope_q_tile(q_row, COSF, SINF, offs_m, mmask, DN, DP, q_nope.dtype)

    k_base = KV + b * stride_kb + h * stride_kh
    p_base = KPE + b * stride_pb

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, DV], dtype=tl.float32)

    n_full = start_m * BLOCK_M
    for start_n in tl.range(0, n_full, BLOCK_N, warp_specialize=WS):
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

    for start_n in range(n_full, (start_m + 1) * BLOCK_M, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        nmask = offs_n < S
        kt = tl.load(k_base + offs_n[None, :] * stride_kn + o_dn[:, None], mask=nmask[None, :], other=0.0)
        qk = tl.dot(q_nope, kt)
        pt = tl.load(p_base + offs_n[None, :] * stride_pn + o_dp[:, None], mask=nmask[None, :], other=0.0)
        qk = tl.dot(q_pe, pt, qk) * qk_scale
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(k_base + offs_n[:, None] * stride_kn + (DN + o_dv)[None, :], mask=nmask[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_row = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om
    tl.store(o_row + o_dv[None, :], acc.to(O.dtype.element_ty), mask=mmask)


# ---------------------------------------------------------------------------
# variant B: Hopper TMA descriptor loads for K/K_pe/V
# ---------------------------------------------------------------------------
@triton.jit
def _attn_tma(
    Q, KV, KPE, O, COSF, SINF, qk_scale,
    stride_qb, stride_qm, stride_qh,
    stride_ob, stride_om, stride_oh,
    S, BS, KVROW,
    H: tl.constexpr, DN: tl.constexpr, DP: tl.constexpr, DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    WS: tl.constexpr, M_MAJOR: tl.constexpr,
):
    if M_MAJOR:
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
    else:
        bh = tl.program_id(0)
        start_m = tl.num_programs(1) - 1 - tl.program_id(1)
    b = bh // H
    h = bh % H

    desc_k = tl.make_tensor_descriptor(KV, shape=[BS, KVROW], strides=[KVROW, 1],
                                       block_shape=[BLOCK_N, DN])
    desc_v = tl.make_tensor_descriptor(KV, shape=[BS, KVROW], strides=[KVROW, 1],
                                       block_shape=[BLOCK_N, DV])
    desc_p = tl.make_tensor_descriptor(KPE, shape=[BS, DP], strides=[DP, 1],
                                       block_shape=[BLOCK_N, DP])

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    o_dn = tl.arange(0, DN)
    o_dv = tl.arange(0, DV)
    mmask = (offs_m < S)[:, None]

    q_row = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm
    q_nope = tl.load(q_row + o_dn[None, :], mask=mmask, other=0.0)
    q_pe = _rope_q_tile(q_row, COSF, SINF, offs_m, mmask, DN, DP, q_nope.dtype)

    row0 = b * S
    col_k = h * (DN + DV)
    col_v = col_k + DN

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, DV], dtype=tl.float32)

    n_full = start_m * BLOCK_M
    for start_n in tl.range(0, n_full, BLOCK_N, warp_specialize=WS):
        k = desc_k.load([row0 + start_n, col_k])
        qk = tl.dot(q_nope, tl.trans(k))
        kp = desc_p.load([row0 + start_n, 0])
        qk = tl.dot(q_pe, tl.trans(kp), qk) * qk_scale
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = desc_v.load([row0 + start_n, col_v])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    for start_n in range(n_full, (start_m + 1) * BLOCK_M, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = desc_k.load([row0 + start_n, col_k])
        qk = tl.dot(q_nope, tl.trans(k))
        kp = desc_p.load([row0 + start_n, 0])
        qk = tl.dot(q_pe, tl.trans(kp), qk) * qk_scale
        qk = tl.where((offs_m[:, None] >= offs_n[None, :]) & (offs_n < S)[None, :],
                      qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = desc_v.load([row0 + start_n, col_v])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_row = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om
    tl.store(o_row + o_dv[None, :], acc.to(O.dtype.element_ty), mask=mmask)


# ---------------------------------------------------------------------------
def run_ptr(q, kv, kpe, cosf, sinf, out, H, dn, dp, dv, scale, bm, bn, ws, m_major, warps, stages):
    b, s = q.shape[0], q.shape[1]
    grid = (triton.cdiv(s, bm), b * H) if m_major else (b * H, triton.cdiv(s, bm))
    return _attn_ptr[grid](
        q, kv, kpe, out, cosf, sinf, scale * 1.4426950408889634,
        q.stride(0), q.stride(1), q.stride(2),
        kv.stride(0), kv.stride(1), kv.stride(2),
        kpe.stride(0), kpe.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        s, H=H, DN=dn, DP=dp, DV=dv, BLOCK_M=bm, BLOCK_N=bn,
        WS=ws, M_MAJOR=m_major, num_warps=warps, num_stages=stages,
    )


def run_tma(q, kv, kpe, cosf, sinf, out, H, dn, dp, dv, scale, bm, bn, ws, m_major, warps, stages):
    b, s = q.shape[0], q.shape[1]
    grid = (triton.cdiv(s, bm), b * H) if m_major else (b * H, triton.cdiv(s, bm))
    return _attn_tma[grid](
        q, kv, kpe, out, cosf, sinf, scale * 1.4426950408889634,
        q.stride(0), q.stride(1), q.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        s, b * s, H * (dn + dv),
        H=H, DN=dn, DP=dp, DV=dv, BLOCK_M=bm, BLOCK_N=bn,
        WS=ws, M_MAJOR=m_major, num_warps=warps, num_stages=stages,
    )
