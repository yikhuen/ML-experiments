"""v3: v2 plus latency-oriented rewrites.

* ``exp2`` with log2-scaled cumulative decay (saves a multiply on every C x C tile).
* K is transposed once per chunk and reused as the B operand of ``Q K^T`` and the
  A operand of ``K_d^T U``, halving layout-conversion traffic.
* The loop-carried state update is issued immediately after U so the output matmuls
  (which are off the loop-carried critical path) can overlap the next iteration.
* The triangular inverse supports NB == C, i.e. a pure-matmul exact inverse with no
  sequential forward-substitution steps at all.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _tri_inv(mat, rc, C: tl.constexpr, NB: tl.constexpr, NLEV: tl.constexpr, dt: tl.constexpr):
    """Exact inverse of unit lower triangular (I + M) given ``mat = -M`` (fp32).

    Phase 1 forward-substitutes the NB diagonal sub-blocks of size SB = C/NB at once
    (disjoint column support => one reduction advances every sub-block).  SB == 1 is
    the degenerate case where each block is the scalar 1, so phase 1 vanishes.
    Phase 2 merges pairs of sub-blocks with the exact identity

        [[X1, 0], [0, X2]] -> [[X1, 0], [-X2 M21 X1, X2]]  ==  X + X (-M_off) X

    applied log2(NB) times, or (NLEV == 0) via the terminating Neumann series of the
    nilpotent coupling Z = X (-M_off), which satisfies Z^NB = 0.
    """
    SB: tl.constexpr = C // NB
    eye = (rc[:, None] == rc[None, :]).to(tl.float32)
    if SB == 1:
        x = eye
    else:
        sub = rc // SB
        same = sub[:, None] == sub[None, :]
        blk = tl.where(same, mat, 0.0)
        lo = rc % SB
        for i in range(1, SB):
            ri = tl.sum(tl.where((lo == i)[:, None], blk, 0.0), 0)
            ri = ri + tl.sum(ri[:, None] * blk, 0) * (lo < i)
            blk = tl.where(same, tl.where((lo == i)[:, None], ri, blk), 0.0)
        x = blk + eye

    if NB == 1:
        return x
    if NLEV > 0:
        for lvl in tl.static_range(0, NLEV):
            s = SB * (2 ** lvl)
            bi = rc // s
            sel = (bi[:, None] == bi[None, :] + 1) & ((bi % 2 == 1)[:, None])
            moff = tl.where(sel, mat, 0.0)
            x = x + tl.dot(tl.dot(x.to(dt), moff.to(dt)).to(dt), x.to(dt))
        return x
    sub = rc // SB
    offd = tl.where(sub[:, None] > sub[None, :], mat, 0.0)
    z = tl.dot(x.to(dt), offd.to(dt))
    acc = eye + z
    zp = z
    for _ in range(2, NB):
        zp = tl.dot(zp.to(dt), z.to(dt))
        acc = acc + zp
    return tl.dot(acc.to(dt), x.to(dt))


@triton.jit
def _wy_inverse(
    k_ptr, g_ptr, b_ptr, x_ptr, a_ptr,
    T, NC,
    D: tl.constexpr, C: tl.constexpr, NB: tl.constexpr, NLEV: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_bh = tl.program_id(1)
    rc = tl.arange(0, C)
    rd = tl.arange(0, D)
    off = i_c * C + rc
    m = off < T
    goff = i_bh * T + off

    g = tl.load(g_ptr + goff, mask=m, other=0.0)
    beta = tl.load(b_ptr + goff, mask=m, other=0.0)
    a = tl.cumsum(g * LOG2E, 0)                       # log2-domain cumulative decay
    tl.store(a_ptr + goff, a, mask=m)

    bk = tl.load(k_ptr + i_bh * T * D + off[:, None] * D + rd[None, :], mask=m[:, None], other=0.0)
    dt = k_ptr.dtype.element_ty

    gm = tl.dot(bk, tl.trans(bk))
    dec = tl.exp2(a[:, None] - a[None, :])
    mat = tl.where(rc[:, None] > rc[None, :], -gm * dec * beta[:, None], 0.0)

    xmat = _tri_inv(mat, rc, C, NB, NLEV, dt) * beta[None, :]
    tl.store(x_ptr + i_bh * NC * C * C + i_c * C * C + rc[:, None] * C + rc[None, :],
             xmat.to(x_ptr.dtype.element_ty))


@triton.jit
def _scan_output(
    q_ptr, k_ptr, v_ptr, x_ptr, a_ptr, o_ptr,
    T, NC,
    D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    rc = tl.arange(0, C)
    rd = tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    dt = k_ptr.dtype.element_ty

    sk = tl.zeros([D, BV], dtype=tl.float32)
    xbase = i_bh * NC * C * C + rc[:, None] * C + rc[None, :]
    tri = rc[:, None] >= rc[None, :]

    for n in range(NC):
        off = n * C + rc
        m = off < T
        mm = m[:, None]
        xo = i_bh * T * D + off[:, None] * D

        a = tl.load(a_ptr + i_bh * T + off, mask=m, other=0.0)
        xb = tl.load(x_ptr + xbase + n * C * C)
        kk = tl.load(k_ptr + xo + rd[None, :], mask=mm, other=0.0)
        vv = tl.load(v_ptr + xo + rv[None, :], mask=mm, other=0.0)
        qq = tl.load(q_ptr + xo + rd[None, :], mask=mm, other=0.0)

        ea = tl.exp2(a)
        skd = sk.to(dt)
        kkt = tl.trans(kk)                            # reused by both matmuls below

        # U = Xb (V - diag(A) K S_prev^T)
        u = tl.dot(xb, (vv - ea[:, None] * tl.dot(kk, skd)).to(dt))
        ud = u.to(dt)

        # Advance the loop-carried state first; the output below is off that chain.
        alast = tl.sum(tl.where(rc == C - 1, a, 0.0), 0)
        sknew = tl.exp2(alast) * sk + tl.dot((kkt * tl.exp2(alast - a)[None, :]).to(dt), ud)

        # O = diag(A) Q S_prev^T + tril(QK^T * decay) U
        acc = tl.dot((qq * ea[:, None]).to(dt), skd)
        p = tl.dot(qq, kkt)
        acc = tl.dot(tl.where(tri, p * tl.exp2(a[:, None] - a[None, :]), 0.0).to(dt), ud, acc)
        tl.store(o_ptr + xo + rv[None, :], acc.to(o_ptr.dtype.element_ty), mask=mm)

        sk = sknew


def _default_nb(C: int) -> int:
    return min(C, 16)


def gated_delta_rule_v3(q, k, v, g, beta, C=64, BV=None, nw1=4, ns1=2, nw2=4, ns2=3,
                        nb=None, hier=True):
    B, H, T, D = q.shape
    BH = B * H
    dt = q.dtype
    q = q.contiguous().view(BH, T, D)
    k = k.contiguous().view(BH, T, D)
    v = v.contiguous().view(BH, T, D)
    g = g.contiguous().view(BH, T).float()
    beta = beta.contiguous().view(BH, T).float()

    NC = triton.cdiv(T, C)
    BV = min(D, 64) if BV is None else min(BV, D)
    NV = D // BV
    dev = q.device
    x = torch.empty((BH, NC, C, C), device=dev, dtype=dt)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)
    o = torch.empty((BH, T, D), device=dev, dtype=dt)

    NB = _default_nb(C) if nb is None else min(nb, C)
    assert NB & (NB - 1) == 0, "NB must be a power of two"
    NLEV = (NB.bit_length() - 1) if hier else 0
    _wy_inverse[(NC, BH)](k, g, beta, x, a, T, NC,
                          D=D, C=C, NB=NB, NLEV=NLEV, num_warps=nw1, num_stages=ns1)
    _scan_output[(NV, BH)](q, k, v, x, a, o, T, NC,
                           D=D, C=C, BV=BV, num_warps=nw2, num_stages=ns2)
    return o.view(B, H, T, D)


class ModelV3(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.kw = kw

    def forward(self, q, k, v, g, beta):
        return gated_delta_rule_v3(q, k, v, g, beta, **self.kw)
