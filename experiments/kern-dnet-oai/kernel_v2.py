"""v2: traffic-minimal two-kernel chunked WY pipeline.

Kernel 1 writes only the C x C WY inverse (beta folded into its columns), so the
chunk-local pass touches K and nothing else.  Kernel 2 fuses the inter-chunk state
scan with both output matmuls, which keeps U and the per-chunk states H entirely in
registers instead of round-tripping ~100 MB through HBM.

    U   = Xb (V - diag(A) K S_prev^T),   Xb = (I+M)^{-1} diag(beta)
    O   = diag(A) Q S_prev^T + tril(QK^T * exp(a_i-a_j)) U
    S'^T = A_last S_prev^T + K^T diag(A_last/A_j) U
"""
from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tri_inv(mat, rc, C: tl.constexpr, NB: tl.constexpr, NLEV: tl.constexpr, dt: tl.constexpr):
    """Exact inverse of a unit lower triangular (I + M), given ``mat = -M`` in fp32.

    Step 1 forward-substitutes the NB diagonal sub-blocks of size C/NB simultaneously
    (they have disjoint column support, so one reduction advances all of them).
    Step 2 merges sub-blocks.  With ``NLEV > 0`` the merge is the exact pairwise
    identity ``X <- X + X M_off X`` applied log2(NB) times (2 matmuls per level);
    with ``NLEV == 0`` it uses the terminating Neumann series of the nilpotent
    coupling ``Z = X M_off`` (Z^NB = 0, so NB-1 terms are exact).
    """
    SB: tl.constexpr = C // NB
    sub = rc // SB
    same = sub[:, None] == sub[None, :]
    blk = tl.where(same, mat, 0.0)
    lo = rc % SB
    for i in range(1, SB):
        ri = tl.sum(tl.where((lo == i)[:, None], blk, 0.0), 0)
        ri = ri + tl.sum(ri[:, None] * blk, 0) * (lo < i)
        blk = tl.where(same, tl.where((lo == i)[:, None], ri, blk), 0.0)
    eye = (rc[:, None] == rc[None, :]).to(tl.float32)
    x = blk + eye

    if NB == 1:
        return x
    if NLEV > 0:
        for lvl in tl.static_range(0, NLEV):
            s = SB * (2 ** lvl)
            bi = rc // s
            # lower-left coupling block of each level-lvl pair of sub-blocks
            sel = (bi[:, None] == bi[None, :] + 1) & ((bi % 2 == 1)[:, None])
            moff = tl.where(sel, mat, 0.0)
            x = x + tl.dot(tl.dot(x.to(dt), moff.to(dt)).to(dt), x.to(dt))
        return x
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
    k_ptr, g_ptr, b_ptr,
    x_ptr, a_ptr,
    T, NC,
    D: tl.constexpr, C: tl.constexpr, NB: tl.constexpr, NLEV: tl.constexpr,
):
    """Per-chunk cumulative decay + Xb = (I + M)^{-1} diag(beta)."""
    i_c = tl.program_id(0)
    i_bh = tl.program_id(1)

    rc = tl.arange(0, C)
    rd = tl.arange(0, D)
    off = i_c * C + rc
    m = off < T
    goff = i_bh * T + off

    g = tl.load(g_ptr + goff, mask=m, other=0.0)
    beta = tl.load(b_ptr + goff, mask=m, other=0.0)
    a = tl.cumsum(g, 0)
    tl.store(a_ptr + goff, a, mask=m)

    bk = tl.load(k_ptr + i_bh * T * D + off[:, None] * D + rd[None, :], mask=m[:, None], other=0.0)
    dt = k_ptr.dtype.element_ty

    gm = tl.dot(bk, tl.trans(bk))
    dec = tl.exp(a[:, None] - a[None, :])
    mat = tl.where(rc[:, None] > rc[None, :], -gm * dec * beta[:, None], 0.0)   # -M

    xmat = _tri_inv(mat, rc, C, NB, NLEV, dt)
    xmat = xmat * beta[None, :]                       # fold beta into the columns
    tl.store(x_ptr + i_bh * NC * C * C + i_c * C * C + rc[:, None] * C + rc[None, :],
             xmat.to(x_ptr.dtype.element_ty))


@triton.jit
def _scan_output(
    q_ptr, k_ptr, v_ptr, x_ptr, a_ptr, o_ptr,
    T, NC,
    D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr,
):
    """Fused inter-chunk state scan + intra/inter-chunk output matmuls."""
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)

    rc = tl.arange(0, C)
    rd = tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    dt = k_ptr.dtype.element_ty

    sk = tl.zeros([D, BV], dtype=tl.float32)          # state, laid out (D_k, D_v)
    xbase = i_bh * NC * C * C + rc[:, None] * C + rc[None, :]

    for n in range(NC):
        off = n * C + rc
        m = off < T
        mm = m[:, None]
        goff = i_bh * T + off
        xo = i_bh * T * D + off[:, None] * D

        a = tl.load(a_ptr + goff, mask=m, other=0.0)
        xb = tl.load(x_ptr + xbase + n * C * C)
        kk = tl.load(k_ptr + xo + rd[None, :], mask=mm, other=0.0)
        vv = tl.load(v_ptr + xo + rv[None, :], mask=mm, other=0.0)
        qq = tl.load(q_ptr + xo + rd[None, :], mask=mm, other=0.0)

        ea = tl.exp(a)
        skd = sk.to(dt)

        # U = Xb (V - diag(A) K S_prev^T)
        rhs = vv - (ea[:, None] * tl.dot(kk, skd))
        u = tl.dot(xb, rhs.to(dt))
        ud = u.to(dt)

        # O = diag(A) Q S_prev^T + tril(QK^T * decay) U
        acc = tl.dot((qq * ea[:, None]).to(dt), skd)
        p = tl.dot(qq, tl.trans(kk))
        p = tl.where(rc[:, None] >= rc[None, :], p * tl.exp(a[:, None] - a[None, :]), 0.0)
        acc += tl.dot(p.to(dt), ud)
        tl.store(o_ptr + xo + rv[None, :], acc.to(o_ptr.dtype.element_ty), mask=mm)

        # S' = A_last S_prev + U^T diag(A_last/A_j) K
        alast = tl.sum(tl.where(rc == C - 1, a, 0.0), 0)
        kd = (kk * tl.exp(alast - a)[:, None]).to(dt)
        sk = tl.exp(alast) * sk + tl.dot(tl.trans(kd), ud)


def _nb_for(C: int) -> int:
    if C >= 64:
        return 4
    if C >= 32:
        return 2
    return 1


def gated_delta_rule_v2(q, k, v, g, beta, C=64, BV=None, nw1=4, ns1=2, nw2=4, ns2=2,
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

    NB = _nb_for(C) if nb is None else nb
    NLEV = (NB.bit_length() - 1) if hier else 0
    assert NB & (NB - 1) == 0, "NB must be a power of two"
    _wy_inverse[(NC, BH)](
        k, g, beta, x, a, T, NC,
        D=D, C=C, NB=NB, NLEV=NLEV, num_warps=nw1, num_stages=ns1,
    )
    _scan_output[(NV, BH)](
        q, k, v, x, a, o, T, NC,
        D=D, C=C, BV=BV, num_warps=nw2, num_stages=ns2,
    )
    return o.view(B, H, T, D)


class ModelV2(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.kw = kw

    def forward(self, q, k, v, g, beta):
        return gated_delta_rule_v2(q, k, v, g, beta, **self.kw)
