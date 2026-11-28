"""High-throughput chunked WY-representation Triton kernels for the
Gated Delta-Rule Associative Recurrence on NVIDIA H100.

Math
----
The reference recurrence (per (b, h), state ``S`` of shape (D_v, D_k)) is

    S_t = d_t * S_{t-1} @ (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    o_t = S_t @ q_t,                       d_t = exp(g_t) <= 1

Writing ``S_i = d_i S_{i-1} + u_i k_i^T`` with ``u_i = beta_i (v_i - d_i S_{i-1} k_i)``
and ``A_i = exp(a_i)``, ``a_i = sum_{j<=i} g_j`` (cumulative decay inside a chunk of
length C), unrolling gives the WY representation

    S_i    = A_i S_prev + sum_{j<=i} (A_i/A_j) u_j k_j^T
    (I+M) U = diag(beta) V - diag(beta*A) K S_prev^T,
               M_ij = beta_i (A_i/A_j) (k_i . k_j)  for j < i, else 0
    O      = diag(A) Q S_prev^T + tril(QK^T * (A_i/A_j)) U        (j <= i)
    S_end  = A_last S_prev + U^T diag(A_last/A_j) K

Every decay ratio ``A_i/A_j = exp(a_i - a_j)`` with ``i >= j`` is in (0, 1] because
``g <= 0``, so the whole formulation is overflow-free and is evaluated with fp32
decays / fp32 accumulators and bf16 Tensor-Core matmuls.

Pipeline (3 kernels)
--------------------
1. ``_wy_prepare``   (parallel over all chunks): cumulative decay ``a``, Gram matrix
   ``KK^T``, the unit-lower-triangular solve ``(I+M)^{-1}`` (blocked inversion), and
   the two chunk-local projections ``W = (I+M)^{-1} diag(beta*A) K`` and
   ``Ub = (I+M)^{-1} diag(beta) V``.
2. ``_state_scan``   (parallel over batch*head and over blocks of D_v): the only
   sequential pass; recovers ``U = Ub - W S_prev^T`` and scans the inter-chunk state.
3. ``_chunk_output``  (parallel over all chunks): fused intra-chunk
   ``tril(QK^T * decay) U`` and inter-chunk ``diag(A) Q S_prev^T`` matmuls.

Handles any ``T`` (including non-multiples of the chunk size) via masked tails.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


# --------------------------------------------------------------------------------------
# Kernel 1: chunk-local WY preparation
# --------------------------------------------------------------------------------------
@triton.jit
def _wy_prepare(
    k_ptr, v_ptr, g_ptr, b_ptr,          # inputs
    w_ptr, ub_ptr, a_ptr,                # outputs
    T,
    D: tl.constexpr, C: tl.constexpr, NB: tl.constexpr,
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
    a = tl.cumsum(g, 0)                                    # inclusive cumulative log-decay
    tl.store(a_ptr + goff, a, mask=m)

    xoff = i_bh * T * D + off[:, None] * D + rd[None, :]
    mm = m[:, None]
    bk = tl.load(k_ptr + xoff, mask=mm, other=0.0)
    bv = tl.load(v_ptr + xoff, mask=mm, other=0.0)
    dt = k_ptr.dtype.element_ty

    # M_ij = beta_i * exp(a_i - a_j) * (k_i . k_j), strictly lower triangular.
    gm = tl.dot(bk, tl.trans(bk))
    dec = tl.exp(a[:, None] - a[None, :])
    mat = tl.where(rc[:, None] > rc[None, :], -gm * dec * beta[:, None], 0.0)

    # ---- Unit-lower-triangular inverse X = (I + M)^{-1}, X = I + Y, Y = -M - M Y ----
    # Blocked: NB sub-blocks of size C/NB along the diagonal are forward-substituted
    # simultaneously (C/NB sequential steps), then merged with triangular matmuls.
    SB: tl.constexpr = C // NB
    sub = rc // SB
    same = sub[:, None] == sub[None, :]
    blk = tl.where(same, mat, 0.0)                              # block-diagonal part
    lo = rc % SB
    for i in range(1, SB):
        msk = lo == i
        # Sub-blocks have disjoint column support, so one reduction advances all of
        # them at once; re-mask afterwards because the row is broadcast to every block.
        ri = tl.sum(tl.where(msk[:, None], blk, 0.0), 0)
        ri = ri + tl.sum(ri[:, None] * blk, 0) * (lo < i)
        blk = tl.where(same, tl.where(msk[:, None], ri, blk), 0.0)
    eye = (rc[:, None] == rc[None, :]).to(tl.float32)
    dinv = blk + eye                                            # blockdiag((I+M_bd)^{-1})

    if NB > 1:
        offd = tl.where(sub[:, None] > sub[None, :], mat, 0.0)   # -(off-diagonal of M)
        z = tl.dot(dinv.to(dt), offd.to(dt))                     # Z = -Dinv @ M_off
        acc = eye + z
        zp = z
        for _ in range(2, NB):                                   # Z nilpotent of index NB
            zp = tl.dot(zp.to(dt), z.to(dt))
            acc = acc + zp
        xmat = tl.dot(acc.to(dt), dinv.to(dt))
    else:
        xmat = dinv

    xb = xmat.to(dt)
    kb = (bk * (beta * tl.exp(a))[:, None]).to(dt)
    vb = (bv * beta[:, None]).to(dt)
    w = tl.dot(xb, kb)
    ub = tl.dot(xb, vb)

    tl.store(w_ptr + xoff, w.to(w_ptr.dtype.element_ty), mask=mm)
    tl.store(ub_ptr + xoff, ub, mask=mm)


# --------------------------------------------------------------------------------------
# Kernel 2: sequential inter-chunk state scan (parallel over bh and over D_v blocks)
# --------------------------------------------------------------------------------------
@triton.jit
def _state_scan(
    w_ptr, ub_ptr, k_ptr, a_ptr,
    u_ptr, h_ptr,
    T, NC,
    D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)

    rc = tl.arange(0, C)
    rd = tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    dt = k_ptr.dtype.element_ty

    sk = tl.zeros([D, BV], dtype=tl.float32)                 # state, laid out (D_k, D_v)
    hbase = i_bh * NC * D * D + rd[:, None] * D + rv[None, :]

    for n in range(NC):
        off = n * C + rc
        m = off < T
        mm = m[:, None]
        goff = i_bh * T + off
        xo = i_bh * T * D + off[:, None] * D
        a = tl.load(a_ptr + goff, mask=m, other=0.0)
        w = tl.load(w_ptr + xo + rd[None, :], mask=mm, other=0.0)
        ub = tl.load(ub_ptr + xo + rv[None, :], mask=mm, other=0.0)
        kk = tl.load(k_ptr + xo + rd[None, :], mask=mm, other=0.0)

        tl.store(h_ptr + hbase + n * D * D, sk.to(h_ptr.dtype.element_ty))

        u = ub - tl.dot(w, sk.to(dt))
        tl.store(u_ptr + xo + rv[None, :], u.to(u_ptr.dtype.element_ty), mask=mm)

        alast = tl.sum(tl.where(rc == C - 1, a, 0.0), 0)
        kd = (kk * tl.exp(alast - a)[:, None]).to(dt)
        sk = tl.exp(alast) * sk + tl.dot(tl.trans(kd), u.to(dt))


# --------------------------------------------------------------------------------------
# Kernel 3: fused intra-chunk + inter-chunk output
# --------------------------------------------------------------------------------------
@triton.jit
def _chunk_output(
    q_ptr, k_ptr, u_ptr, h_ptr, a_ptr, o_ptr,
    T, NC,
    D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_v = tl.program_id(1)
    i_bh = tl.program_id(2)

    rc = tl.arange(0, C)
    rd = tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    off = i_c * C + rc
    m = off < T
    mm = m[:, None]
    goff = i_bh * T + off
    xo = i_bh * T * D + off[:, None] * D

    a = tl.load(a_ptr + goff, mask=m, other=0.0)
    q = tl.load(q_ptr + xo + rd[None, :], mask=mm, other=0.0)
    kk = tl.load(k_ptr + xo + rd[None, :], mask=mm, other=0.0)
    u = tl.load(u_ptr + xo + rv[None, :], mask=mm, other=0.0)
    h = tl.load(h_ptr + i_bh * NC * D * D + i_c * D * D + rd[:, None] * D + rv[None, :])
    dt = q_ptr.dtype.element_ty

    qa = (q * tl.exp(a)[:, None]).to(dt)
    acc = tl.dot(qa, h)                                        # inter-chunk contribution
    p = tl.dot(q, tl.trans(kk))
    p = tl.where(rc[:, None] >= rc[None, :], p * tl.exp(a[:, None] - a[None, :]), 0.0)
    acc += tl.dot(p.to(dt), u)                                 # intra-chunk contribution

    tl.store(o_ptr + xo + rv[None, :], acc.to(o_ptr.dtype.element_ty), mask=mm)


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
_SUPPORTED_D = (16, 32, 64, 128)


def _nb_for(C: int) -> int:
    """Number of diagonal sub-blocks used by the triangular inverse."""
    if C >= 64:
        return 4
    if C >= 32:
        return 2
    return 1


def gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    C: int = 64,
    nb: int | None = None,
) -> torch.Tensor:
    B, H, T, D = q.shape
    BH = B * H
    dt = q.dtype

    q = q.contiguous().view(BH, T, D)
    k = k.contiguous().view(BH, T, D)
    v = v.contiguous().view(BH, T, D)
    g = g.contiguous().view(BH, T).float()
    beta = beta.contiguous().view(BH, T).float()

    NC = triton.cdiv(T, C)
    BV = min(D, 64)
    NV = D // BV

    dev = q.device
    w = torch.empty((BH, T, D), device=dev, dtype=dt)
    ub = torch.empty((BH, T, D), device=dev, dtype=torch.float32)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)
    u = torch.empty((BH, T, D), device=dev, dtype=dt)
    h = torch.empty((BH, NC, D, D), device=dev, dtype=dt)
    o = torch.empty((BH, T, D), device=dev, dtype=dt)

    _wy_prepare[(NC, BH)](
        k, v, g, beta, w, ub, a, T,
        D=D, C=C, NB=(_nb_for(C) if nb is None else nb), num_warps=4, num_stages=2,
    )
    _state_scan[(NV, BH)](
        w, ub, k, a, u, h, T, NC,
        D=D, C=C, BV=BV, num_warps=4, num_stages=2,
    )
    _chunk_output[(NC, NV, BH)](
        q, k, u, h, a, o, T, NC,
        D=D, C=C, BV=BV, num_warps=4, num_stages=2,
    )
    return o.view(B, H, T, D)


class ModelNew(nn.Module):
    """Drop-in replacement for ``ref_impl.Model`` using chunked WY Triton kernels."""

    def __init__(self, chunk_size: int = 64, nb: int | None = None) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.nb = nb

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        D = q.shape[-1]
        if q.is_cuda and D in _SUPPORTED_D:
            return gated_delta_rule(q, k, v, g, beta, C=self.chunk_size, nb=self.nb)
        return _reference_fallback(q, k, v, g, beta)


def _reference_fallback(q, k, v, g, beta):
    B, H, T, D = q.shape
    S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
    out = torch.empty(B, H, T, D, device=q.device, dtype=torch.float32)
    qf, kf, vf = q.float(), k.float(), v.float()
    gf, bf = g.float(), beta.float()
    for t in range(T):
        S = S * torch.exp(gf[:, :, t])[:, :, None, None]
        Sk = torch.einsum("bhij,bhj->bhi", S, kf[:, :, t, :])
        delta = (vf[:, :, t, :] - Sk) * bf[:, :, t].unsqueeze(-1)
        S = S + torch.einsum("bhi,bhj->bhij", delta, kf[:, :, t, :])
        out[:, :, t, :] = torch.einsum("bhij,bhj->bhi", S, qf[:, :, t, :])
    return out.to(q.dtype)
