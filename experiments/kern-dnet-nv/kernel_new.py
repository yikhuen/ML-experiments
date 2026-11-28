"""Frontier H100 Gated Delta-Rule kernel: chunked WY representation in Triton.

Math (S_t is (D_v x D_k), o_t = S_t q_t):

    S_t = exp(g_t) * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T

Let u_t = beta_t (v_t - exp(g_t) S_{t-1} k_t) so that S_t = exp(g_t) S_{t-1} + u_t k_t^T.
Inside a chunk of C steps with inclusive cumulative decay G_i = sum_{l<=i} g_l, c_i = exp(G_i):

    S_i = c_i S_0 + sum_{j<=i} (c_i / c_j) u_j k_j^T

which yields the closed (WY) form for the whole chunk

    U = T (V - diag(c) K S_0^T),    T = (I + diag(beta) M)^{-1} diag(beta)
    M_ij = exp(G_i - G_j) (k_i . k_j)  for j < i  (strictly lower)
    O = diag(c) Q S_0^T + [tril(Q K^T) * exp(G_i - G_j)] U
    S_next = c_last S_0 + (diag(c_last / c) U)^T K

Every decay factor appearing above is a ratio exp(G_i - G_j) with j <= i, hence in (0, 1]:
there is no dynamic-range blow-up (unlike factoring 1/c_j into V).

Pipeline (2 kernels):
  1. `_wy_prep_kernel`   grid (NC, B*H)   : G = cumsum(g), A = tril(K K^T)*decay*beta,
                                            T = (I+A)^{-1} diag(beta) via blocked
                                            forward-substitution + Neumann doubling,
                                            W = T diag(c) K, Uv = T V.
  2. `_scan_out_kernel`  grid (NV, B*H)   : sequential chunk scan fused with the output
                                            matmuls, state kept in fp32 registers.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# tunables (env-overridable so tune.py can sweep them in-process)
# ---------------------------------------------------------------------------
def _cfg_default() -> dict:
    return {
        "BT": int(os.environ.get("KD_BT", 64)),
        "NBI": int(os.environ.get("KD_NBI", 16)),
        "BV": int(os.environ.get("KD_BV", 64)),
        "PREC": os.environ.get("KD_PREC", "tf32"),
        "W_WARPS": int(os.environ.get("KD_W_WARPS", 4)),
        "W_STAGES": int(os.environ.get("KD_W_STAGES", 2)),
        "S_WARPS": int(os.environ.get("KD_S_WARPS", 4)),
        "S_STAGES": int(os.environ.get("KD_S_STAGES", 2)),
    }


CFG = _cfg_default()


# ---------------------------------------------------------------------------
# triangular inverse of a unit lower-triangular matrix I + A  (A strictly lower)
# ---------------------------------------------------------------------------
@triton.jit
def _inv_unit_lower(A, BT: tl.constexpr, NBI: tl.constexpr, NLEV: tl.constexpr,
                   PREC: tl.constexpr):
    """Return X = (I + A)^{-1} for strictly-lower A, fp32.

    Step 1: invert all NBI x NBI diagonal blocks at once with NBI-1 sequential
            rank-1 forward-substitution updates (disjoint column support lets a
            single masked row-reduction handle every block simultaneously).
    Step 2: with L = D_blk (I + D_blk^{-1} N_low), N_low strictly block-lower and
            nilpotent of index nb = BT/NBI,
                (I + Y)^{-1} = prod_{s} (I + (-Y)^{2^s}),  Y = D_blk^{-1} N_low
            which is exact after NLEV = log2(nb) factors.
    """
    rt = tl.arange(0, BT)
    eye = (rt[:, None] == rt[None, :]).to(tl.float32)
    bi = rt // NBI
    same = bi[:, None] == bi[None, :]
    M = tl.where(same, -A, 0.0)
    for i in tl.static_range(1, NBI):
        mi = (rt % NBI) == i
        row = tl.sum(tl.where(mi[:, None], M, 0.0), 0)
        row = row + tl.sum(row[:, None] * M, 0)
        # scatter must stay inside the diagonal block: the row-reduction above
        # packs block-row i of *every* block into one vector (disjoint supports).
        M = tl.where(mi[:, None] & same, row[None, :], M)
    X = M + eye
    if NBI < BT:
        nlow = tl.where(bi[:, None] > bi[None, :], A, 0.0)
        Z = -tl.dot(X, nlow, input_precision=PREC)
        R = eye + Z
        for _ in tl.static_range(1, NLEV):
            Z = tl.dot(Z, Z, input_precision=PREC)
            R = R + tl.dot(R, Z, input_precision=PREC)
        X = tl.dot(R, X, input_precision=PREC)
    return X


# ---------------------------------------------------------------------------
# kernel 1: WY representation preparation (fully parallel over chunks)
# ---------------------------------------------------------------------------
@triton.jit
def _wy_prep_kernel(
    k_ptr, v_ptr, beta_ptr, g_ptr, gcum_ptr, w_ptr, uv_ptr,
    T, s_xt, s_xbh, s_gbh,
    BT: tl.constexpr, BD: tl.constexpr, NBI: tl.constexpr, NLEV: tl.constexpr,
    PREC: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_bh = tl.program_id(1)
    rt = tl.arange(0, BT)
    rd = tl.arange(0, BD)
    rows = i_c * BT + rt
    m = rows < T

    gb = i_bh * s_gbh
    g = tl.load(g_ptr + gb + rows, mask=m, other=0.0)
    G = tl.cumsum(g, axis=0)
    tl.store(gcum_ptr + gb + rows, G, mask=m)
    beta = tl.load(beta_ptr + gb + rows, mask=m, other=0.0)

    xo = i_bh * s_xbh + rows[:, None] * s_xt + rd[None, :]
    kb = tl.load(k_ptr + xo, mask=m[:, None], other=0.0)
    vb = tl.load(v_ptr + xo, mask=m[:, None], other=0.0)
    # K^T tile loaded directly in transposed layout (columns are contiguous)
    kt = tl.load(k_ptr + i_bh * s_xbh + rd[:, None] + rows[None, :] * s_xt,
                 mask=m[None, :], other=0.0)

    A = tl.dot(kb, kt)                                   # (BT, BT) fp32
    A = tl.where(rt[:, None] > rt[None, :],
                 A * tl.exp(G[:, None] - G[None, :]) * beta[:, None], 0.0)
    X = _inv_unit_lower(A, BT, NBI, NLEV, PREC)
    Tm = (X * beta[None, :]).to(kb.dtype)                # T = (I+A)^-1 diag(beta)

    kc = (kb.to(tl.float32) * tl.exp(G)[:, None]).to(kb.dtype)
    w = tl.dot(Tm, kc)
    uv = tl.dot(Tm, vb)
    tl.store(w_ptr + xo, w.to(w_ptr.dtype.element_ty), mask=m[:, None])
    tl.store(uv_ptr + xo, uv.to(uv_ptr.dtype.element_ty), mask=m[:, None])


# ---------------------------------------------------------------------------
# kernel 2: sequential inter-chunk state scan fused with the output matmuls
# ---------------------------------------------------------------------------
@triton.jit
def _scan_out_kernel(
    q_ptr, k_ptr, w_ptr, uv_ptr, gcum_ptr, o_ptr,
    T, NC, s_xt, s_xbh, s_gbh,
    BT: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr, PREC: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    rt = tl.arange(0, BT)
    rd = tl.arange(0, BD)
    rv = i_v * BV + tl.arange(0, BV)
    causal = rt[:, None] >= rt[None, :]

    xb = i_bh * s_xbh
    gb = i_bh * s_gbh
    # state transposed: ST[dk, dv]  (fp32 accumulator, never transposed in-loop)
    ST = tl.zeros((BD, BV), dtype=tl.float32)

    for ic in range(0, NC):
        rows = ic * BT + rt
        m = rows < T
        G = tl.load(gcum_ptr + gb + rows, mask=m, other=0.0)
        gl = tl.min(tl.where(m, G, 1e30), axis=0)        # G of last valid row
        G = tl.where(m, G, gl)

        xo = xb + rows[:, None] * s_xt + rd[None, :]
        xv = xb + rows[:, None] * s_xt + rv[None, :]
        qb = tl.load(q_ptr + xo, mask=m[:, None], other=0.0)
        wb = tl.load(w_ptr + xo, mask=m[:, None], other=0.0)
        uvb = tl.load(uv_ptr + xv, mask=m[:, None], other=0.0)
        kt = tl.load(k_ptr + xb + rd[:, None] + rows[None, :] * s_xt,
                     mask=m[None, :], other=0.0)         # (BD, BT)

        STb = ST.to(qb.dtype)
        eg = tl.exp(G)
        qc = (qb.to(tl.float32) * eg[:, None]).to(qb.dtype)
        o = tl.dot(qc, STb)                              # diag(c) Q S_0^T
        u = uvb.to(tl.float32) - tl.dot(wb, STb)         # U = Uv - W S_0^T
        P = tl.dot(qb, kt)
        P = tl.where(causal, P * tl.exp(G[:, None] - G[None, :]), 0.0)
        o = tl.dot(P.to(qb.dtype), u.to(qb.dtype), acc=o)
        tl.store(o_ptr + xv, o.to(o_ptr.dtype.element_ty), mask=m[:, None])

        ud = (u * tl.exp(gl - G)[:, None]).to(qb.dtype)
        ST = tl.exp(gl) * ST + tl.dot(kt, ud)            # (BD, BV)


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------
_SUPPORTED_D = (16, 32, 64, 128, 256)


def chunk_gated_delta_rule(q, k, v, g, beta, cfg=None):
    cfg = cfg or CFG
    B, H, T, D = q.shape
    BT = min(cfg["BT"], triton.next_power_of_2(T))
    BT = max(BT, 16)
    NBI = min(cfg["NBI"], BT)
    while BT % NBI != 0:
        NBI //= 2
    NLEV = max(1, (BT // NBI).bit_length() - 1)
    BV = min(cfg["BV"], D)
    while D % BV != 0:
        BV //= 2

    q = q.contiguous().view(B * H, T, D)
    k = k.contiguous().view(B * H, T, D)
    v = v.contiguous().view(B * H, T, D)
    g = g.contiguous().view(B * H, T).float()
    beta = beta.contiguous().view(B * H, T).float()

    NC = triton.cdiv(T, BT)
    gcum = torch.empty_like(g)
    w = torch.empty_like(k)
    uv = torch.empty_like(v)
    o = torch.empty_like(q)

    s_xt, s_xbh, s_gbh = D, T * D, T
    _wy_prep_kernel[(NC, B * H)](
        k, v, beta, g, gcum, w, uv,
        T, s_xt, s_xbh, s_gbh,
        BT=BT, BD=D, NBI=NBI, NLEV=NLEV, PREC=cfg["PREC"],
        num_warps=cfg["W_WARPS"], num_stages=cfg["W_STAGES"],
    )
    _scan_out_kernel[(D // BV, B * H)](
        q, k, w, uv, gcum, o,
        T, NC, s_xt, s_xbh, s_gbh,
        BT=BT, BD=D, BV=BV, PREC=cfg["PREC"],
        num_warps=cfg["S_WARPS"], num_stages=cfg["S_STAGES"],
    )
    return o.view(B, H, T, D)


def chunk_gated_delta_rule_torch(q, k, v, g, beta, C: int = 64):
    """Pure-PyTorch chunked WY reference (fallback + math validator)."""
    B, H, T, D = q.shape
    pad = (-T) % C
    if pad:
        zp = (0, 0, 0, pad)
        q = torch.nn.functional.pad(q, zp)
        k = torch.nn.functional.pad(k, zp)
        v = torch.nn.functional.pad(v, zp)
        g = torch.nn.functional.pad(g, (0, pad))
        beta = torch.nn.functional.pad(beta, (0, pad))
    NC = (T + pad) // C
    sh = (B, H, NC, C, D)
    qc = q.float().view(sh)
    kc = k.float().view(sh)
    vc = v.float().view(sh)
    gc = g.float().view(B, H, NC, C).cumsum(-1)
    bc = beta.float().view(B, H, NC, C)
    idx = torch.arange(C, device=q.device)
    strict = idx[:, None] > idx[None, :]
    causal = idx[:, None] >= idx[None, :]
    dec = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).exp()          # (B,H,NC,C,C)
    A = (kc @ kc.transpose(-1, -2)) * dec * bc.unsqueeze(-1)
    A = torch.where(strict, A, torch.zeros_like(A))
    eye = torch.eye(C, device=q.device).expand_as(A)
    Tm = torch.linalg.solve_triangular(eye + A, eye, upper=False) * bc.unsqueeze(-2)
    cc = gc.exp().unsqueeze(-1)
    W = Tm @ (kc * cc)
    Uv = Tm @ vc
    P = torch.where(causal, (qc @ kc.transpose(-1, -2)) * dec, torch.zeros_like(A))
    S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)
    out = torch.empty_like(qc)
    for c in range(NC):
        U = Uv[:, :, c] - W[:, :, c] @ S.transpose(-1, -2)
        out[:, :, c] = (qc[:, :, c] * cc[:, :, c]) @ S.transpose(-1, -2) + P[:, :, c] @ U
        gl = gc[:, :, c, -1][..., None, None]
        S = gl.exp() * S + (U * (gl - gc[:, :, c].unsqueeze(-1)).exp()).transpose(-1, -2) @ kc[:, :, c]
    out = out.view(B, H, NC * C, D)[:, :, :T]
    return out.to(q.dtype)


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()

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
            return chunk_gated_delta_rule(q, k, v, g, beta)
        return chunk_gated_delta_rule_torch(q, k, v, g, beta)
