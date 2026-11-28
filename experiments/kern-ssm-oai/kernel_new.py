"""Fused Causal DW-Conv1D + SiLU -> Selective Diagonal SSM Scan -> Gated RMSNorm.

Single-pass Triton implementation; see DESIGN.md for the cost model and layout rationale.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import triton
import triton.language as tl

from ref_impl import Model as RefModel

LOG2E = 1.4426950408889634
_LOG2E = tl.constexpr(LOG2E)


def _next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1)).bit_length()


# ---------------------------------------------------------------------------
# fused conv1d + silu + selective scan + gate
# ---------------------------------------------------------------------------
@triton.jit
def _scan_combine(a1, b1, a2, b2):
    # first-order linear recurrence monoid: left operand is the earlier prefix
    return a1 * a2, b2 + a2 * b1


@triton.jit
def _fused_scan_kernel(
    X, DT, ZP, BM, CM, CW, CB, ALOG, DSK, GO,
    L,
    s_xb, s_xl,          # (B, L, D) strides for x / dt / z   (last stride == 1)
    s_bb, s_bl,          # (B, L, N) strides for B_in / C_in
    s_gb, s_gl,          # (B, L, D) strides for the gated output
    D: tl.constexpr, N: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr, K: tl.constexpr,
    EVEN_D: tl.constexpr, EVEN_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_d = pid_d * BD + tl.arange(0, BD)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, K)
    offs_t = tl.arange(0, BT)

    if EVEN_D:
        mask_d = offs_d < 0x7FFFFFFF
    else:
        mask_d = offs_d < D
    if EVEN_N:
        mask_n = offs_n < 0x7FFFFFFF
    else:
        mask_n = offs_n < N

    # ---- per-channel parameters (hoisted out of the sequence loop) ----------
    # the reference casts conv weight/bias to bf16 before the conv -> replicate
    w = tl.load(CW + offs_d[None, :] * K + offs_k[:, None],
                mask=mask_d[None, :], other=0.0)
    w = w.to(tl.bfloat16).to(tl.float32)
    cb = tl.load(CB + offs_d, mask=mask_d, other=0.0).to(tl.bfloat16).to(tl.float32)
    dsk = tl.load(DSK + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    a_log = tl.load(ALOG + offs_d[:, None] * N + offs_n[None, :],
                    mask=mask_d[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    # A = -exp(A_log); fold log2(e) in so the hot loop can use ex2.approx directly
    a_hat = -tl.exp(a_log) * _LOG2E

    xb = X + pid_b * s_xb
    dtb = DT + pid_b * s_xb
    zb = ZP + pid_b * s_xb
    bb = BM + pid_b * s_bb
    cbm = CM + pid_b * s_bb
    gb = GO + pid_b * s_gb

    h = tl.zeros((BD, BN), dtype=tl.float32)

    for t0 in tl.range(0, L, BT):
        tt = t0 + offs_t                                  # (BT,)
        mt = tt < L

        # ---- causal depthwise conv (K, BT, BD) halo tile + SiLU ------------
        tk = tt[None, :] - (K - 1 - offs_k[:, None])      # (K, BT)
        mk = (tk >= 0) & (tk < L)
        xt = tl.load(xb + tk[:, :, None] * s_xl + offs_d[None, None, :],
                     mask=mk[:, :, None] & mask_d[None, None, :], other=0.0).to(tl.float32)
        cv = tl.sum(w[:, None, :] * xt, 0) + cb[None, :]  # (BT, BD) fp32 accum
        cv = cv.to(tl.bfloat16).to(tl.float32)            # cudnn rounds output to bf16
        u = cv * tl.sigmoid(cv)
        u = u.to(tl.bfloat16).to(tl.float32)              # silu output is bf16

        # ---- selective scan ------------------------------------------------
        dt_r = tl.load(dtb + tt[:, None] * s_xl + offs_d[None, :],
                       mask=mt[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        dtf = tl.where(dt_r > 20.0, dt_r, tl.log(1.0 + tl.exp(dt_r)))   # softplus

        b_t = tl.load(bb + tt[:, None] * s_bl + offs_n[None, :],
                      mask=mt[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        c_t = tl.load(cbm + tt[:, None] * s_bl + offs_n[None, :],
                      mask=mt[:, None] & mask_n[None, :], other=0.0).to(tl.float32)

        da = tl.exp2(dtf[:, :, None] * a_hat[None, :, :])              # (BT, BD, BN)
        du = dtf * u                                                   # (BT, BD)
        db = du[:, :, None] * b_t[:, None, :]                          # (BT, BD, BN)

        ca, hl = tl.associative_scan((da, db), 0, _scan_combine)
        hf = hl + ca * h[None, :, :]
        h = tl.sum(tl.where((offs_t == BT - 1)[:, None, None], hf, 0.0), 0)

        y = tl.sum(hf * c_t[:, None, :], 2) + u * dsk[None, :]         # (BT, BD)

        # ---- gate (RMS reduction over D happens in the second kernel) ------
        z_r = tl.load(zb + tt[:, None] * s_xl + offs_d[None, :],
                      mask=mt[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        g = y * (z_r * tl.sigmoid(z_r))
        tl.store(gb + tt[:, None] * s_gl + offs_d[None, :], g.to(GO.dtype.element_ty),
                 mask=mt[:, None] & mask_d[None, :])


# ---------------------------------------------------------------------------
# gated RMSNorm tail (row reduction over D)
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_kernel(GI, W, OUT, n_rows, D: tl.constexpr, BDN: tl.constexpr,
                    ROWS: tl.constexpr, EPS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rm = rows < n_rows
    offs = tl.arange(0, BDN)
    if BDN == D:
        cm = rm[:, None]
    else:
        cm = rm[:, None] & (offs < D)[None, :]
    p = rows[:, None] * D + offs[None, :]
    g = tl.load(GI + p, mask=cm, other=0.0).to(tl.float32)
    ss = tl.sum(g * g, 1)
    r = tl.rsqrt(ss / D + EPS)
    w = tl.load(W + offs, mask=(offs < D), other=0.0).to(tl.float32)
    o = g * r[:, None] * w[None, :]
    tl.store(OUT + p, o.to(OUT.dtype.element_ty), mask=cm)


# ---------------------------------------------------------------------------
# module
# ---------------------------------------------------------------------------
_ENV_INT = lambda k, d: int(os.environ.get(k, d))

CFG = {
    "BT": _ENV_INT("SSM_BT", 8),
    "BD": _ENV_INT("SSM_BD", 16),
    "num_warps": _ENV_INT("SSM_WARPS", 4),
    "num_stages": _ENV_INT("SSM_STAGES", 2),
    "norm_rows": _ENV_INT("SSM_NROWS", 1),
    "norm_warps": _ENV_INT("SSM_NWARPS", 4),
    "gdtype": os.environ.get("SSM_GDTYPE", "fp32"),
}

_GDT = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}

KSTATS: dict = {}


def _note(name, compiled):
    try:
        KSTATS[name] = dict(n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                            shared=compiled.metadata.shared)
    except Exception:
        pass


class ModelNew(RefModel):
    def __init__(self, d_model: int = 512, d_state: int = 16, conv_k: int = 4) -> None:
        super().__init__(d_model=d_model, d_state=d_state, conv_k=conv_k)
        self.cfg = dict(CFG)

    # -- stage 1: conv+silu+scan+gate ---------------------------------------
    def _scan(self, x, z, dt, B_in, C_in, g):
        Bsz, L, D = x.shape
        cfg = self.cfg
        BD = min(cfg["BD"], _next_pow2(D))
        c = _fused_scan_kernel[(Bsz, triton.cdiv(D, BD))](
            x, dt, z, B_in, C_in,
            self.conv_weight, self.conv_bias, self.A_log, self.D_skip, g,
            L,
            x.stride(0), x.stride(1),
            B_in.stride(0), B_in.stride(1),
            g.stride(0), g.stride(1),
            D=D, N=self.d_state, BT=cfg["BT"], BD=BD, BN=_next_pow2(self.d_state),
            K=self.conv_k, EVEN_D=(D % BD == 0), EVEN_N=(_next_pow2(self.d_state) == self.d_state),
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
        _note("scan", c)

    # -- stage 2: gated RMSNorm --------------------------------------------
    def _norm(self, g, out):
        Bsz, L, D = g.shape
        cfg = self.cfg
        rows = Bsz * L
        nr = cfg["norm_rows"]
        c = _rmsnorm_kernel[(triton.cdiv(rows, nr),)](
            g, self.norm_weight, out, rows,
            D=D, BDN=_next_pow2(D), ROWS=nr, EPS=1e-6,
            num_warps=cfg["norm_warps"],
        )
        _note("norm", c)

    def forward(self, x, z, dt, B_in, C_in):
        Bsz, L, D = x.shape
        x = x.contiguous()
        z = z.contiguous()
        dt = dt.contiguous()
        B_in = B_in.contiguous()
        C_in = C_in.contiguous()
        g = torch.empty((Bsz, L, D), device=x.device, dtype=_GDT[self.cfg["gdtype"]])
        out = torch.empty((Bsz, L, D), device=x.device, dtype=x.dtype)
        self._scan(x, z, dt, B_in, C_in, g)
        self._norm(g, out)
        return out


def part_fns(model, inp):
    """(name, nullary callable) pairs for isolated per-kernel timing."""
    x, z, dt, B_in, C_in = [t.contiguous() for t in inp]
    Bsz, L, D = x.shape
    g = torch.empty((Bsz, L, D), device=x.device, dtype=_GDT[model.cfg["gdtype"]])
    out = torch.empty((Bsz, L, D), device=x.device, dtype=x.dtype)
    return [
        ("scan+gate", lambda: model._scan(x, z, dt, B_in, C_in, g)),
        ("gated_rmsnorm", lambda: model._norm(g, out)),
        ("full", lambda: model.forward(x, z, dt, B_in, C_in)),
    ]
