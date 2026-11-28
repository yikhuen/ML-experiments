"""Isolate which stage of the Triton pipeline diverges."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new as K
import ref_impl


def err(a, b, tag):
    d = (a.float() - b.float()).abs()
    rel = (d / (b.float().abs() + 1e-3)).mean()
    print(f"  {tag:>12}: max_abs={d.max().item():.4e} mean_rel={rel.item():.4e}")


def torch_intermediates(q, k, v, g, beta, C):
    B, H, T, D = q.shape
    NC = T // C
    sh = (B, H, NC, C, D)
    qc, kc, vc = q.float().view(sh), k.float().view(sh), v.float().view(sh)
    gc = g.float().view(B, H, NC, C).cumsum(-1)
    bc = beta.float().view(B, H, NC, C)
    idx = torch.arange(C, device=q.device)
    dec = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).exp()
    A = (kc @ kc.transpose(-1, -2)) * dec * bc.unsqueeze(-1)
    A = torch.where(idx[:, None] > idx[None, :], A, torch.zeros_like(A))
    eye = torch.eye(C, device=q.device).expand_as(A)
    X = torch.linalg.solve_triangular(eye + A, eye, upper=False)
    Tm = X * bc.unsqueeze(-2)
    W = Tm @ (kc * gc.exp().unsqueeze(-1))
    Uv = Tm @ vc
    return gc.view(B, H, T), W.reshape(B, H, T, D), Uv.reshape(B, H, T, D), X, A


def main():
    torch.manual_seed(0)
    B, H, T, D, C = 2, 4, 256, 64, 64
    q, k, v, g, beta = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=1)
    ref = ref_impl.Model().cuda().eval()
    with torch.no_grad():
        o_ref = ref(q, k, v, g, beta)
    gcum_t, W_t, Uv_t, X_t, A_t = torch_intermediates(q, k, v, g, beta, C)

    cfg = K.CFG
    NBI = cfg["NBI"]
    NLEV = max(1, (C // NBI).bit_length() - 1)
    gcum = torch.empty(B * H, T, device="cuda", dtype=torch.float32)
    w = torch.empty(B * H, T, D, device="cuda", dtype=torch.bfloat16)
    uv = torch.empty_like(w)
    K._wy_prep_kernel[(T // C, B * H)](
        k.view(B * H, T, D), v.view(B * H, T, D), beta.view(B * H, T).float(),
        g.view(B * H, T).float(), gcum, w, uv,
        T, D, T * D, T,
        BT=C, BD=D, NBI=NBI, NLEV=NLEV, PREC=cfg["PREC"], num_warps=4, num_stages=2,
    )
    print("stage 1 (wy_prep):")
    err(gcum.view(B, H, T), gcum_t, "gcum")
    err(w.view(B, H, T, D), W_t, "W")
    err(uv.view(B, H, T, D), Uv_t, "Uv")

    # stage 2 with triton's own W/Uv
    def run_scan(wt, uvt, gct):
        o = torch.empty(B * H, T, D, device="cuda", dtype=torch.bfloat16)
        BV = min(cfg["BV"], D)
        K._scan_out_kernel[(D // BV, B * H)](
            q.view(B * H, T, D), k.view(B * H, T, D), wt, uvt, gct, o,
            T, T // C, D, T * D, T,
            BT=C, BD=D, BV=BV, PREC=cfg["PREC"], num_warps=4, num_stages=2,
        )
        return o.view(B, H, T, D)

    print("stage 2 (scan_out) with triton W/Uv:")
    err(run_scan(w, uv, gcum), o_ref, "out")
    print("stage 2 (scan_out) with torch W/Uv:")
    err(run_scan(W_t.reshape(B * H, T, D).to(torch.bfloat16),
                 Uv_t.reshape(B * H, T, D).to(torch.bfloat16),
                 gcum_t.reshape(B * H, T).contiguous()), o_ref, "out")

    # isolate the triangular inverse alone
    import triton.language as tl

    @triton.jit
    def _inv_probe(a_ptr, x_ptr, BT: tl.constexpr, NBI: tl.constexpr,
                   NLEV: tl.constexpr, PREC: tl.constexpr):
        i = tl.program_id(0)
        r = tl.arange(0, BT)
        off = i * BT * BT + r[:, None] * BT + r[None, :]
        A = tl.load(a_ptr + off)
        X = K._inv_unit_lower(A, BT, NBI, NLEV, PREC)
        tl.store(x_ptr + off, X)

    Aflat = A_t.reshape(-1, C, C)[:16].contiguous().float()
    Xout = torch.empty_like(Aflat)
    _inv_probe[(Aflat.shape[0],)](Aflat, Xout, BT=C, NBI=NBI, NLEV=NLEV,
                                  PREC=cfg["PREC"], num_warps=4)
    print(f"inverse probe (NBI={NBI}, NLEV={NLEV}):")
    err(Xout, X_t.reshape(-1, C, C)[:16], "X")
    ident = Aflat.new_zeros(Aflat.shape) + torch.eye(C, device="cuda")
    err(Xout @ (ident + Aflat), ident, "X@(I+A)")


if __name__ == "__main__":
    main()
