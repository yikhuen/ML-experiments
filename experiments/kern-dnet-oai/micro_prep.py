"""Stage-by-stage attribution of the _wy_inverse kernel cost."""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).parent))
import ref_impl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _stage(k_ptr, g_ptr, b_ptr, x_ptr, a_ptr, T, NC,
           D: tl.constexpr, C: tl.constexpr, NB: tl.constexpr, NLEV: tl.constexpr,
           ST: tl.constexpr):
    """ST=0 load+store, 1 +cumsum, 2 +gram, 3 +decay/mask, 4 +fwdsub, 5 +merge (full)."""
    i_c, i_bh = tl.program_id(0), tl.program_id(1)
    rc, rd = tl.arange(0, C), tl.arange(0, D)
    off = i_c * C + rc
    m = off < T
    goff = i_bh * T + off
    dt = k_ptr.dtype.element_ty

    g = tl.load(g_ptr + goff, mask=m, other=0.0)
    beta = tl.load(b_ptr + goff, mask=m, other=0.0)
    bk = tl.load(k_ptr + i_bh * T * D + off[:, None] * D + rd[None, :], mask=m[:, None], other=0.0)

    if ST == 0:
        res = tl.zeros([C, C], tl.float32) + beta[:, None] + tl.sum(bk.to(tl.float32), 1)[:, None]
        tl.store(a_ptr + goff, g, mask=m)
    else:
        a = tl.cumsum(g * LOG2E, 0)
        tl.store(a_ptr + goff, a, mask=m)
        if ST == 1:
            res = tl.zeros([C, C], tl.float32) + a[:, None] + tl.sum(bk.to(tl.float32), 1)[:, None]
        else:
            gm = tl.dot(bk, tl.trans(bk))
            if ST == 2:
                res = gm
            else:
                dec = tl.exp2(a[:, None] - a[None, :])
                mat = tl.where(rc[:, None] > rc[None, :], -gm * dec * beta[:, None], 0.0)
                if ST == 3:
                    res = mat
                else:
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
                    if ST == 4:
                        res = x
                    else:
                        for lvl in tl.static_range(0, NLEV):
                            s = SB * (2 ** lvl)
                            bi = rc // s
                            sel = (bi[:, None] == bi[None, :] + 1) & ((bi % 2 == 1)[:, None])
                            moff = tl.where(sel, mat, 0.0)
                            x = x + tl.dot(tl.dot(x.to(dt), moff.to(dt)).to(dt), x.to(dt))
                        res = x * beta[None, :]
    tl.store(x_ptr + i_bh * NC * C * C + i_c * C * C + rc[:, None] * C + rc[None, :],
             res.to(x_ptr.dtype.element_ty))


def t_us(fn, warmup=20, iters=60):
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
    except Exception as e:
        return None, repr(e)[:100]
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts) * 1000, None


def main():
    B, H, T, D = 4, 16, 1024, 128
    q, k, v, g, beta = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=42)
    BH, C = B * H, 64
    NC = triton.cdiv(T, C)
    kf = k.view(BH, T, D)
    gf, bf = g.view(BH, T).float(), beta.view(BH, T).float()
    dev = q.device
    x = torch.empty((BH, NC, C, C), device=dev, dtype=q.dtype)
    a = torch.empty((BH, T), device=dev, dtype=torch.float32)

    names = {0: "load+store      ", 1: "+cumsum         ", 2: "+gram KK^T      ",
             3: "+decay/mask     ", 4: "+fwd-subst      ", 5: "+merge (full)   "}
    for ST in range(6):
        out = []
        for NB, nw, ns in itertools.product((16, 32, 64), (4, 8), (2, 3)):
            nlev = NB.bit_length() - 1
            ker = [None]

            def f(NB=NB, nlev=nlev, nw=nw, ns=ns, ker=ker):
                ker[0] = _stage[(NC, BH)](kf, gf, bf, x, a, T, NC, D=D, C=C, NB=NB,
                                          NLEV=nlev, ST=ST, num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            out.append((us, NB, nw, ns, ker[0].n_regs, ker[0].n_spills))
            if ST < 4:
                break
        out.sort()
        for us, NB, nw, ns, nr, sp in out[:2]:
            print(f"  ST={ST} {names[ST]}: {us:7.1f} us  NB={NB:2d} nw={nw} ns={ns} "
                  f"regs={nr} spills={sp}")


if __name__ == "__main__":
    main()
