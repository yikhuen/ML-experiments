"""Isolate the per-iteration cost of the serial scan loop.

Variants share the exact load pattern of the real kernel so we can attribute the
~6 us/iteration to loads, to the dependent matmul chain, or to register spills.
"""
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


@triton.jit
def _k_loads(q_ptr, k_ptr, v_ptr, x_ptr, a_ptr, o_ptr, T, NC,
             D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr):
    """Loads only (no matmul, no loop-carried dependency)."""
    i_v, i_bh = tl.program_id(0), tl.program_id(1)
    rc, rd = tl.arange(0, C), tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    acc = tl.zeros([C, BV], dtype=tl.float32)
    for n in range(NC):
        off = n * C + rc
        m = off < T
        xo = i_bh * T * D + off[:, None] * D
        kk = tl.load(k_ptr + xo + rd[None, :], mask=m[:, None], other=0.0)
        vv = tl.load(v_ptr + xo + rv[None, :], mask=m[:, None], other=0.0)
        qq = tl.load(q_ptr + xo + rd[None, :], mask=m[:, None], other=0.0)
        xb = tl.load(x_ptr + i_bh * NC * C * C + n * C * C + rc[:, None] * C + rc[None, :])
        acc += vv.to(tl.float32) + tl.sum(kk.to(tl.float32), 1)[:, None] \
            + tl.sum(qq.to(tl.float32), 1)[:, None] + tl.sum(xb.to(tl.float32), 1)[:, None]
    tl.store(o_ptr + i_bh * T * D + rc[:, None] * D + rv[None, :], acc.to(o_ptr.dtype.element_ty))


@triton.jit
def _k_state1(q_ptr, k_ptr, v_ptr, x_ptr, a_ptr, o_ptr, T, NC,
              D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr):
    """One loop-carried matmul into a (D, BV) fp32 state."""
    i_v, i_bh = tl.program_id(0), tl.program_id(1)
    rc, rd = tl.arange(0, C), tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    sk = tl.zeros([D, BV], dtype=tl.float32)
    for n in range(NC):
        off = n * C + rc
        m = off < T
        xo = i_bh * T * D + off[:, None] * D
        kk = tl.load(k_ptr + xo + rd[None, :], mask=m[:, None], other=0.0)
        vv = tl.load(v_ptr + xo + rv[None, :], mask=m[:, None], other=0.0)
        sk = 0.5 * sk + tl.dot(tl.trans(kk), vv)
    tl.store(o_ptr + i_bh * T * D + rd[:, None] * D + rv[None, :], sk.to(o_ptr.dtype.element_ty))


@triton.jit
def _k_state3(q_ptr, k_ptr, v_ptr, x_ptr, a_ptr, o_ptr, T, NC,
              D: tl.constexpr, C: tl.constexpr, BV: tl.constexpr):
    """The three-matmul dependent chain of the real U + state update, no output."""
    i_v, i_bh = tl.program_id(0), tl.program_id(1)
    rc, rd = tl.arange(0, C), tl.arange(0, D)
    rv = i_v * BV + tl.arange(0, BV)
    dt = k_ptr.dtype.element_ty
    sk = tl.zeros([D, BV], dtype=tl.float32)
    for n in range(NC):
        off = n * C + rc
        m = off < T
        xo = i_bh * T * D + off[:, None] * D
        a = tl.load(a_ptr + i_bh * T + off, mask=m, other=0.0)
        xb = tl.load(x_ptr + i_bh * NC * C * C + n * C * C + rc[:, None] * C + rc[None, :])
        kk = tl.load(k_ptr + xo + rd[None, :], mask=m[:, None], other=0.0)
        vv = tl.load(v_ptr + xo + rv[None, :], mask=m[:, None], other=0.0)
        ea = tl.exp2(a)
        skd = sk.to(dt)
        u = tl.dot(xb, (vv - ea[:, None] * tl.dot(kk, skd)).to(dt))
        alast = tl.sum(tl.where(rc == C - 1, a, 0.0), 0)
        sk = tl.exp2(alast) * sk + tl.dot((tl.trans(kk) * tl.exp2(alast - a)[None, :]).to(dt),
                                          u.to(dt))
    tl.store(o_ptr + i_bh * T * D + rd[:, None] * D + rv[None, :], sk.to(o_ptr.dtype.element_ty))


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
    qf, kf, vf = q.view(BH, T, D), k.view(BH, T, D), v.view(BH, T, D)
    dev = q.device
    x = torch.zeros((BH, NC, C, C), device=dev, dtype=q.dtype)
    a = torch.zeros((BH, T), device=dev, dtype=torch.float32)
    o = torch.empty((BH, T, D), device=dev, dtype=q.dtype)

    for name, kern in [("loads-only", _k_loads), ("1 matmul ", _k_state1),
                       ("3 matmuls", _k_state3)]:
        out = []
        for BV, nw, ns in itertools.product((32, 64), (4, 8), (2, 3, 4)):
            NV = D // BV
            ker = [None]

            def f(BV=BV, NV=NV, nw=nw, ns=ns, ker=ker):
                ker[0] = kern[(NV, BH)](qf, kf, vf, x, a, o, T, NC, D=D, C=C, BV=BV,
                                        num_warps=nw, num_stages=ns)
            us, err = t_us(f)
            if err:
                continue
            out.append((us, BV, nw, ns, ker[0].n_regs, ker[0].n_spills))
        out.sort()
        for us, BV, nw, ns, nr, sp in out[:3]:
            print(f"  {name}: {us:7.1f} us ({us/NC:5.2f} us/iter)  BV={BV} nw={nw} ns={ns} "
                  f"regs={nr} spills={sp}")


if __name__ == "__main__":
    main()
