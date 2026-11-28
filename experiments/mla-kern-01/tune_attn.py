"""Sweep MLA attention kernel variants on H100 and report correctness + TFLOP/s."""

from __future__ import annotations

import itertools
import sys

import torch

from attn_variants import run_ptr, run_tma
from mla_kernels import mla_attention


def t(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    B, S, H, dn, dp, dv = 4, 2048, 16, 128, 64, 128
    dqk = dn + dp
    dev, dt = "cuda", torch.bfloat16
    scale = dqk ** -0.5
    flops = B * H * S * S * (dqk + dv)
    torch.manual_seed(0)

    q = torch.randn(B, S, H, dqk, device=dev, dtype=dt)
    kv = torch.randn(B, S, H, dn + dv, device=dev, dtype=dt)
    kpe = torch.randn(B, S, dp, device=dev, dtype=dt)
    cosf = torch.randn(S, dp, device=dev, dtype=dt) * 0.5
    sinf = torch.randn(S, dp, device=dev, dtype=dt) * 0.5
    out = torch.empty(B, S, H, dv, device=dev, dtype=dt)

    ref = mla_attention(q, kv, kpe, cosf, sinf, H, dn, dp, dv, scale).clone()
    base = t(lambda: mla_attention(q, kv, kpe, cosf, sinf, H, dn, dp, dv, scale, out=out))
    print(f"{'variant':46s} {'ms':>8s} {'TFLOP/s':>9s} {'maxerr':>9s}")
    print(f"{'current (mla_kernels, autotuned)':46s} {base:8.4f} {flops / base / 1e9:9.1f} {0.0:9.5f}")

    results = []
    tiles = [tuple(int(v) for v in a.split(",")) for a in sys.argv[1:]] or \
        [(128, 64), (128, 128), (64, 64), (256, 64)]
    grid = list(itertools.product(
        ["ptr", "tma"],            # loader
        tiles,
        [False, True],             # warp specialize
        [True, False],             # m-major grid (L2 locality) vs bh-major LPT
        [4, 8],                    # num_warps
        [3],                       # num_stages
    ))
    for loader, (bm, bn), ws, mm, w, st in grid:
        if bn > bm:
            continue
        fn = run_ptr if loader == "ptr" else run_tma
        label = f"{loader} bm{bm} bn{bn} ws{int(ws)} {'mmaj' if mm else 'bhmaj'} w{w} s{st}"
        try:
            out.zero_()
            fn(q, kv, kpe, cosf, sinf, out, H, dn, dp, dv, scale, bm, bn, ws, mm, w, st)
            torch.cuda.synchronize()
            err = (out.float() - ref.float()).abs().max().item()
            if err > 2e-2:
                print(f"{label:46s} {'MISMATCH':>8s} {'':>9s} {err:9.5f}")
                continue
            ms = t(lambda: fn(q, kv, kpe, cosf, sinf, out, H, dn, dp, dv, scale,
                              bm, bn, ws, mm, w, st))
            results.append((ms, label, err))
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:60]}"
            print(f"{label:46s} {'FAIL':>8s}  {msg}", flush=True)
            continue
        print(f"{label:46s} {ms:8.4f} {flops / ms / 1e9:9.1f} {err:9.5f}", flush=True)

    print("\n=== top 12 ===")
    for ms, label, err in sorted(results)[:12]:
        print(f"{label:46s} {ms:8.4f} {flops / ms / 1e9:9.1f} {err:9.5f}")
    if results:
        best = sorted(results)[0]
        print(f"\nbest {best[1]}: {best[0]:.4f} ms vs current {base:.4f} ms "
              f"({base / best[0]:.3f}x)")


if __name__ == "__main__":
    sys.exit(main())
