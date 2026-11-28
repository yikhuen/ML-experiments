"""Sweep attention kernel launch configs on the target GPU."""

from __future__ import annotations

import itertools

import torch

from model_new import _LOG2E, _launch_attn
from reference import get_init_inputs


def time_fn(fn, warmup=5, iters=20, inner=4):
    # `inner` back-to-back launches per timed iteration keep the GPU queue full
    # so Triton's ~20us Python launch cost does not bias the measurement.
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        for _ in range(inner):
            fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / (iters * inner)


def main():
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, max_s = get_init_inputs()
    B, S = 4, 2048
    dh = d_rope // 2
    qk_scale = (d_nope + d_rope) ** -0.5 * _LOG2E
    torch.manual_seed(0)

    # Realistic magnitudes so the softmax is in a representative regime.
    q = torch.randn(B, S, H, d_nope + d_rope, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(B, S, H, d_nope + d_v, device="cuda", dtype=torch.bfloat16) * 0.3
    k_pe = torch.randn(B, S, d_rope, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(max_s, dh, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(max_s, dh, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(B, S, H, d_v, device="cuda", dtype=torch.bfloat16)

    flops = B * H * S * S * 0.5 * 2 * ((d_nope + d_rope) + d_v)
    golden = None
    results = []
    # BLOCK_M=256 is dropped: it was never competitive (q/acc register pressure)
    # and triggers an NVGPUWarpSpecialization crash in Triton 3.9.
    for bm, bn, ws, w, st in itertools.product(
        [64, 128], [32, 64, 128], [False, True], [4, 8], [2, 3, 4, 5]
    ):
        if bm % bn != 0 or bn > bm:
            continue
        cfg = {"BLOCK_M": bm, "BLOCK_N": bn, "WARP_SPEC": ws, "num_warps": w, "num_stages": st}
        fn = lambda c=cfg: _launch_attn(q, kv, k_pe, cos, sin, out, qk_scale, cfg=c)
        try:
            fn()
            torch.cuda.synchronize()
        except Exception as exc:
            print(f"  BM={bm:<4}BN={bn:<4}ws={int(ws)} w={w} st={st}  FAIL "
                  f"{type(exc).__name__}: {str(exc)[:60]}")
            continue
        if golden is None:
            golden = out.clone()
            err = 0.0
        else:
            err = (out.float() - golden.float()).abs().max().item()
        t = time_fn(fn)
        results.append((t, bm, bn, ws, w, st, err))
        print(f"  BM={bm:<4}BN={bn:<4}ws={int(ws)} w={w} st={st}  {t*1000:7.1f} us  "
              f"{flops/t/1e9:6.1f} TFLOP/s  err={err:.2e}")

    print("\n== best ==")
    for t, bm, bn, ws, w, st, err in sorted(results)[:10]:
        print(f'  {{"BLOCK_M": {bm}, "BLOCK_N": {bn}, "WARP_SPEC": {ws}, '
              f'"num_warps": {w}, "num_stages": {st}}}  {t*1000:7.1f} us  '
              f"{flops/t/1e9:6.1f} TFLOP/s  err={err:.2e}")


if __name__ == "__main__":
    main()
