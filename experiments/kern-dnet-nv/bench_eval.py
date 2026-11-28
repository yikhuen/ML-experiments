"""READ-ONLY Correctness & H100 Benchmark Harness for Gated DeltaNet Kernel.
DO NOT MODIFY THIS FILE.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import kernel_new
import ref_impl


def bench_ms(fn, inputs, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*inputs)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return float(statistics.median(times))


def main() -> None:
    ref = ref_impl.Model().cuda().eval()
    cand = kernel_new.ModelNew().cuda().eval()

    # Correctness across 3 shapes & seeds (including non-multiple-of-64 T=300!)
    test_shapes = [
        (2, 4, 256, 64, 1),
        (2, 8, 300, 128, 2),
        (4, 16, 1024, 128, 3),
    ]
    max_abs = 0.0
    max_rel = 0.0
    all_ok = True
    details = []
    with torch.no_grad():
        for B, H, T, D, seed in test_shapes:
            inp = ref_impl.get_inputs(B=B, H=H, T=T, D=D, seed=seed)
            out_ref = ref(*inp)
            out_cand = cand(*inp)
            assert out_cand.shape == out_ref.shape and out_cand.dtype == out_ref.dtype, (
                f"Shape/dtype mismatch: {out_cand.shape}/{out_cand.dtype} vs {out_ref.shape}/{out_ref.dtype}"
            )
            diff = (out_cand.float() - out_ref.float()).abs()
            ma = float(diff.max().item())
            mr = float((diff / (out_ref.float().abs() + 1e-3)).mean().item())
            ok = bool(torch.isfinite(out_cand).all().item() and ma <= 2.5e-2 and mr <= 2e-2)
            max_abs = max(max_abs, ma)
            max_rel = max(max_rel, mr)
            all_ok = all_ok and ok
            details.append({"shape": [B, H, T, D], "max_abs": round(ma, 6), "mean_rel": round(mr, 6), "ok": ok})

        bench_inp = ref_impl.get_inputs(B=4, H=16, T=1024, D=128, seed=42)
        ref_ms = bench_ms(ref, bench_inp, warmup=2, iters=6)
        new_ms = bench_ms(cand, bench_inp, warmup=5, iters=20)
        speedup = ref_ms / max(new_ms, 1e-6)

    metrics = {
        "task": "kb_deltanet",
        "gpu": torch.cuda.get_device_name(0),
        "correct": all_ok,
        "max_abs_err": round(max_abs, 6),
        "mean_rel_err": round(max_rel, 6),
        "ref_ms": round(ref_ms, 4),
        "new_ms": round(new_ms, 4),
        "speedup": round(speedup, 3),
        "fast_1": bool(all_ok and speedup > 1.0),
        "shapes": details,
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
