"""READ-ONLY Correctness & H100 Benchmark Harness for Fused Causal Conv + Selective Scan + Gated RMSNorm.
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
    torch.manual_seed(0)
    ref = ref_impl.Model(d_model=512, d_state=16, conv_k=4).cuda().eval()
    cand = kernel_new.ModelNew(d_model=512, d_state=16, conv_k=4).cuda().eval()
    cand.load_state_dict(ref.state_dict())

    test_shapes = [
        (2, 128, 512, 16, 1),
        (4, 333, 512, 16, 2),
        (8, 1024, 512, 16, 3),
    ]
    all_ok = True
    max_abs = 0.0
    max_rel = 0.0
    details = []
    with torch.no_grad():
        for B, L, D, N, seed in test_shapes:
            inp = ref_impl.get_inputs(B=B, L=L, D=D, N=N, seed=seed)
            out_ref = ref(*inp)
            out_cand = cand(*inp)
            assert out_cand.shape == out_ref.shape and out_cand.dtype == out_ref.dtype
            diff = (out_cand.float() - out_ref.float()).abs()
            ma = float(diff.max().item())
            mr = float((diff / (out_ref.float().abs() + 1e-3)).mean().item())
            ok = bool(torch.isfinite(out_cand).all().item() and ma <= 2.5e-2 and mr <= 1.5e-2)
            all_ok = all_ok and ok
            max_abs = max(max_abs, ma)
            max_rel = max(max_rel, mr)
            details.append({"shape": [B, L, D, N], "max_abs": round(ma, 6), "mean_rel": round(mr, 6), "ok": ok})

        bench_inp = ref_impl.get_inputs(B=8, L=1024, D=512, N=16, seed=42)
        ref_ms = bench_ms(ref, bench_inp, warmup=2, iters=6)
        new_ms = bench_ms(cand, bench_inp, warmup=5, iters=20)
        speedup = ref_ms / max(new_ms, 1e-6)

    metrics = {
        "task": "kb_l3_conv_ssm",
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
