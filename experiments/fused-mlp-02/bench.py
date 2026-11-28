"""Correctness and CUDA-event latency benchmark for ModelNew vs reference Model."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from model_new import ModelNew
from reference import Model, get_init_inputs, get_inputs


def time_fn(fn, warmup: int = 15, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    assert torch.cuda.is_available(), "CUDA device required"
    device = "cuda"
    init_args = get_init_inputs()

    torch.manual_seed(0)
    ref = Model(*init_args).to(device=device, dtype=torch.bfloat16).eval()
    new = ModelNew(*init_args).to(device=device, dtype=torch.bfloat16).eval()
    new.load_state_dict(ref.state_dict())

    max_abs_err = 0.0
    max_rel_err = 0.0
    correct = True
    with torch.no_grad():
        for seed in range(5):
            torch.manual_seed(100 + seed)
            inputs = get_inputs(device=device)
            y_ref = ref(*inputs)
            y_new = new(*inputs)
            if y_new.shape != y_ref.shape or y_new.dtype != y_ref.dtype:
                correct = False
            if not torch.isfinite(y_new).all():
                correct = False
            abs_err = (y_ref.float() - y_new.float()).abs().max().item()
            rel_err = abs_err / (y_ref.float().abs().max().item() + 1e-6)
            max_abs_err = max(max_abs_err, abs_err)
            max_rel_err = max(max_rel_err, rel_err)
            if not torch.allclose(y_ref.float(), y_new.float(), atol=2e-2, rtol=2e-2):
                correct = False

        inputs = get_inputs(device=device)
        ref_ms = time_fn(lambda: ref(*inputs))
        new_ms = time_fn(lambda: new(*inputs))

    speedup = ref_ms / max(new_ms, 1e-9)
    fast_1 = bool(correct and speedup > 1.0)
    metrics = {
        "gpu": torch.cuda.get_device_name(0),
        "correct": correct,
        "max_abs_err": round(max_abs_err, 6),
        "max_rel_err": round(max_rel_err, 6),
        "ref_ms": round(ref_ms, 4),
        "new_ms": round(new_ms, 4),
        "speedup": round(speedup, 4),
        "fast_1": fast_1,
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    if not correct:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
