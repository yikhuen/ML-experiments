"""Local correctness + perf harness for ModelNew.

`reference.py` as shipped cannot execute (it feeds an fp32 tensor into a bf16 nn.Linear at
line 46, which torch rejects), so `bench.py` fails on the reference before ModelNew is even
reached. This harness holds a *corrected* copy of the reference -- identical except that the
router weight is cast to fp32, preserving the reference's evident intent of routing in fp32
-- so ModelNew can be validated and timed. Neither reference.py nor bench.py is modified.

Run:  python check.py [--seeds N] [--route-only]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model_new import ModelNew
from reference import Model, get_init_inputs, get_inputs


def ref_forward(m: Model, x: torch.Tensor, router_fp32: bool = True) -> torch.Tensor:
    """reference.Model.forward with the minimal dtype fix on the router."""
    orig_shape = x.shape
    x_flat = x.reshape(-1, m.hidden_size)

    sh = F.linear(x_flat, m.shared_w1.to(x.dtype))
    s_gate, s_up = sh.chunk(2, dim=-1)
    shared_out = F.linear(F.silu(s_gate) * s_up, m.shared_w2.to(x.dtype))

    if router_fp32:
        logits = F.linear(x_flat.float(), m.router.weight.float())
    else:
        logits = F.linear(x_flat, m.router.weight).float()
    scores = torch.sigmoid(logits)

    topk_vals, topk_idx = torch.topk(scores, m.top_k, dim=-1)
    topk_weights = (topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

    routed_out = torch.zeros_like(x_flat)
    for e in range(m.num_experts):
        for k in range(m.top_k):
            mask = topk_idx[:, k] == e
            if not mask.any():
                continue
            x_e = x_flat[mask]
            h = F.linear(x_e, m.w1[e].to(x.dtype))
            gate, up = h.chunk(2, dim=-1)
            act = F.silu(gate) * up
            y_e = F.linear(act, m.w2[e].to(x.dtype))
            routed_out[mask] += y_e * topk_weights[mask, k : k + 1]

    return (routed_out + shared_out).reshape(orig_shape)


def ref_route(m: Model, x: torch.Tensor, router_fp32: bool = True):
    x_flat = x.reshape(-1, m.hidden_size)
    if router_fp32:
        logits = F.linear(x_flat.float(), m.router.weight.float())
    else:
        logits = F.linear(x_flat, m.router.weight).float()
    scores = torch.sigmoid(logits)
    vals, idx = torch.topk(scores, m.top_k, dim=-1)
    w = (vals / (vals.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
    return w, idx


def time_fn(fn, warmup: int = 10, iters: int = 30) -> float:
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--route-seeds", type=int, default=40)
    ap.add_argument("--route-only", action="store_true")
    ap.add_argument("--no-ref-time", action="store_true")
    args = ap.parse_args()

    device = "cuda"
    init_args = get_init_inputs()
    torch.manual_seed(42)
    ref = Model(*init_args).to(device=device, dtype=torch.bfloat16).eval()
    new = ModelNew(*init_args).to(device=device, dtype=torch.bfloat16).eval()
    new.load_state_dict(ref.state_dict())

    report: dict = {}

    # ---- routing agreement: does the fused Triton router pick the same top-4 set as a
    # torch fp32 router? Discrete selection means a single disagreement blows the
    # tolerance on that row, so measure it over many inputs.
    with torch.no_grad():
        mism_tokens = 0
        mism_runs = 0
        total_tokens = 0
        max_w_err = 0.0
        for seed in range(args.route_seeds):
            torch.manual_seed(1000 + seed)
            (x,) = get_inputs(device=device)
            w_ref, idx_ref = ref_route(ref, x)
            w_new, topk_i, *_ = new._route(x.reshape(-1, ref.hidden_size).contiguous())
            t = x.shape[0]
            k = ref.top_k
            set_ref = torch.zeros((t, ref.num_experts), device=device, dtype=torch.bool)
            set_ref.scatter_(1, idx_ref, True)
            # Rebuild ModelNew's selection from its own kernel outputs.
            idx_flat = topk_i.reshape(t, k)
            set_new = torch.zeros_like(set_ref)
            set_new.scatter_(1, idx_flat.long(), True)
            bad = (set_ref != set_new).any(dim=1)
            n_bad = int(bad.sum())
            mism_tokens += n_bad
            mism_runs += int(n_bad > 0)
            total_tokens += t
            # Compare normalized weights on tokens where the sets agree.
            wr = torch.zeros_like(set_ref, dtype=torch.float32).scatter_(
                1, idx_ref, w_ref.float()
            )
            wn = torch.zeros_like(set_ref, dtype=torch.float32).scatter_(
                1, idx_flat.long(), w_new.float().reshape(t, k)
            )
            ok = ~bad
            if ok.any():
                max_w_err = max(max_w_err, (wr[ok] - wn[ok]).abs().max().item())
        report["route_seeds"] = args.route_seeds
        report["route_mismatch_tokens"] = mism_tokens
        report["route_mismatch_rate"] = mism_tokens / max(total_tokens, 1)
        report["route_runs_with_mismatch"] = mism_runs
        report["route_max_weight_err"] = max_w_err
        print(json.dumps({k: v for k, v in report.items() if k.startswith("route")}, indent=2))

    if args.route_only:
        return

    # ---- end-to-end correctness against the corrected reference
    max_abs_err = 0.0
    max_rel_fail = 0
    correct = True
    with torch.no_grad():
        for seed in range(args.seeds):
            torch.manual_seed(300 + seed)
            (x,) = get_inputs(device=device)
            y_ref = ref_forward(ref, x)
            y_new = new(x)
            assert y_new.shape == y_ref.shape and y_new.dtype == y_ref.dtype
            assert bool(torch.isfinite(y_new).all())
            d = (y_ref.float() - y_new.float()).abs()
            max_abs_err = max(max_abs_err, d.max().item())
            tol = 3.5e-2 + 3.5e-2 * y_ref.float().abs()
            fails = int((d > tol).sum())
            max_rel_fail = max(max_rel_fail, fails)
            if fails:
                correct = False
    report["correct_vs_fixed_ref"] = correct
    report["max_abs_err"] = round(max_abs_err, 6)
    report["max_elems_outside_tol"] = max_rel_fail

    # ---- timing
    torch.manual_seed(300)
    (x,) = get_inputs(device=device)
    with torch.no_grad():
        new_ms = time_fn(lambda: new(x))
        report["new_ms"] = round(new_ms, 4)
        if not args.no_ref_time:
            ref_ms = time_fn(lambda: ref_forward(ref, x), warmup=3, iters=10)
            report["ref_ms"] = round(ref_ms, 4)
            report["speedup"] = round(ref_ms / new_ms, 3)

        # stage breakdown
        xf = x.reshape(-1, ref.hidden_size).contiguous()
        report["t_shared_ms"] = round(time_fn(lambda: new._shared_expert(xf)), 4)
        report["t_route_ms"] = round(time_fn(lambda: new._route(xf)), 4)

    gflop = (
        2 * 8192 * (5632 * 2048 + 2048 * 2816)  # shared
        + 2 * 32768 * (2816 * 2048 + 2048 * 1408)  # routed
    ) / 1e9
    report["gflop"] = round(gflop, 1)
    report["achieved_tflops"] = round(gflop / report["new_ms"], 1)
    report["gpu"] = torch.cuda.get_device_name(0)

    Path(__file__).with_name("check_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
