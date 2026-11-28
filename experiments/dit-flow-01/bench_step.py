"""Throughput diagnostics for one training micro-step per resolution (synthetic data, default model).

    python experiments/dit-flow-01/bench_step.py [--profile] [--compile]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import RES_ID, RESOLUTIONS, ModelConfig, TrainConfig  # noqa: E402
from flow import interpolate, sample_t  # noqa: E402
from model import MMDiT  # noqa: E402

DEV = torch.device("cuda")
L_TXT = 24


def inputs(r, B, mc):
    x0 = torch.randn(B, 3, r, r, device=DEV)
    t = sample_t(B, r, DEV)
    xt, v = interpolate(x0, torch.randn_like(x0), t)
    tok = torch.randn(B, L_TXT, mc.text_dim, device=DEV)
    mask = torch.zeros(B, L_TXT, dtype=torch.bool, device=DEV)
    mask[:, :14] = True
    pooled = torch.randn(B, mc.pooled_dim, device=DEV)
    rid = torch.full((B,), RES_ID[r], device=DEV, dtype=torch.long)
    return xt, t, tok, mask, pooled, rid, v


def fwd_bwd(model, inp):
    xt, t, tok, mask, pooled, rid, v = inp
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        pred = model(xt, t, tok, mask, pooled, rid)
    loss = F.mse_loss(pred.float(), v) * 0.25
    loss.backward()
    return loss.detach()


def time_ms(fn, iters=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters, (time.perf_counter() - t0) * 1e3 / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.enable_math_sdp(False)
    mc, tc = ModelConfig(), TrainConfig()
    model = MMDiT(mc).to(DEV)
    # open the zero-init gates so the benchmark exercises realistic numerics
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 1e-2)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    out = {}

    inps = {r: inputs(r, tc.micro_bs[r], mc) for r in RESOLUTIONS}
    for r in RESOLUTIONS:
        gpu, wall = time_ms(lambda: fwd_bwd(model, inps[r]))
        out[f"eager_{r}"] = {"gpu_ms": gpu, "wall_ms": wall}
        print(f"eager   {r:3d}px: {gpu:7.1f} ms gpu-timeline  {wall:7.1f} ms wall", flush=True)

    # CUDA graph: one capture per resolution, shared pool, grads accumulate into static .grad
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            for r in tc.micro_step_order:
                fwd_bwd(model, inps[r])
    torch.cuda.current_stream().wait_stream(s)
    graphs, pool = {}, None
    t0 = time.perf_counter()
    for r in tc.micro_step_order:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            fwd_bwd(model, inps[r])
        pool = g.pool()
        graphs[r] = g
    out["graph_capture_s"] = time.perf_counter() - t0
    for r in RESOLUTIONS:
        gpu, wall = time_ms(graphs[r].replay)
        out[f"graph_{r}"] = {"gpu_ms": gpu, "wall_ms": wall}
        print(f"graphed {r:3d}px: {gpu:7.1f} ms gpu-timeline  {wall:7.1f} ms wall", flush=True)
    print(f"graph capture {out['graph_capture_s']:.1f}s, mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    # attention alone at 512: masked (mem-efficient kernel) vs unmasked (flash)
    B, H, N, hd = 8, 8, 4096 + L_TXT, 64
    q, k, v = (torch.randn(B, H, N, hd, device=DEV, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    km = torch.ones(B, 1, 1, N, dtype=torch.bool, device=DEV)
    km[..., 14:L_TXT] = False

    def att(mask):
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o.sum().backward()

    for name, m in [("masked", km), ("unmasked", None)]:
        gpu, _ = time_ms(lambda: att(m))
        out[f"sdpa512_{name}_ms"] = gpu
        print(f"sdpa 512 fwd+bwd {name:8s}: {gpu:.2f} ms/layer (x12 layers = {12 * gpu:.1f} ms)")

    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        for r in (512, 64):
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    graphs[r].replay() if False else fwd_bwd(model, inps[r])
                torch.cuda.synchronize()
            print(f"--- top CUDA kernels @ {r}px (3 eager micro-steps)")
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=70))

    if args.compile:
        t0 = time.perf_counter()
        for blk in model.blocks:
            blk.compile(dynamic=False)
        for r in (512,):
            fwd_bwd(model, inps[r])
            torch.cuda.synchronize()
            out[f"compile_first_{r}_s"] = time.perf_counter() - t0
            print(f"regional compile, first {r}px fwd+bwd: {out[f'compile_first_{r}_s']:.1f}s", flush=True)
            gpu, wall = time_ms(lambda: fwd_bwd(model, inps[r]), iters=10)
            out[f"compiled_eager_{r}"] = {"gpu_ms": gpu, "wall_ms": wall}
            print(f"compiled {r:3d}px: {gpu:7.1f} ms gpu-timeline  {wall:7.1f} ms wall")

    (HERE / "bench_step.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
