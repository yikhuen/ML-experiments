"""Scratch probe: baseline timing + router dtype/numerics facts."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import _compat

_compat.install()

from reference import Model, get_init_inputs, get_inputs

torch.manual_seed(42)
dev = "cuda"
ref = Model(*get_init_inputs()).to(device=dev, dtype=torch.bfloat16).eval()

print("router.weight dtype:", ref.router.weight.dtype)
x = get_inputs(device=dev)[0]
with torch.no_grad():
    logits = ref.router(x.float())
print("logits dtype:", logits.dtype, logits.shape)

# does F.linear(fp32, bf16) promote? what does it equal?
with torch.no_grad():
    a = F.linear(x.float(), ref.router.weight.float())
    print("max|router(x.float()) - fp32 linear| =", (logits - a).abs().max().item())

# top-4 gap statistics (risk of index mismatch under tiny numeric drift)
with torch.no_grad():
    gaps = []
    for seed in range(5):
        torch.manual_seed(300 + seed)
        xx = get_inputs(device=dev)[0]
        s = torch.sigmoid(ref.router(xx.float()))
        v, _ = torch.topk(s, 5, dim=-1)
        gaps.append((v[:, 3] - v[:, 4]))
    g = torch.cat(gaps)
    print("min top4/top5 gap:", g.min().item(), " #<1e-6:", (g < 1e-6).sum().item())

# expert load distribution
with torch.no_grad():
    torch.manual_seed(300)
    xx = get_inputs(device=dev)[0]
    s = torch.sigmoid(ref.router(xx.float()))
    _, idx = torch.topk(s, 4, dim=-1)
    print("expert counts:", torch.bincount(idx.reshape(-1), minlength=16).tolist())


def time_fn(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


with torch.no_grad():
    print("ref ms:", time_fn(lambda: ref(x)))

    # cuBLAS roofline probes
    W = torch.randn(5632, 2048, device=dev, dtype=torch.bfloat16)
    print("shared gemm1 ms:", time_fn(lambda: F.linear(x, W)))
    h = torch.randn(8192, 2816, device=dev, dtype=torch.bfloat16)
    W2 = torch.randn(2048, 2816, device=dev, dtype=torch.bfloat16)
    print("shared gemm2 ms:", time_fn(lambda: F.linear(h, W2)))

    # bmm roofline for routed part: 16 x (2048 tok) x ...
    A = torch.randn(16, 2048, 2048, device=dev, dtype=torch.bfloat16)
    B1 = torch.randn(16, 2048, 2816, device=dev, dtype=torch.bfloat16)
    print("routed bmm1 ms:", time_fn(lambda: torch.bmm(A, B1)))
    A2 = torch.randn(16, 2048, 1408, device=dev, dtype=torch.bfloat16)
    B2 = torch.randn(16, 1408, 2048, device=dev, dtype=torch.bfloat16)
    print("routed bmm2 ms:", time_fn(lambda: torch.bmm(A2, B2)))
    print("has _grouped_mm:", hasattr(torch, "_grouped_mm"))
