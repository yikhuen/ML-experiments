"""Scratch probe: environment + reference-semantics sanity checks."""

from __future__ import annotations

import torch
import triton

from reference import Model, get_init_inputs, get_inputs

print("torch", torch.__version__, "triton", triton.__version__)
print("gpu", torch.cuda.get_device_name(0))
print("cap", torch.cuda.get_device_capability(0))
props = torch.cuda.get_device_properties(0)
print("SMs", props.multi_processor_count, "mem_GB", round(props.total_memory / 1e9, 1))

# Does F.linear(fp32_in, bf16_weight) work, as reference.py line 46 implies?
lin = torch.nn.Linear(2048, 16, bias=False).to("cuda", torch.bfloat16)
xf = torch.randn(8, 2048, device="cuda", dtype=torch.float32)
try:
    out = lin(xf)
    print("fp32-in/bf16-w linear OK, out dtype:", out.dtype)
except Exception as e:  # noqa: BLE001
    print("fp32-in/bf16-w linear RAISED:", type(e).__name__, e)

# Full reference forward.
torch.manual_seed(42)
ref = Model(*get_init_inputs()).to("cuda", torch.bfloat16).eval()
with torch.no_grad():
    torch.manual_seed(300)
    (x,) = get_inputs(device="cuda")
    y = ref(x)
print("ref fwd OK", y.shape, y.dtype, "finite", bool(torch.isfinite(y).all()))

# Expert load distribution for random inputs (how balanced are the 16 experts?).
with torch.no_grad():
    scores = torch.sigmoid(ref.router(x.float().to(ref.router.weight.dtype)))
    _, idx = torch.topk(scores.float(), 4, dim=-1)
    counts = torch.bincount(idx.reshape(-1), minlength=16)
print("expert counts", counts.tolist())
print("total pairs", int(counts.sum()), "max/mean", round(counts.max().item() / counts.float().mean().item(), 3))
