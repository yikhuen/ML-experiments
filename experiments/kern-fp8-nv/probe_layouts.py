"""Probe 1) full triton compile error, 2) exact torch._scaled_mm blockwise scale contract."""
from __future__ import annotations

import itertools
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import ref_impl  # noqa: E402

print("=" * 70)
print("PART 1: triton compile")
print("=" * 70)
try:
    import kern_triton

    M, N, K = 512, 4096, 4096
    inp = ref_impl.get_inputs(M=M, N=N, K=K, seed=1)
    out = kern_triton.gemm(*inp)
    print("triton OK", out.shape, out.dtype)
except Exception:
    traceback.print_exc()

print()
print("=" * 70)
print("PART 2: _scaled_mm full error message")
print("=" * 70)
a = torch.randn(256, 512, device="cuda").to(torch.float8_e4m3fn)
b = torch.randn(384, 512, device="cuda").to(torch.float8_e4m3fn)
try:
    torch._scaled_mm(
        a,
        b.t(),
        scale_a=torch.ones(256, 4, device="cuda"),
        scale_b=torch.ones(3, 4, device="cuda"),
        out_dtype=torch.bfloat16,
    )
except Exception as e:
    print(str(e))

print()
print("=" * 70)
print("PART 3: blockwise layout search (M=256,N=384,K=512 -> non-square, unambiguous)")
print("=" * 70)
M, N, K = 256, 384, 512
a_fp8, s_a, b_fp8, s_b = ref_impl.get_inputs(M=M, N=N, K=K, seed=7)
ref = ref_impl.Model().cuda().eval()
with torch.no_grad():
    out_ref = ref(a_fp8, s_a, b_fp8, s_b).float()
print("s_a", tuple(s_a.shape), "s_b", tuple(s_b.shape))


def colmajor(t):
    """same logical shape, column-major strides"""
    return t.t().contiguous().t()


a_cands = {
    "sa_rowmajor(M,KB)": s_a.contiguous(),
    "sa_colmajor(M,KB)": colmajor(s_a),
    "sa_T_rowmajor(KB,M)": s_a.t().contiguous(),
    "sa_T_colmajor(KB,M)": colmajor(s_a.t().contiguous()),
}
b_cands = {
    "sb(NB,KB)row": s_b.contiguous(),
    "sb(NB,KB)col": colmajor(s_b),
    "sb(KB,NB)row": s_b.t().contiguous(),
    "sb(KB,NB)col": colmajor(s_b.t().contiguous()),
}

bt = b_fp8.t()  # (K, N) col-major view
best = []
for (an, av), (bn, bv) in itertools.product(a_cands.items(), b_cands.items()):
    try:
        o = torch._scaled_mm(a_fp8, bt, scale_a=av, scale_b=bv, out_dtype=torch.bfloat16)
        of = o.float()
        rel = float(((of - out_ref).norm() / (out_ref.norm() + 1e-6)).item())
        cos = float(
            torch.nn.functional.cosine_similarity(of.flatten(), out_ref.flatten(), dim=0).item()
        )
        flag = "<<< MATCH" if rel < 0.02 else ""
        print(f"  {an:24} x {bn:16} rel_l2={rel:9.5f} cos={cos:10.6f} {flag}")
        best.append((rel, an, bn))
    except Exception as e:
        print(f"  {an:24} x {bn:16} FAIL {str(e)[:80].replace(chr(10), ' ')}")

if best:
    best.sort()
    print("\nBEST:", best[0])
