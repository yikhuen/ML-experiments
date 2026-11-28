"""Isolate what costs time inside the fused norm+rope kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from model_new import _NORM_CFG, _launch_norm_rope, _rope_pair
from reference import get_init_inputs


def time_fn(fn, warmup=10, iters=50):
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


@triton.jit
def _copy_only(AB, QN, CKV, KPE, ab_s, qn_s, ckv_s, kpe_s,
               R_Q: tl.constexpr, R_KV: tl.constexpr, OFF_KV: tl.constexpr,
               OFF_PE: tl.constexpr, D_ROPE: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    """Memory floor: same loads/stores, zero arithmetic, no reduction."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    ab = AB + rows[:, None] * ab_s
    oq = tl.arange(0, R_Q)
    ok = tl.arange(0, R_KV)
    orr = tl.arange(0, D_ROPE)
    tl.store(QN + rows[:, None] * qn_s + oq[None, :], tl.load(ab + oq[None, :]))
    tl.store(CKV + rows[:, None] * ckv_s + ok[None, :], tl.load(ab + (OFF_KV + ok)[None, :]))
    tl.store(KPE + rows[:, None] * kpe_s + orr[None, :], tl.load(ab + (OFF_PE + orr)[None, :]))


@triton.jit
def _norm_only(AB, W, OUT, ab_s, o_s, OFF: tl.constexpr, R: tl.constexpr,
               BLOCK_ROWS: tl.constexpr, eps):
    """One RMSNorm group: load + dim-1 reduction + scale + store."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    o = tl.arange(0, R)
    x = tl.load(AB + rows[:, None] * ab_s + (OFF + o)[None, :]).to(tl.float32)
    w = tl.load(W + o).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 1) / R + eps)
    tl.store(OUT + rows[:, None] * o_s + o[None, :], (x * r[:, None] * w[None, :]).to(tl.bfloat16))


@triton.jit
def _scale_only(AB, W, OUT, ab_s, o_s, OFF: tl.constexpr, R: tl.constexpr,
                BLOCK_ROWS: tl.constexpr, eps):
    """Same traffic as _norm_only but with the row reduction removed."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    o = tl.arange(0, R)
    x = tl.load(AB + rows[:, None] * ab_s + (OFF + o)[None, :]).to(tl.float32)
    w = tl.load(W + o).to(tl.float32)
    tl.store(OUT + rows[:, None] * o_s + o[None, :], (x * w[None, :]).to(tl.bfloat16))


@triton.jit
def _rope_only(AB, COS, SIN, KPE, ab_s, kpe_s, cos_s, seqlen,
               OFF_PE: tl.constexpr, D_HALF: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    oh = tl.arange(0, D_HALF)
    pos = rows % seqlen
    pe = AB + rows[:, None] * ab_s + OFF_PE
    x1 = tl.load(pe + (2 * oh)[None, :]).to(tl.float32)
    x2 = tl.load(pe + (2 * oh + 1)[None, :]).to(tl.float32)
    c = tl.load(COS + pos[:, None] * cos_s + oh[None, :]).to(tl.float32)
    s = tl.load(SIN + pos[:, None] * cos_s + oh[None, :]).to(tl.float32)
    o1, o2 = _rope_pair(x1, x2, c, s)
    kp = KPE + rows[:, None] * kpe_s
    tl.store(kp + oh[None, :], o1)
    tl.store(kp + (D_HALF + oh)[None, :], o2)


def main():
    d_model, H, r_q, r_kv, d_nope, d_rope, d_v, max_s = get_init_inputs()
    B, S = 4, 2048
    m = B * S
    dh = d_rope // 2
    torch.manual_seed(0)
    ab = torch.randn(m, r_q + r_kv + d_rope, device="cuda", dtype=torch.bfloat16)
    wq = torch.randn(r_q, device="cuda", dtype=torch.bfloat16)
    wkv = torch.randn(r_kv, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(max_s, dh, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(max_s, dh, device="cuda", dtype=torch.bfloat16)
    q_lat = torch.empty(m, r_q, device="cuda", dtype=torch.bfloat16)
    kv_lat = torch.empty(m, r_kv, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.empty(B, S, d_rope, device="cuda", dtype=torch.bfloat16)

    print(f"{'variant':<46} {'us':>8}")

    def show(name, fn):
        fn()
        torch.cuda.synchronize()
        print(f"  {name:<44} {time_fn(fn)*1000:8.1f}")

    show("fused norm+rope (current)", lambda: _launch_norm_rope(
        ab, wq, wkv, cos, sin, q_lat, kv_lat, k_pe, S, 1e-6))

    for br, w in [(1, 4), (4, 4), (8, 8)]:
        show(f"copy_only ROWS={br} w={w}", lambda br=br, w=w: _copy_only[(triton.cdiv(m, br),)](
            ab, q_lat, kv_lat, k_pe, ab.stride(0), q_lat.stride(0), kv_lat.stride(0), k_pe.stride(1),
            R_Q=r_q, R_KV=r_kv, OFF_KV=r_q, OFF_PE=r_q + r_kv, D_ROPE=d_rope,
            BLOCK_ROWS=br, num_warps=w))

    for br, w in [(1, 4), (4, 4), (8, 8)]:
        show(f"norm_only(q) ROWS={br} w={w}", lambda br=br, w=w: _norm_only[(triton.cdiv(m, br),)](
            ab, wq, q_lat, ab.stride(0), q_lat.stride(0), OFF=0, R=r_q,
            BLOCK_ROWS=br, eps=1e-6, num_warps=w))

    for br, w in [(1, 4), (4, 4)]:
        show(f"scale_only(q, no reduce) ROWS={br} w={w}",
             lambda br=br, w=w: _scale_only[(triton.cdiv(m, br),)](
                 ab, wq, q_lat, ab.stride(0), q_lat.stride(0), OFF=0, R=r_q,
                 BLOCK_ROWS=br, eps=1e-6, num_warps=w))

    for br, w in [(4, 4), (16, 4)]:
        show(f"rope_only ROWS={br} w={w}", lambda br=br, w=w: _rope_only[(triton.cdiv(m, br),)](
            ab, cos, sin, k_pe, ab.stride(0), k_pe.stride(1), cos.stride(0), S,
            OFF_PE=r_q + r_kv, D_HALF=dh, BLOCK_ROWS=br, num_warps=w))


if __name__ == "__main__":
    main()
