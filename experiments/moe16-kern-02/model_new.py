"""Optimized DeepSeek-V3 style Fine-Grained Top-4 Sparse MoE + Shared Expert (H100 / Triton).

Pipeline (7 Triton kernels, no host<->device syncs anywhere in forward):

  1. _router_topk_kernel     fused router GEMM (bf16 in, fp32 accum) + sigmoid + top-4
                             + weight normalization + per-expert histogram
  2. _moe_align_kernel       per-expert padded row offsets + padded-block -> expert map
  3. _moe_scatter_kernel     counting-sort scatter of the T*K (token, slot) pairs into
                             expert-contiguous order
  4. _grouped_gemm1_swiglu   grouped  x[tok] @ w1[e].T  with fused SwiGLU epilogue
                             (gate/up computed in the same program, so the 2*I wide
                             hidden tensor is never materialized)
  5. _grouped_gemm2_kernel   grouped  act @ w2[e].T  with fused routing-weight scaling,
                             scattered back to (token, slot) order
  6. _dense_gemm1_swiglu     shared expert  x @ shared_w1.T  + fused SwiGLU
  7. _combine_kernel         sum of the top-4 partials + shared expert output

Numerics / determinism notes:
  * The router GEMM multiplies bf16 values with fp32 accumulation. bf16*bf16 products are
    exact in fp32, so this is equivalent to an fp32 GEMM of the bf16 inputs up to
    accumulation order -- i.e. it matches the reference's intent of routing in fp32,
    without paying for an fp32 copy of x.
  * Results are bitwise deterministic run-to-run: no atomics touch the output. The only
    atomics are integer histogram/cursor counters, and a (token, slot) pair's numerical
    result does not depend on where in the permutation it lands.
  * GEMM epilogues keep fp32 all the way through SwiGLU and the routing-weight scale,
    so this is *more* accurate than the reference (which round-trips the hidden tensor
    and the per-expert partials through bf16). See ROUND_HIDDEN_TO_BF16 below.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# ---------------------------------------------------------------------------------------
# Tuning knobs (env-overridable so bench variants can be compared without editing code).
# ---------------------------------------------------------------------------------------

# Block rows per expert group. Each expert's row count is padded up to a multiple of this,
# so GEMM tiles never straddle two experts.
GROUP_BLOCK_M = int(os.environ.get("MOE_GROUP_BLOCK_M", "64"))

# If 1, round the SwiGLU inputs / routed partials through bf16 exactly like the reference
# does. Off by default: keeping fp32 is strictly more accurate and marginally faster.
ROUND_HIDDEN_TO_BF16 = os.environ.get("MOE_ROUND_HIDDEN", "0") == "1"

# If 1, compute the router logits with cuBLAS fp32 instead of the fused Triton kernel.
# Slower (needs an fp32 copy of x) but reproduces a torch fp32 reference's logits bit for
# bit, which removes any chance of a top-4 tie-break disagreeing with the reference.
EXACT_ROUTER_LOGITS = os.environ.get("MOE_EXACT_ROUTER", "0") == "1"

# If 1, use cuBLAS (torch.mm) for the shared expert's first GEMM + a separate SwiGLU pass
# instead of the fused Triton kernel.
SHARED_USE_CUBLAS = os.environ.get("MOE_SHARED_CUBLAS", "0") == "1"


# ---------------------------------------------------------------------------------------
# 1. Fused router: GEMM + sigmoid + top-k + normalize + histogram
# ---------------------------------------------------------------------------------------


@triton.jit
def _router_topk_kernel(
    x_ptr,
    w_ptr,
    topk_w_ptr,
    topk_i_ptr,
    counts_ptr,
    n_tokens,
    hidden,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
):
    pid = tl.program_id(0)
    m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < n_tokens
    e_offs = tl.arange(0, N_EXPERTS)

    acc = tl.zeros((BLOCK_M, N_EXPERTS), dtype=tl.float32)
    for k0 in range(0, hidden, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < hidden
        a = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_ptr + e_offs[None, :] * stride_wn + k_offs[:, None] * stride_wk,
            mask=k_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32)

    # sigmoid is strictly monotonic, so top-k by score == top-k by logit; computing it in
    # fp32 here matches the reference's torch.sigmoid(...).float() path.
    scores = 1.0 / (1.0 + tl.exp(-acc))

    # Iterative top-k over the (small) expert axis.
    remaining = scores
    wsum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        val = tl.max(remaining, axis=1)
        idx = tl.argmax(remaining, axis=1)
        wsum += val
        tl.store(topk_w_ptr + m_offs * TOP_K + j, val, mask=m_mask)
        tl.store(topk_i_ptr + m_offs * TOP_K + j, idx.to(tl.int32), mask=m_mask)
        remaining = tl.where(e_offs[None, :] == idx[:, None], float("-inf"), remaining)

    # Normalize (matching the reference's `vals / (vals.sum() + 1e-6)` then cast to bf16),
    # overwriting the raw scores stored above.
    inv = 1.0 / (wsum + 1e-6)
    for j in tl.static_range(TOP_K):
        val = tl.load(topk_w_ptr + m_offs * TOP_K + j, mask=m_mask, other=0.0)
        tl.store(topk_w_ptr + m_offs * TOP_K + j, val * inv, mask=m_mask)

    # Per-program histogram, then one atomic per expert (instead of one per selection).
    for e in tl.static_range(N_EXPERTS):
        local = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for j in tl.static_range(TOP_K):
            idx = tl.load(topk_i_ptr + m_offs * TOP_K + j, mask=m_mask, other=-1)
            local += tl.where(idx == e, 1, 0).to(tl.int32)
        total = tl.sum(local, axis=0)
        tl.atomic_add(counts_ptr + e, total)


# ---------------------------------------------------------------------------------------
# 2. Alignment: padded per-expert offsets + block -> expert map
# ---------------------------------------------------------------------------------------


@triton.jit
def _moe_align_kernel(
    counts_ptr,
    row_start_ptr,
    block_expert_ptr,
    max_blocks,
    BLOCK_M: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-program kernel: N_EXPERTS is tiny, so this is a few microseconds."""
    e_offs = tl.arange(0, N_EXPERTS)
    counts = tl.load(counts_ptr + e_offs)
    padded = ((counts + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    n_blocks = padded // BLOCK_M

    # Exclusive scan -> first padded row / first block index of each expert.
    row_start = tl.cumsum(padded, axis=0) - padded
    blk_start = row_start // BLOCK_M
    tl.store(row_start_ptr + e_offs, row_start)

    total_blocks = tl.sum(n_blocks, axis=0)

    # block_expert[b] = max{ e : blk_start[e] <= b }, or -1 past the end. Experts with zero
    # blocks share a blk_start with their successor and are correctly never selected.
    b_offs = tl.arange(0, BLOCK_B)
    le = (b_offs[:, None] >= blk_start[None, :]).to(tl.int32)
    owner = tl.sum(le, axis=1) - 1
    owner = tl.where(b_offs < total_blocks, owner, -1)
    tl.store(block_expert_ptr + b_offs, owner, mask=b_offs < max_blocks)


# ---------------------------------------------------------------------------------------
# 3. Scatter: counting sort of (token, slot) pairs into expert-contiguous order
# ---------------------------------------------------------------------------------------


@triton.jit
def _moe_scatter_kernel(
    topk_i_ptr,
    row_start_ptr,
    cursor_ptr,
    sorted_pair_ptr,
    n_pairs,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    e = tl.load(topk_i_ptr + offs, mask=mask, other=0)
    rank = tl.atomic_add(cursor_ptr + e, 1, mask=mask)
    base = tl.load(row_start_ptr + e, mask=mask, other=0)
    tl.store(sorted_pair_ptr + base + rank, offs.to(tl.int32), mask=mask)


# ---------------------------------------------------------------------------------------
# 4. Grouped GEMM 1 + fused SwiGLU
# ---------------------------------------------------------------------------------------


def _gemm1_configs():
    return [
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bn, bk, w, s in [
            (128, 64, 8, 4),
            (128, 64, 4, 4),
            (128, 128, 8, 3),
            (64, 64, 4, 4),
            (256, 64, 8, 3),
            (128, 32, 4, 5),
        ]
    ]


@triton.autotune(configs=_gemm1_configs(), key=["inter", "hidden", "max_rows"])
@triton.jit
def _grouped_gemm1_swiglu(
    x_ptr,
    w1_ptr,
    act_ptr,
    sorted_pair_ptr,
    block_expert_ptr,
    row_start_ptr,
    counts_ptr,
    inter,
    hidden,
    max_rows,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_am,
    stride_an,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROUND_HIDDEN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert = tl.load(block_expert_ptr + pid_m)
    if expert < 0:
        return

    row_start = tl.load(row_start_ptr + expert)
    count = tl.load(counts_ptr + expert)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = (rows - row_start) < count
    pair = tl.load(sorted_pair_ptr + rows, mask=valid, other=0)
    tok = pair // TOP_K

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < inter

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_row = x_ptr + tok[:, None] * stride_xm
    w_gate = w1_ptr + expert * stride_we + n_offs[None, :] * stride_wn
    w_up = w1_ptr + expert * stride_we + (n_offs + inter)[None, :] * stride_wn

    for k0 in range(0, hidden, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < hidden
        a = tl.load(
            x_row + k_offs[None, :] * stride_xk,
            mask=valid[:, None] & k_mask[None, :],
            other=0.0,
        )
        kw = k_offs[:, None] * stride_wk
        bg = tl.load(w_gate + kw, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        bu = tl.load(w_up + kw, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc_gate += tl.dot(a, bg, out_dtype=tl.float32)
        acc_up += tl.dot(a, bu, out_dtype=tl.float32)

    if ROUND_HIDDEN:
        acc_gate = acc_gate.to(tl.bfloat16).to(tl.float32)
        acc_up = acc_up.to(tl.bfloat16).to(tl.float32)

    # SwiGLU: silu(gate) * up. exp(-g) overflowing to inf yields 0, matching silu(-large).
    act = (acc_gate / (1.0 + tl.exp(-acc_gate))) * acc_up

    tl.store(
        act_ptr + rows[:, None] * stride_am + n_offs[None, :] * stride_an,
        act.to(act_ptr.dtype.element_ty),
        mask=valid[:, None] & n_mask[None, :],
    )


# ---------------------------------------------------------------------------------------
# 5. Grouped GEMM 2 + fused routing-weight scale + unpermute
# ---------------------------------------------------------------------------------------


def _gemm2_configs():
    return [
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bn, bk, w, s in [
            (128, 64, 8, 4),
            (256, 64, 8, 3),
            (128, 128, 8, 3),
            (128, 64, 4, 4),
            (64, 128, 4, 4),
            (256, 32, 8, 4),
        ]
    ]


@triton.autotune(configs=_gemm2_configs(), key=["hidden", "inter", "max_rows"])
@triton.jit
def _grouped_gemm2_kernel(
    act_ptr,
    w2_ptr,
    y_ptr,
    topk_w_ptr,
    sorted_pair_ptr,
    block_expert_ptr,
    row_start_ptr,
    counts_ptr,
    hidden,
    inter,
    max_rows,
    stride_am,
    stride_ak,
    stride_we,
    stride_wn,
    stride_wk,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert = tl.load(block_expert_ptr + pid_m)
    if expert < 0:
        return

    row_start = tl.load(row_start_ptr + expert)
    count = tl.load(counts_ptr + expert)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = (rows - row_start) < count
    pair = tl.load(sorted_pair_ptr + rows, mask=valid, other=0)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < hidden

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a_row = act_ptr + rows[:, None] * stride_am
    w_base = w2_ptr + expert * stride_we + n_offs[None, :] * stride_wn

    for k0 in range(0, inter, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < inter
        a = tl.load(
            a_row + k_offs[None, :] * stride_ak,
            mask=valid[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + k_offs[:, None] * stride_wk,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32)

    scale = tl.load(topk_w_ptr + pair, mask=valid, other=0.0).to(tl.float32)
    acc = acc * scale[:, None]

    # Scatter straight back to (token, slot) order: row `pair` of a (n_tokens*TOP_K, hidden)
    # buffer, so the combine kernel reads each token's TOP_K partials contiguously.
    tl.store(
        y_ptr + pair[:, None] * stride_ym + n_offs[None, :] * stride_yn,
        acc.to(y_ptr.dtype.element_ty),
        mask=valid[:, None] & n_mask[None, :],
    )


# ---------------------------------------------------------------------------------------
# 6. Shared expert: dense GEMM 1 + fused SwiGLU
# ---------------------------------------------------------------------------------------


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bm, bn, bk, w, s in [
            (64, 128, 64, 8, 4),
            (128, 128, 64, 8, 4),
            (64, 256, 64, 8, 3),
            (128, 64, 64, 4, 4),
            (64, 128, 128, 8, 3),
            (256, 64, 64, 8, 3),
        ]
    ],
    key=["n_tokens", "inter", "hidden"],
)
@triton.jit
def _dense_gemm1_swiglu(
    x_ptr,
    w_ptr,
    act_ptr,
    n_tokens,
    inter,
    hidden,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_am,
    stride_an,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROUND_HIDDEN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < n_tokens
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < inter

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_row = x_ptr + m_offs[:, None] * stride_xm
    w_gate = w_ptr + n_offs[None, :] * stride_wn
    w_up = w_ptr + (n_offs + inter)[None, :] * stride_wn

    for k0 in range(0, hidden, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < hidden
        a = tl.load(
            x_row + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        kw = k_offs[:, None] * stride_wk
        bg = tl.load(w_gate + kw, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        bu = tl.load(w_up + kw, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc_gate += tl.dot(a, bg, out_dtype=tl.float32)
        acc_up += tl.dot(a, bu, out_dtype=tl.float32)

    if ROUND_HIDDEN:
        acc_gate = acc_gate.to(tl.bfloat16).to(tl.float32)
        acc_up = acc_up.to(tl.bfloat16).to(tl.float32)

    act = (acc_gate / (1.0 + tl.exp(-acc_gate))) * acc_up

    tl.store(
        act_ptr + m_offs[:, None] * stride_am + n_offs[None, :] * stride_an,
        act.to(act_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _swiglu_kernel(h_ptr, out_ptr, n_rows, inter, stride_hm, stride_om, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK + tl.arange(0, BLOCK)
    n_mask = n_offs < inter
    g = tl.load(h_ptr + pid_m * stride_hm + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    u = tl.load(h_ptr + pid_m * stride_hm + inter + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    act = (g / (1.0 + tl.exp(-g))) * u
    tl.store(out_ptr + pid_m * stride_om + n_offs, act.to(out_ptr.dtype.element_ty), mask=n_mask)


# ---------------------------------------------------------------------------------------
# 7. Combine: sum top-k partials + shared expert
# ---------------------------------------------------------------------------------------


@triton.jit
def _combine_kernel(
    y_ptr,
    shared_ptr,
    out_ptr,
    n_tokens,
    hidden,
    stride_ym,
    stride_sm,
    stride_om,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < hidden

    acc = tl.load(shared_ptr + pid_t * stride_sm + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    for k in tl.static_range(TOP_K):
        acc += tl.load(
            y_ptr + (pid_t * TOP_K + k) * stride_ym + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)

    tl.store(out_ptr + pid_t * stride_om + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


# ---------------------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------------------


class ModelNew(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        moe_intermediate_size: int = 1408,
        shared_intermediate_size: int = 2816,
        num_experts: int = 16,
        top_k: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k

        # Parameter names/shapes are identical to reference.py so state_dict loads directly.
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_experts, moe_intermediate_size * 2, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, moe_intermediate_size))

        self.shared_w1 = nn.Parameter(torch.empty(shared_intermediate_size * 2, hidden_size))
        self.shared_w2 = nn.Parameter(torch.empty(hidden_size, shared_intermediate_size))

        for p in (self.w1, self.w2, self.shared_w1, self.shared_w2):
            nn.init.normal_(p, std=0.02)

        self.block_m = GROUP_BLOCK_M

    # -- shared expert -------------------------------------------------------------------

    def _shared_expert(self, x_flat: torch.Tensor) -> torch.Tensor:
        n_tokens = x_flat.shape[0]
        si = self.shared_intermediate_size
        w1 = self.shared_w1
        w2 = self.shared_w2

        if SHARED_USE_CUBLAS:
            h = torch.mm(x_flat, w1.t())
            act = torch.empty((n_tokens, si), device=x_flat.device, dtype=x_flat.dtype)
            block = 512
            _swiglu_kernel[(n_tokens, triton.cdiv(si, block))](
                h, act, n_tokens, si, h.stride(0), act.stride(0), BLOCK=block, num_warps=4
            )
        else:
            act = torch.empty((n_tokens, si), device=x_flat.device, dtype=x_flat.dtype)
            grid = lambda meta: (  # noqa: E731
                triton.cdiv(n_tokens, meta["BLOCK_M"]),
                triton.cdiv(si, meta["BLOCK_N"]),
            )
            _dense_gemm1_swiglu[grid](
                x_flat,
                w1,
                act,
                n_tokens,
                si,
                self.hidden_size,
                x_flat.stride(0),
                x_flat.stride(1),
                w1.stride(0),
                w1.stride(1),
                act.stride(0),
                act.stride(1),
                ROUND_HIDDEN=ROUND_HIDDEN_TO_BF16,
            )

        return torch.mm(act, w2.t())

    # -- routing -------------------------------------------------------------------------

    def _route(self, x_flat: torch.Tensor):
        n_tokens = x_flat.shape[0]
        e = self.num_experts
        k = self.top_k
        dev = x_flat.device

        topk_w = torch.empty((n_tokens * k,), device=dev, dtype=torch.float32)
        topk_i = torch.empty((n_tokens * k,), device=dev, dtype=torch.int32)
        counts = torch.zeros((e,), device=dev, dtype=torch.int32)

        if EXACT_ROUTER_LOGITS:
            logits = torch.mm(x_flat.float(), self.router.weight.float().t())
            scores = torch.sigmoid(logits)
            vals, idx = torch.topk(scores, k, dim=-1)
            topk_w = (vals / (vals.sum(dim=-1, keepdim=True) + 1e-6)).reshape(-1).contiguous()
            topk_i = idx.to(torch.int32).reshape(-1).contiguous()
            counts = torch.bincount(topk_i.long(), minlength=e).to(torch.int32)
        else:
            block_m = 64
            _router_topk_kernel[(triton.cdiv(n_tokens, block_m),)](
                x_flat,
                self.router.weight,
                topk_w,
                topk_i,
                counts,
                n_tokens,
                self.hidden_size,
                x_flat.stride(0),
                x_flat.stride(1),
                self.router.weight.stride(0),
                self.router.weight.stride(1),
                BLOCK_M=block_m,
                BLOCK_K=128,
                N_EXPERTS=e,
                TOP_K=k,
                num_warps=4,
            )

        # The reference rounds the normalized routing weights to bf16 before applying them.
        topk_w = topk_w.to(x_flat.dtype)

        n_pairs = n_tokens * k
        bm = self.block_m
        # Upper bound on padded blocks: each expert wastes at most one partial block.
        max_blocks = triton.cdiv(n_pairs, bm) + e

        row_start = torch.empty((e,), device=dev, dtype=torch.int32)
        block_expert = torch.empty((max_blocks,), device=dev, dtype=torch.int32)
        _moe_align_kernel[(1,)](
            counts,
            row_start,
            block_expert,
            max_blocks,
            BLOCK_M=bm,
            N_EXPERTS=e,
            BLOCK_B=triton.next_power_of_2(max_blocks),
            num_warps=8,
        )

        cursor = torch.zeros((e,), device=dev, dtype=torch.int32)
        sorted_pair = torch.empty((max_blocks * bm,), device=dev, dtype=torch.int32)
        block = 512
        _moe_scatter_kernel[(triton.cdiv(n_pairs, block),)](
            topk_i, row_start, cursor, sorted_pair, n_pairs, BLOCK=block, num_warps=4
        )

        return topk_w, topk_i, counts, row_start, block_expert, sorted_pair, max_blocks

    # -- forward -------------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        h = self.hidden_size
        i = self.moe_intermediate_size
        k = self.top_k

        x_flat = x.reshape(-1, h)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        n_tokens = x_flat.shape[0]
        dev = x_flat.device
        dt = x_flat.dtype

        if dev.type != "cuda":  # CPU fallback keeps the module usable off-GPU.
            return self._forward_torch(x_flat).reshape(orig_shape)

        shared_out = self._shared_expert(x_flat)

        topk_w, _topk_i, counts, row_start, block_expert, sorted_pair, max_blocks = self._route(
            x_flat
        )

        max_rows = max_blocks * self.block_m
        bm = self.block_m

        act = torch.empty((max_rows, i), device=dev, dtype=dt)
        grid1 = lambda meta: (max_blocks, triton.cdiv(i, meta["BLOCK_N"]))  # noqa: E731
        _grouped_gemm1_swiglu[grid1](
            x_flat,
            self.w1,
            act,
            sorted_pair,
            block_expert,
            row_start,
            counts,
            i,
            h,
            max_rows,
            x_flat.stride(0),
            x_flat.stride(1),
            self.w1.stride(0),
            self.w1.stride(1),
            self.w1.stride(2),
            act.stride(0),
            act.stride(1),
            TOP_K=k,
            BLOCK_M=bm,
            ROUND_HIDDEN=ROUND_HIDDEN_TO_BF16,
        )

        y_pairs = torch.empty((n_tokens * k, h), device=dev, dtype=dt)
        grid2 = lambda meta: (max_blocks, triton.cdiv(h, meta["BLOCK_N"]))  # noqa: E731
        _grouped_gemm2_kernel[grid2](
            act,
            self.w2,
            y_pairs,
            topk_w,
            sorted_pair,
            block_expert,
            row_start,
            counts,
            h,
            i,
            max_rows,
            act.stride(0),
            act.stride(1),
            self.w2.stride(0),
            self.w2.stride(1),
            self.w2.stride(2),
            y_pairs.stride(0),
            y_pairs.stride(1),
            BLOCK_M=bm,
        )

        out = torch.empty((n_tokens, h), device=dev, dtype=dt)
        block_h = 512
        _combine_kernel[(n_tokens, triton.cdiv(h, block_h))](
            y_pairs,
            shared_out,
            out,
            n_tokens,
            h,
            y_pairs.stride(0),
            shared_out.stride(0),
            out.stride(0),
            TOP_K=k,
            BLOCK_H=block_h,
            num_warps=4,
        )

        return out.reshape(orig_shape)

    # -- reference-equivalent fallback (CPU / debugging) ---------------------------------

    def _forward_torch(self, x_flat: torch.Tensor) -> torch.Tensor:
        sh = F.linear(x_flat, self.shared_w1.to(x_flat.dtype))
        s_gate, s_up = sh.chunk(2, dim=-1)
        shared_out = F.linear(F.silu(s_gate) * s_up, self.shared_w2.to(x_flat.dtype))

        scores = torch.sigmoid(F.linear(x_flat.float(), self.router.weight.float()))
        vals, idx = torch.topk(scores, self.top_k, dim=-1)
        weights = (vals / (vals.sum(dim=-1, keepdim=True) + 1e-6)).to(x_flat.dtype)

        routed = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            for kk in range(self.top_k):
                mask = idx[:, kk] == e
                if not mask.any():
                    continue
                hh = F.linear(x_flat[mask], self.w1[e].to(x_flat.dtype))
                gate, up = hh.chunk(2, dim=-1)
                y_e = F.linear(F.silu(gate) * up, self.w2[e].to(x_flat.dtype))
                routed[mask] += y_e * weights[mask, kk : kk + 1]

        return routed + shared_out
