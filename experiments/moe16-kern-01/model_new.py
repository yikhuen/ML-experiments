"""Optimized DeepSeek-V3 style Fine-Grained Top-4 Sparse MoE + Shared Expert.

Custom Triton kernel pipeline replacing the reference's 16x4 Python loop:

  1. router logits               : fp32 cuBLAS GEMM (bit-identical to the reference,
                                   required because the top4/top5 score gap gets as
                                   small as ~5e-7 and a flipped expert blows tolerance)
  2. ``_route_kernel``           : fused sigmoid + top-4 + weight normalisation +
                                   per-expert histogram (one pass, no sort)
  3. ``_meta_kernel``            : per-expert padded offsets + per-block expert id /
                                   valid-row count (so GEMM tiles never straddle experts)
  4. ``_scatter_kernel``         : block-local rank + single atomic per (program, expert)
                                   -> token permutation, no global sort
  5. ``_moe_gemm1_swiglu``       : grouped expert GEMM w1 with the A-tile gathered
                                   straight from ``x`` (input is never materialised in
                                   permuted order) + fused SwiGLU epilogue
  6. ``_moe_gemm2_scale``        : grouped expert GEMM w2 with fused top-k weight scale
                                   and scatter into a ``(M, top_k, H)`` buffer
  7. ``_dense_gemm_swiglu``      : shared expert up/gate GEMM + fused SwiGLU
  8. ``_reduce_kernel``          : fp32 top-k reduction + shared-expert add

See ``_compat.py`` for the shim that lets the unmodified ``reference.py`` run at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import _compat

_compat.install()

# Expert groups in the permuted buffer are padded to a multiple of ALIGN rows, so a
# GEMM M-tile (BLOCK_M <= ALIGN, BLOCK_M | ALIGN) always lies inside a single expert.
ALIGN = 128


# --------------------------------------------------------------------------------------
# routing
# --------------------------------------------------------------------------------------
@triton.jit
def _route_kernel(
    logits_ptr,  # (M, E) fp32
    idx_ptr,  # (M, TOPK) int32   out
    wgt_ptr,  # (M, TOPK) fp32    out
    counts_ptr,  # (E,) int32      out (atomic histogram)
    M,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = offs_t < M
    offs_e = tl.arange(0, E)

    logits = tl.load(
        logits_ptr + offs_t[:, None] * E + offs_e[None, :],
        mask=tmask[:, None],
        other=float("-inf"),
    )
    # sigmoid; masked lanes -> 0 and are dropped from every store / the histogram.
    scores = 1.0 / (1.0 + tl.exp(-logits))

    # Iterative top-k over E=16 lanes: monotone in the logits, lowest index wins ties.
    cur = scores
    rank = tl.zeros((BLOCK_T, E), dtype=tl.int32) - 1
    wsum = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.max(cur, axis=1)
        is_best = cur == best[:, None]
        sel = tl.min(tl.where(is_best, offs_e[None, :], E), axis=1)
        hit = offs_e[None, :] == sel[:, None]
        rank = tl.where(hit, k, rank)
        wsum += best
        cur = tl.where(hit, -1.0, cur)

    # Reference normalises then casts to bf16 before scaling the expert output.
    wgt = scores / (wsum[:, None] + 1e-6)
    wgt = wgt.to(tl.bfloat16).to(tl.float32)

    chosen = (rank >= 0) & tmask[:, None]
    rank_safe = tl.maximum(rank, 0)
    dst = offs_t[:, None] * TOPK + rank_safe
    tl.store(idx_ptr + dst, tl.broadcast_to(offs_e[None, :], (BLOCK_T, E)), mask=chosen)
    tl.store(wgt_ptr + dst, wgt, mask=chosen)

    tl.atomic_add(counts_ptr + offs_e, tl.sum(chosen.to(tl.int32), axis=0))


@triton.jit
def _meta_kernel(
    counts_ptr,  # (E,) int32
    padded_off_ptr,  # (E,) int32          out
    expert_of_blk_ptr,  # (MAX_BLOCKS,) int32 out
    valid_rows_ptr,  # (MAX_BLOCKS,) int32 out
    total_blk_ptr,  # (1,) int32          out
    E: tl.constexpr,
    ALIGN_M: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs_e = tl.arange(0, E)
    counts = tl.load(counts_ptr + offs_e)
    nblk = (counts + ALIGN_M - 1) // ALIGN_M
    start = tl.cumsum(nblk) - nblk  # exclusive block start per expert
    tl.store(padded_off_ptr + offs_e, start * ALIGN_M)
    tl.store(total_blk_ptr, tl.sum(nblk))

    for b0 in range(0, MAX_BLOCKS, BLOCK_B):
        b = b0 + tl.arange(0, BLOCK_B)
        # Block ranges are disjoint, so at most one expert matches each b.
        owns = (start[None, :] <= b[:, None]) & (b[:, None] < (start + nblk)[None, :])
        live = tl.sum(owns.to(tl.int32), axis=1) > 0
        e_of_b = tl.sum(tl.where(owns, offs_e[None, :], 0), axis=1)
        local = b - tl.sum(tl.where(owns, start[None, :], 0), axis=1)
        cnt = tl.sum(tl.where(owns, counts[None, :], 0), axis=1)
        vrows = tl.minimum(ALIGN_M, cnt - local * ALIGN_M)
        tl.store(expert_of_blk_ptr + b, tl.where(live, e_of_b, 0), mask=b < MAX_BLOCKS)
        tl.store(valid_rows_ptr + b, tl.where(live, vrows, 0), mask=b < MAX_BLOCKS)


@triton.jit
def _scatter_kernel(
    idx_ptr,  # (M*TOPK,) int32
    wgt_ptr,  # (M*TOPK,) fp32
    padded_off_ptr,  # (E,) int32
    fill_ptr,  # (E,) int32 (zeroed)
    sorted_pair_ptr,  # (MAX_ROWS,) int32 out
    sorted_wgt_ptr,  # (MAX_ROWS,) fp32  out
    P,
    E: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    pmask = offs < P
    expert = tl.load(idx_ptr + offs, mask=pmask, other=-1)
    wgt = tl.load(wgt_ptr + offs, mask=pmask, other=0.0)

    for e in tl.static_range(E):
        hit = (expert == e) & pmask
        hit_i = hit.to(tl.int32)
        local = tl.cumsum(hit_i, axis=0) - hit_i  # block-local rank
        total = tl.sum(hit_i, axis=0)
        base = tl.atomic_add(fill_ptr + e, total)  # one atomic per (program, expert)
        pos = tl.load(padded_off_ptr + e) + base + local
        tl.store(sorted_pair_ptr + pos, offs, mask=hit)
        tl.store(sorted_wgt_ptr + pos, wgt, mask=hit)


# --------------------------------------------------------------------------------------
# grouped expert GEMMs
# --------------------------------------------------------------------------------------
def _gemm1_configs():
    return [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": gm},
            num_warps=w,
            num_stages=s,
        )
        for bm, bn, bk, gm, w, s in [
            (128, 128, 64, 8, 8, 3),
            (128, 64, 64, 8, 4, 4),
            (128, 64, 128, 8, 8, 3),
            (64, 128, 64, 8, 8, 4),
            (64, 64, 128, 8, 4, 4),
            (128, 128, 32, 8, 8, 4),
            (64, 256, 64, 4, 8, 3),
        ]
    ]


def _gemm2_configs():
    return [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": gm},
            num_warps=w,
            num_stages=s,
        )
        for bm, bn, bk, gm, w, s in [
            (128, 128, 64, 8, 8, 4),
            (128, 256, 64, 8, 8, 3),
            (64, 256, 64, 8, 8, 4),
            (128, 128, 128, 8, 8, 3),
            (64, 128, 64, 8, 4, 4),
            (128, 64, 64, 8, 4, 4),
        ]
    ]


@triton.autotune(configs=_gemm1_configs(), key=["N", "K"])
@triton.jit
def _moe_gemm1_swiglu(
    x_ptr,  # (T, K) bf16
    w1_ptr,  # (E, 2N, K) bf16   rows [0,N) = gate, [N,2N) = up
    h_ptr,  # (MAX_ROWS, N) bf16  out
    sorted_pair_ptr,  # (MAX_ROWS,) int32  pair id = token*TOPK + k
    expert_of_blk_ptr,
    valid_rows_ptr,
    total_blk_ptr,
    N,
    K,
    stride_xm,
    stride_we,
    stride_wn,
    stride_hm,
    TOPK: tl.constexpr,
    ALIGN_M: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    tl.static_assert(ALIGN_M % BLOCK_M == 0)
    pid = tl.program_id(0)
    num_pid_m = MAX_BLOCKS * (ALIGN_M // BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # grouped ordering: consecutive programs reuse the same expert weight tiles in L2
    per_group = GROUP_M * num_pid_n
    gid = pid // per_group
    first_m = gid * GROUP_M
    gsize = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % per_group) % gsize)
    pid_n = (pid % per_group) // gsize

    if pid_m * BLOCK_M >= tl.load(total_blk_ptr) * ALIGN_M:
        return

    ablk = (pid_m * BLOCK_M) // ALIGN_M
    expert = tl.load(expert_of_blk_ptr + ablk)
    vrows = tl.load(valid_rows_ptr + ablk)
    sub = pid_m * BLOCK_M - ablk * ALIGN_M

    offs_m = tl.arange(0, BLOCK_M)
    rows = pid_m * BLOCK_M + offs_m
    rmask = (sub + offs_m) < vrows
    token = tl.load(sorted_pair_ptr + rows, mask=rmask, other=0) // TOPK

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = x_ptr + token[:, None] * stride_xm + offs_k[None, :]
    wg_ptrs = w1_ptr + expert * stride_we + offs_n[None, :] * stride_wn + offs_k[:, None]
    wu_ptrs = wg_ptrs + N * stride_wn

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=rmask[:, None], other=0.0)
            bg = tl.load(wg_ptrs)
            bu = tl.load(wu_ptrs)
        else:
            kmask = offs_k < K - k0 * BLOCK_K
            a = tl.load(a_ptrs, mask=rmask[:, None] & kmask[None, :], other=0.0)
            bg = tl.load(wg_ptrs, mask=kmask[:, None], other=0.0)
            bu = tl.load(wu_ptrs, mask=kmask[:, None], other=0.0)
        acc_g = tl.dot(a, bg, acc_g)
        acc_u = tl.dot(a, bu, acc_u)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K

    # Mirror the reference, which rounds both projections to bf16 before SwiGLU.
    gate = acc_g.to(tl.bfloat16).to(tl.float32)
    up = acc_u.to(tl.bfloat16).to(tl.float32)
    act = (gate / (1.0 + tl.exp(-gate))) * up

    h_ptrs = h_ptr + rows[:, None] * stride_hm + offs_n[None, :]
    tl.store(h_ptrs, act.to(h_ptr.dtype.element_ty), mask=rmask[:, None])


@triton.autotune(configs=_gemm2_configs(), key=["N", "K"])
@triton.jit
def _moe_gemm2_scale(
    h_ptr,  # (MAX_ROWS, K) bf16
    w2_ptr,  # (E, N, K) bf16
    out_ptr,  # (M*TOPK, N) bf16  out (scattered by pair id)
    sorted_pair_ptr,
    sorted_wgt_ptr,
    expert_of_blk_ptr,
    valid_rows_ptr,
    total_blk_ptr,
    N,
    K,
    stride_hm,
    stride_we,
    stride_wn,
    stride_om,
    ALIGN_M: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    tl.static_assert(ALIGN_M % BLOCK_M == 0)
    pid = tl.program_id(0)
    num_pid_m = MAX_BLOCKS * (ALIGN_M // BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    per_group = GROUP_M * num_pid_n
    gid = pid // per_group
    first_m = gid * GROUP_M
    gsize = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % per_group) % gsize)
    pid_n = (pid % per_group) // gsize

    if pid_m * BLOCK_M >= tl.load(total_blk_ptr) * ALIGN_M:
        return

    ablk = (pid_m * BLOCK_M) // ALIGN_M
    expert = tl.load(expert_of_blk_ptr + ablk)
    vrows = tl.load(valid_rows_ptr + ablk)
    sub = pid_m * BLOCK_M - ablk * ALIGN_M

    offs_m = tl.arange(0, BLOCK_M)
    rows = pid_m * BLOCK_M + offs_m
    rmask = (sub + offs_m) < vrows

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = h_ptr + rows[:, None] * stride_hm + offs_k[None, :]
    b_ptrs = w2_ptr + expert * stride_we + offs_n[None, :] * stride_wn + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=rmask[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            kmask = offs_k < K - k0 * BLOCK_K
            a = tl.load(a_ptrs, mask=rmask[:, None] & kmask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    scale = tl.load(sorted_wgt_ptr + rows, mask=rmask, other=0.0)
    acc = acc * scale[:, None]

    pair = tl.load(sorted_pair_ptr + rows, mask=rmask, other=0)
    o_ptrs = out_ptr + pair[:, None] * stride_om + offs_n[None, :]
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=rmask[:, None])


# --------------------------------------------------------------------------------------
# shared expert + final reduction
# --------------------------------------------------------------------------------------
@triton.autotune(configs=_gemm1_configs(), key=["N", "K"])
@triton.jit
def _dense_gemm_swiglu(
    x_ptr,  # (M, K) bf16
    w_ptr,  # (2N, K) bf16
    o_ptr,  # (M, N) bf16 out
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_om,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    per_group = GROUP_M * num_pid_n
    gid = pid // per_group
    first_m = gid * GROUP_M
    gsize = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % per_group) % gsize)
    pid_n = (pid % per_group) // gsize

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < M

    a_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    wg_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None]
    wu_ptrs = wg_ptrs + N * stride_wn

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mmask[:, None], other=0.0)
            bg = tl.load(wg_ptrs)
            bu = tl.load(wu_ptrs)
        else:
            kmask = offs_k < K - k0 * BLOCK_K
            a = tl.load(a_ptrs, mask=mmask[:, None] & kmask[None, :], other=0.0)
            bg = tl.load(wg_ptrs, mask=kmask[:, None], other=0.0)
            bu = tl.load(wu_ptrs, mask=kmask[:, None], other=0.0)
        acc_g = tl.dot(a, bg, acc_g)
        acc_u = tl.dot(a, bu, acc_u)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K

    gate = acc_g.to(tl.bfloat16).to(tl.float32)
    up = acc_u.to(tl.bfloat16).to(tl.float32)
    act = (gate / (1.0 + tl.exp(-gate))) * up
    tl.store(
        o_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        act.to(o_ptr.dtype.element_ty),
        mask=mmask[:, None],
    )


@triton.jit
def _reduce_kernel(
    cache_ptr,  # (M, TOPK, H) bf16
    shared_ptr,  # (M, H) bf16
    out_ptr,  # (M, H) bf16
    H,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    acc = tl.load(shared_ptr + pid_m * H + offs_h, mask=hmask, other=0.0).to(tl.float32)
    base = cache_ptr + pid_m * TOPK * H + offs_h
    for k in tl.static_range(TOPK):
        acc += tl.load(base + k * H, mask=hmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_m * H + offs_h, acc.to(out_ptr.dtype.element_ty), mask=hmask)


# --------------------------------------------------------------------------------------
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

        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_experts, moe_intermediate_size * 2, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, moe_intermediate_size))

        self.shared_w1 = nn.Parameter(torch.empty(shared_intermediate_size * 2, hidden_size))
        self.shared_w2 = nn.Parameter(torch.empty(hidden_size, shared_intermediate_size))

        for p in (self.w1, self.w2, self.shared_w1, self.shared_w2):
            nn.init.normal_(p, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        H = self.hidden_size
        E = self.num_experts
        K = self.top_k
        I = self.moe_intermediate_size
        x_flat = x.reshape(-1, H)
        M = x_flat.shape[0]
        P = M * K
        dev = x_flat.device

        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()

        max_blocks = P // ALIGN + E
        max_rows = max_blocks * ALIGN

        # ---- 1. router logits: identical op to the reference, so the top-k choice matches
        logits = F.linear(x_flat.float(), self.router.weight.float())

        # ---- 2. fused sigmoid top-k + normalisation + histogram
        topk_idx = torch.empty((M, K), device=dev, dtype=torch.int32)
        topk_wgt = torch.empty((M, K), device=dev, dtype=torch.float32)
        ctr = torch.zeros(2 * E, device=dev, dtype=torch.int32)  # [counts | fill]
        counts, fill = ctr[:E], ctr[E:]
        _route_kernel[(triton.cdiv(M, 256),)](
            logits, topk_idx, topk_wgt, counts, M, E=E, TOPK=K, BLOCK_T=256, num_warps=4
        )

        # ---- 3. padded group offsets + per-block metadata
        padded_off = torch.empty(E, device=dev, dtype=torch.int32)
        expert_of_blk = torch.empty(max_blocks, device=dev, dtype=torch.int32)
        valid_rows = torch.empty(max_blocks, device=dev, dtype=torch.int32)
        total_blk = torch.empty(1, device=dev, dtype=torch.int32)
        _meta_kernel[(1,)](
            counts,
            padded_off,
            expert_of_blk,
            valid_rows,
            total_blk,
            E=E,
            ALIGN_M=ALIGN,
            MAX_BLOCKS=max_blocks,
            BLOCK_B=128,
            num_warps=1,
        )

        # ---- 4. token permutation
        sorted_pair = torch.empty(max_rows, device=dev, dtype=torch.int32)
        sorted_wgt = torch.empty(max_rows, device=dev, dtype=torch.float32)
        _scatter_kernel[(triton.cdiv(P, 512),)](
            topk_idx,
            topk_wgt,
            padded_off,
            fill,
            sorted_pair,
            sorted_wgt,
            P,
            E=E,
            BLOCK_P=512,
            num_warps=4,
        )

        # ---- 5. grouped expert GEMM 1 + fused SwiGLU (A gathered from x in-kernel)
        h = torch.empty((max_rows, I), device=dev, dtype=x_flat.dtype)
        _moe_gemm1_swiglu[
            lambda meta: (
                max_blocks
                * (ALIGN // meta["BLOCK_M"])
                * triton.cdiv(I, meta["BLOCK_N"]),
            )
        ](
            x_flat,
            self.w1,
            h,
            sorted_pair,
            expert_of_blk,
            valid_rows,
            total_blk,
            I,
            H,
            x_flat.stride(0),
            self.w1.stride(0),
            self.w1.stride(1),
            h.stride(0),
            TOPK=K,
            ALIGN_M=ALIGN,
            MAX_BLOCKS=max_blocks,
            EVEN_K=(H % 128 == 0),
        )

        # ---- 6. grouped expert GEMM 2 + fused top-k scale + scatter
        cache = torch.empty((M * K, H), device=dev, dtype=x_flat.dtype)
        _moe_gemm2_scale[
            lambda meta: (
                max_blocks
                * (ALIGN // meta["BLOCK_M"])
                * triton.cdiv(H, meta["BLOCK_N"]),
            )
        ](
            h,
            self.w2,
            cache,
            sorted_pair,
            sorted_wgt,
            expert_of_blk,
            valid_rows,
            total_blk,
            H,
            I,
            h.stride(0),
            self.w2.stride(0),
            self.w2.stride(1),
            cache.stride(0),
            ALIGN_M=ALIGN,
            MAX_BLOCKS=max_blocks,
            EVEN_K=(I % 128 == 0),
        )

        # ---- 7. shared expert
        S = self.shared_intermediate_size
        s_act = torch.empty((M, S), device=dev, dtype=x_flat.dtype)
        _dense_gemm_swiglu[
            lambda meta: (
                triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(S, meta["BLOCK_N"]),
            )
        ](
            x_flat,
            self.shared_w1,
            s_act,
            M,
            S,
            H,
            x_flat.stride(0),
            self.shared_w1.stride(0),
            s_act.stride(0),
            EVEN_K=(H % 128 == 0),
        )
        shared_out = F.linear(s_act, self.shared_w2)

        # ---- 8. top-k reduction + shared add
        out = torch.empty_like(x_flat)
        _reduce_kernel[(M, triton.cdiv(H, 1024))](
            cache, shared_out, out, H, TOPK=K, BLOCK_H=1024, num_warps=8
        )
        return out.reshape(orig_shape)
