"""Hopper FP8 block-scaled GEMM, v2: TMA descriptors + optional warp specialization.

Improvements over v1 (kern_triton.py):
  * TMA (``tl.make_tensor_descriptor``) bulk tensor copies instead of per-thread
    ``ld.global`` + ``cp.async``: frees the LSU, removes address math from the
    math warps and raises the global->smem bandwidth per SM.
  * Optional Hopper warp specialization (``tl.range(..., warp_specialize=True)``)
    so a dedicated producer warpgroup drives TMA while consumer warpgroups run
    back-to-back ``wgmma`` + FP32 block-scale promotion.
  * ``s_a`` pre-transposed to (K//128, M) so the per-k-block activation-scale
    load is fully coalesced (512 B contiguous) instead of a 128 B-strided gather.
  * Optional split-K for low-M / high-N shapes where the tile grid alone cannot
    fill 132 SMs at a tile size with good load:math ratio.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
# device-side TMA descriptors need a scratch allocator
# --------------------------------------------------------------------------- #
_ALLOC_POOL: dict[tuple[int, int], torch.Tensor] = {}


def _tma_alloc(size: int, alignment: int, stream):
    key = (size, alignment)
    buf = _ALLOC_POOL.get(key)
    if buf is None or buf.numel() < size:
        buf = torch.empty(size, dtype=torch.int8, device="cuda")
        _ALLOC_POOL[key] = buf
    return buf


triton.set_allocator(_tma_alloc)


# --------------------------------------------------------------------------- #
@triton.jit
def _gemm_tma(
    A,
    B,
    SAT,  # (KB, M) fp32, contiguous -> coalesced per-k-block activation scales
    SB,  # (NB, KB) fp32
    C,
    M,
    N,
    K,
    stride_sbn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    WARP_SPEC: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(A, [M, K], [K, 1], [BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(B, [N, K], [K, 1], [BLOCK_N, BLOCK_K])
    c_desc = tl.make_tensor_descriptor(C, [M, N], [N, 1], [BLOCK_M, BLOCK_N])

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    offs_m = off_m + tl.arange(0, BLOCK_M)
    offs_n = off_n + tl.arange(0, BLOCK_N)

    sa_ptrs = SAT + offs_m
    if BLOCK_N > 128:
        sb_ptrs = SB + (offs_n // 128) * stride_sbn
    else:
        sb_ptrs = SB + (off_n // 128) * stride_sbn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    kb_n = tl.cdiv(K, BLOCK_K)
    for kb in tl.range(0, kb_n, num_stages=NUM_STAGES, warp_specialize=WARP_SPEC):
        a = a_desc.load([off_m, kb * BLOCK_K])  # (BLOCK_M, BLOCK_K)
        b = b_desc.load([off_n, kb * BLOCK_K])  # (BLOCK_N, BLOCK_K)
        p = tl.dot(a, b.T, out_dtype=tl.float32)
        sa = tl.load(sa_ptrs + kb * M)
        sb = tl.load(sb_ptrs + kb)
        if BLOCK_N > 128:
            acc += p * (sa[:, None] * sb[None, :])
        else:
            acc += p * (sa[:, None] * sb)

    c_desc.store([off_m, off_n], acc.to(C.dtype.element_ty))


@triton.jit
def _gemm_tma_persistent(
    A,
    B,
    SAT,
    SB,
    C,
    M,
    N,
    K,
    stride_sbn,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    WARP_SPEC: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(A, [M, K], [K, 1], [BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(B, [N, K], [K, 1], [BLOCK_N, BLOCK_K])
    c_desc = tl.make_tensor_descriptor(C, [M, N], [N, 1], [BLOCK_M, BLOCK_N])

    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    kb_n = tl.cdiv(K, BLOCK_K)

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        offs_m = off_m + tl.arange(0, BLOCK_M)
        offs_n = off_n + tl.arange(0, BLOCK_N)

        sa_ptrs = SAT + offs_m
        if BLOCK_N > 128:
            sb_ptrs = SB + (offs_n // 128) * stride_sbn
        else:
            sb_ptrs = SB + (off_n // 128) * stride_sbn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in tl.range(0, kb_n, num_stages=NUM_STAGES, warp_specialize=WARP_SPEC):
            a = a_desc.load([off_m, kb * BLOCK_K])
            b = b_desc.load([off_n, kb * BLOCK_K])
            p = tl.dot(a, b.T, out_dtype=tl.float32)
            sa = tl.load(sa_ptrs + kb * M)
            sb = tl.load(sb_ptrs + kb)
            if BLOCK_N > 128:
                acc += p * (sa[:, None] * sb[None, :])
            else:
                acc += p * (sa[:, None] * sb)

        c_desc.store([off_m, off_n], acc.to(C.dtype.element_ty))


# --------------------------------------------------------------------------- #
# split-K (atomic-free: partials to a workspace, then a cheap reduce)
# --------------------------------------------------------------------------- #
@triton.jit
def _gemm_tma_splitk(
    A,
    B,
    SAT,
    SB,
    PART,  # (SPLIT_K, M, N) fp32
    M,
    N,
    K,
    stride_sbn,
    stride_pk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    WARP_SPEC: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(A, [M, K], [K, 1], [BLOCK_M, BLOCK_K])
    b_desc = tl.make_tensor_descriptor(B, [N, K], [K, 1], [BLOCK_N, BLOCK_K])

    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    offs_m = off_m + tl.arange(0, BLOCK_M)
    offs_n = off_n + tl.arange(0, BLOCK_N)

    sa_ptrs = SAT + offs_m
    if BLOCK_N > 128:
        sb_ptrs = SB + (offs_n // 128) * stride_sbn
    else:
        sb_ptrs = SB + (off_n // 128) * stride_sbn

    kb_n = tl.cdiv(K, BLOCK_K)
    kb_per = tl.cdiv(kb_n, SPLIT_K)
    kb_lo = pid_k * kb_per
    kb_hi = min(kb_lo + kb_per, kb_n)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in tl.range(kb_lo, kb_hi, num_stages=NUM_STAGES, warp_specialize=WARP_SPEC):
        a = a_desc.load([off_m, kb * BLOCK_K])
        b = b_desc.load([off_n, kb * BLOCK_K])
        p = tl.dot(a, b.T, out_dtype=tl.float32)
        sa = tl.load(sa_ptrs + kb * M)
        sb = tl.load(sb_ptrs + kb)
        if BLOCK_N > 128:
            acc += p * (sa[:, None] * sb[None, :])
        else:
            acc += p * (sa[:, None] * sb)

    p_ptrs = PART + pid_k * stride_pk + offs_m[:, None] * N + offs_n[None, :]
    tl.store(p_ptrs, acc)


# --------------------------------------------------------------------------- #
# python entry points
# --------------------------------------------------------------------------- #
def _prep(a_fp8, s_a, b_fp8, s_b):
    M, K = a_fp8.shape
    N = b_fp8.shape[0]
    sat = s_a.t().contiguous()  # (KB, M)
    return M, N, K, sat


def gemm_tma(a_fp8, s_a, b_fp8, s_b, bm=128, bn=256, stages=3, warps=8, gm=8, ws=False):
    M, N, K, sat = _prep(a_fp8, s_a, b_fp8, s_b)
    c = torch.empty((M, N), device=a_fp8.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _gemm_tma[grid](
        a_fp8, b_fp8, sat, s_b, c, M, N, K, s_b.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, GROUP_M=gm,
        WARP_SPEC=ws, NUM_STAGES=stages,
        num_warps=warps, num_stages=stages,
    )
    return c


_NUM_SMS = None


def _sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count
    return _NUM_SMS


def gemm_tma_persistent(a_fp8, s_a, b_fp8, s_b, bm=128, bn=256, stages=3, warps=8, gm=8, ws=False):
    M, N, K, sat = _prep(a_fp8, s_a, b_fp8, s_b)
    c = torch.empty((M, N), device=a_fp8.device, dtype=torch.bfloat16)
    ntiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    grid = (min(_sms(), ntiles),)
    _gemm_tma_persistent[grid](
        a_fp8, b_fp8, sat, s_b, c, M, N, K, s_b.stride(0),
        NUM_SMS=min(_sms(), ntiles),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, GROUP_M=gm,
        WARP_SPEC=ws, NUM_STAGES=stages,
        num_warps=warps, num_stages=stages,
    )
    return c


def gemm_tma_splitk(a_fp8, s_a, b_fp8, s_b, bm=128, bn=256, stages=3, warps=8, gm=8,
                    split_k=2, ws=False):
    M, N, K, sat = _prep(a_fp8, s_a, b_fp8, s_b)
    part = torch.empty((split_k, M, N), device=a_fp8.device, dtype=torch.float32)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), split_k)
    _gemm_tma_splitk[grid](
        a_fp8, b_fp8, sat, s_b, part, M, N, K, s_b.stride(0), part.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, GROUP_M=gm, SPLIT_K=split_k,
        WARP_SPEC=ws, NUM_STAGES=stages,
        num_warps=warps, num_stages=stages,
    )
    return part.sum(0).to(torch.bfloat16)
