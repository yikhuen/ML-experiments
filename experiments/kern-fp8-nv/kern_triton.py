"""Fused Hopper FP8 Tensor-Core block-scaled GEMM (Triton).

Computes  C[m, n] = sum_k  A_q[m, k] * s_a[m, k//128] * B_q[n, k] * s_b[n//128, k//128]
in BF16 output, with FP8 (e4m3) WGMMA Tensor-Core inner products and FP32
block-scale promotion every 128 elements of K -- i.e. the DeepSeek-V3 style
fine-grained 1x128 (activation) / 128x128 (weight) scaled GEMM, fully fused:
no dequantized BF16 copy of A or B ever touches HBM.

Design notes
------------
* ``BLOCK_K == 128`` exactly matches the scale granularity, so within one
  main-loop iteration the scale factor ``s_a[m, kb] * s_b[nb, kb]`` is a rank-1
  (per-row) constant over the tile. The FP8 Tensor Core accumulates the raw
  128-deep dot product in FP32, then a single FFMA per element promotes it into
  the FP32 output accumulator.
* ``B`` is (N, K) row-major and we need ``A @ B^T``: both operands are therefore
  K-contiguous, which is exactly the layout Hopper ``wgmma`` wants for FP8
  (row-major A, col-major B) -- no transposes, no smem shuffles.
* L2 tile swizzling via grouped (GROUP_M) program ordering.
* A persistent variant keeps one CTA per SM and streams tiles, which removes
  wave-quantization tails on shapes like 1024x7168x4096.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 128


# --------------------------------------------------------------------------- #
# autotune configuration space
# --------------------------------------------------------------------------- #
def _cfg(bm, bn, s, w, gm=8):
    return triton.Config(
        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": BLOCK, "GROUP_M": gm},
        num_stages=s,
        num_warps=w,
    )


_CONFIGS = [
    _cfg(64, 128, 4, 4),
    _cfg(64, 128, 6, 4),
    _cfg(64, 256, 4, 4),
    _cfg(64, 256, 4, 8),
    _cfg(128, 128, 3, 8),
    _cfg(128, 128, 4, 8),
    _cfg(128, 128, 5, 8),
    _cfg(128, 128, 6, 8),
    _cfg(128, 256, 3, 8),
    _cfg(128, 256, 4, 8),
    _cfg(128, 256, 5, 8),
    _cfg(256, 128, 3, 8),
    _cfg(256, 128, 4, 8),
    _cfg(128, 64, 4, 4),
    _cfg(256, 64, 4, 4),
]


def _keep_smem(cfg_kwargs, num_stages):
    """Reject configs whose multistage pipeline would not fit in Hopper smem."""
    bm, bn = cfg_kwargs["BLOCK_M"], cfg_kwargs["BLOCK_N"]
    per_stage = (bm + bn) * BLOCK  # fp8 == 1 byte
    return per_stage * num_stages <= 224 * 1024


_CONFIGS = [c for c in _CONFIGS if _keep_smem(c.kwargs, c.num_stages)]


# --------------------------------------------------------------------------- #
# non-persistent tiled kernel
# --------------------------------------------------------------------------- #
@triton.autotune(configs=_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _kb_fp8_gemm(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_sam,
    stride_sbn,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # ---- L2 swizzle: walk GROUP_M rows of tiles before advancing in N ----
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    offs_am = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    a_ptrs = A + offs_am[:, None] * stride_am + offs_k[None, :]
    b_ptrs = B + offs_bn[None, :] * stride_bn + offs_k[:, None]

    sa_ptrs = SA + offs_am * stride_sam
    # one 128x128 B-block scale per (nb, kb); BLOCK_N may span several nb
    if BLOCK_N > 128:
        sb_ptrs = SB + (offs_bn // 128) * stride_sbn
    else:
        sb_ptrs = SB + ((pid_n * BLOCK_N) // 128) * stride_sbn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    kb_n = tl.cdiv(K, BLOCK_K)
    for kb in range(0, kb_n):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        p = tl.dot(a, b, out_dtype=tl.float32)

        sa = tl.load(sa_ptrs + kb)
        sb = tl.load(sb_ptrs + kb)
        if BLOCK_N > 128:
            acc += p * (sa[:, None] * sb[None, :])
        else:
            acc += p * (sa[:, None] * sb)

        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


# --------------------------------------------------------------------------- #
# persistent kernel (one CTA per SM, streams output tiles)
# --------------------------------------------------------------------------- #
@triton.autotune(configs=_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _kb_fp8_gemm_persistent(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_sam,
    stride_sbn,
    stride_cm,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    kb_n = tl.cdiv(K, BLOCK_K)
    offs_k = tl.arange(0, BLOCK_K)

    for tile_id in range(start_pid, num_tiles, NUM_SMS):
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

        a_ptrs = A + offs_am[:, None] * stride_am + offs_k[None, :]
        b_ptrs = B + offs_bn[None, :] * stride_bn + offs_k[:, None]
        sa_ptrs = SA + offs_am * stride_sam
        if BLOCK_N > 128:
            sb_ptrs = SB + (offs_bn // 128) * stride_sbn
        else:
            sb_ptrs = SB + ((pid_n * BLOCK_N) // 128) * stride_sbn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, kb_n):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            p = tl.dot(a, b, out_dtype=tl.float32)
            sa = tl.load(sa_ptrs + kb)
            sb = tl.load(sb_ptrs + kb)
            if BLOCK_N > 128:
                acc += p * (sa[:, None] * sb[None, :])
            else:
                acc += p * (sa[:, None] * sb)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K

        c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, acc.to(C.dtype.element_ty))


# --------------------------------------------------------------------------- #
# python entry points
# --------------------------------------------------------------------------- #
def _check(a_fp8, s_a, b_fp8, s_b):
    M, K = a_fp8.shape
    N, Kb = b_fp8.shape
    assert K == Kb, (a_fp8.shape, b_fp8.shape)
    assert K % BLOCK == 0 and N % BLOCK == 0, "requires K, N multiples of 128"
    assert a_fp8.stride(1) == 1 and b_fp8.stride(1) == 1, "need K-contiguous operands"
    assert s_a.shape == (M, K // BLOCK), s_a.shape
    assert s_b.shape == (N // BLOCK, K // BLOCK), s_b.shape
    assert s_a.stride(1) == 1 and s_b.stride(1) == 1
    return M, N, K


def gemm(a_fp8, s_a, b_fp8, s_b, out=None):
    M, N, K = _check(a_fp8, s_a, b_fp8, s_b)
    c = torch.empty((M, N), device=a_fp8.device, dtype=torch.bfloat16) if out is None else out
    grid = lambda META: (  # noqa: E731
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    _kb_fp8_gemm[grid](
        a_fp8,
        b_fp8,
        s_a,
        s_b,
        c,
        M,
        N,
        K,
        a_fp8.stride(0),
        b_fp8.stride(0),
        s_a.stride(0),
        s_b.stride(0),
        c.stride(0),
    )
    return c


_NUM_SMS = None


def gemm_persistent(a_fp8, s_a, b_fp8, s_b, out=None):
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(a_fp8.device).multi_processor_count
    M, N, K = _check(a_fp8, s_a, b_fp8, s_b)
    c = torch.empty((M, N), device=a_fp8.device, dtype=torch.bfloat16) if out is None else out
    grid = lambda META: (  # noqa: E731
        min(_NUM_SMS, triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"])),
    )
    _kb_fp8_gemm_persistent[grid](
        a_fp8,
        b_fp8,
        s_a,
        s_b,
        c,
        M,
        N,
        K,
        a_fp8.stride(0),
        b_fp8.stride(0),
        s_a.stride(0),
        s_b.stride(0),
        c.stride(0),
        NUM_SMS=_NUM_SMS,
    )
    return c
