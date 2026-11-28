"""READ-ONLY Reference Implementation: Fine-Grained Block-Scaled FP8 GEMM (1x128 A, 128x128 B).
DO NOT MODIFY THIS FILE.
"""
from __future__ import annotations

import torch
import torch.nn as nn

BLOCK = 128


class Model(nn.Module):
    """Computes C = A_dequant @ B_dequant^T in BF16 where:
      A_fp8: (M, K) float8_e4m3fn, s_a: (M, K // 128) float32 (1x128 per-token group scales)
      B_fp8: (N, K) float8_e4m3fn, s_b: (N // 128, K // 128) float32 (128x128 block scales)
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        a_fp8: torch.Tensor,
        s_a: torch.Tensor,
        b_fp8: torch.Tensor,
        s_b: torch.Tensor,
    ) -> torch.Tensor:
        M, K = a_fp8.shape
        N, _ = b_fp8.shape
        kb = K // BLOCK
        nb = N // BLOCK
        a_dq = (a_fp8.float().view(M, kb, BLOCK) * s_a.float().unsqueeze(-1)).view(M, K).to(torch.bfloat16)
        b_dq = (
            b_fp8.float().view(nb, BLOCK, kb, BLOCK) * s_b.float().view(nb, 1, kb, 1)
        ).view(N, K).to(torch.bfloat16)
        return torch.matmul(a_dq, b_dq.t())


def get_inputs(M: int = 4096, N: int = 4096, K: int = 4096, seed: int = 0, device: str = "cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    a_raw = torch.randn(M, K, device=device, dtype=torch.float32, generator=gen)
    b_raw = torch.randn(N, K, device=device, dtype=torch.float32, generator=gen)

    # Fine-grained 1x128 activation scaling
    a_blk = a_raw.view(M, K // BLOCK, BLOCK)
    s_a = (a_blk.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
    a_fp8 = (a_blk / s_a.unsqueeze(-1)).clamp(-448.0, 448.0).view(M, K).to(torch.float8_e4m3fn)

    # Blockwise 128x128 weight scaling
    b_blk = b_raw.view(N // BLOCK, BLOCK, K // BLOCK, BLOCK)
    s_b = (b_blk.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-6)
    b_fp8 = (b_blk / s_b.view(N // BLOCK, 1, K // BLOCK, 1)).clamp(-448.0, 448.0).view(N, K).to(torch.float8_e4m3fn)
    return a_fp8, s_a.contiguous(), b_fp8, s_b.contiguous()
