"""Starter Block-Scaled FP8 GEMM Kernel — replace with fused Hopper FP8 Tensor-Core Triton / CUDA kernel."""
from __future__ import annotations

import torch
import torch.nn as nn

from ref_impl import Model as RefModel


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._ref = RefModel()

    def forward(
        self,
        a_fp8: torch.Tensor,
        s_a: torch.Tensor,
        b_fp8: torch.Tensor,
        s_b: torch.Tensor,
    ) -> torch.Tensor:
        return self._ref(a_fp8, s_a, b_fp8, s_b)
