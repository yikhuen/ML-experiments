"""Starter Gated DeltaNet Kernel — replace with high-speed chunked WY Triton / CUDA kernel on H100."""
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
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        return self._ref(q, k, v, g, beta)
