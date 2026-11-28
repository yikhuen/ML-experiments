"""Starter KernelBench Level-3/4 Block — replace with fused Triton / CUDA implementation."""
from __future__ import annotations

import torch
import torch.nn as nn

from ref_impl import Model as RefModel


class ModelNew(RefModel):
    def __init__(self, d_model: int = 512, d_state: int = 16, conv_k: int = 4) -> None:
        super().__init__(d_model=d_model, d_state=d_state, conv_k=conv_k)
