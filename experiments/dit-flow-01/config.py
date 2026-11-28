"""Configs for dit-flow-01 (see DESIGN.md §3, §4.1, §6)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

RESOLUTIONS = (64, 128, 256, 512)
RES_ID = {r: i for i, r in enumerate(RESOLUTIONS)}


@dataclass
class ModelConfig:
    dim: int = 512
    depth: int = 12
    heads: int = 8
    patch: int = 8
    mlp_ratio: float = 4.0
    text_dim: int = 512  # CLIP ViT-B/32 text hidden size
    pooled_dim: int = 512  # CLIP ViT-B/32 projection dim
    n_res: int = len(RESOLUTIONS)
    rope_span: float = 64.0  # normalized RoPE coordinate span (DESIGN §4.1)


@dataclass
class TrainConfig:
    # Micro-step order inside one optimizer step: largest first so OOM shows up on step 0 (DESIGN §3.1).
    micro_step_order: tuple[int, ...] = (512, 256, 128, 64)
    micro_bs: dict[int, int] = field(default_factory=lambda: {64: 64, 128: 32, 256: 16, 512: 8})
    loss_weights: dict[int, float] = field(default_factory=lambda: {64: 1.0, 128: 1.0, 256: 1.0, 512: 1.0})
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.0
    # DESIGN §6 says 1k warmup for a 20k-step run; the worker's 900 s job cap only allows ~1-2k steps,
    # so warmup is shortened to keep most of the run at full LR.
    warmup_steps: int = 200
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    cfg_dropout: float = 0.1
    shift_base: float = 128.0  # s_r = max(1, r / shift_base) (DESIGN §3.3)
    max_steps: int = 20_000
    # Wall-clock budget for the training loop. Remote jobs are hard-capped at 900 s and data prep +
    # caching + eval + sampling must fit in the same job.
    time_budget_s: float = 540.0
    max_samples: int = 512
    # Keep only source images whose short side is >= the largest bucket, so the 512px bucket never trains on
    # bicubic upsamples (34% of the first 512 images were < 512px). Loads the whole dataset, then filters.
    min_native_side: int = 512
    n_val: int = 32
    val_ts: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
    eval_every: int = 500
    log_every: int = 25
    seed: int = 0
    sample_steps: int = 50
    cfg_scale: float = 4.0
    n_sample_prompts: int = 4
    stratified_t: bool = True
    compile_blocks: bool = True  # regional torch.compile of MM-DiT blocks (2x faster 512px micro-step)
    cuda_graphs: bool = True  # one CUDA graph per resolution micro-step (removes 1-CPU launch overhead)


def get_config(name: str) -> tuple[ModelConfig, TrainConfig]:
    if name == "default":
        return ModelConfig(), TrainConfig()
    if name == "smoke":
        return ModelConfig(dim=256, depth=4, heads=4), TrainConfig(eval_every=10, log_every=5, warmup_steps=10)
    raise ValueError(f"unknown config {name!r}")


def to_jsonable(cfg) -> dict:
    d = asdict(cfg)
    return {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in d.items()}
