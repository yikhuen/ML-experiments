"""Qwen/Qwen3.8-27B vLLM engine — tuned for single-H100 speculative decoding throughput."""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
# Opt out of auto-enabled breakable CUDA graphs (avoid graph-split overhead on the decode path).
os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")

from vllm import LLM, SamplingParams

# Speculative decoding config (None disables speculation).
SPECULATIVE_CONFIG = {"method": "mtp", "num_speculative_tokens": 2}


def build_engine(model_id: str):
    kwargs = dict(
        model=model_id,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        enforce_eager=False,  # CUDA graphs
        compilation_config={"mode": 3},  # VLLM_COMPILE: torch.compile + inductor fusions (default here was NONE)
        max_num_seqs=64,  # hybrid mamba: must be <= mamba cache blocks for cudagraph capture
        language_model_only=True,
        async_scheduling=True,  # overlap CPU scheduling with GPU step
    )
    if SPECULATIVE_CONFIG is not None:
        kwargs["speculative_config"] = dict(SPECULATIVE_CONFIG)
    return LLM(**kwargs)


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
