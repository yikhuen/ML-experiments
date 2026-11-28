"""Baseline vLLM serving engine — edit freely to maximize single-H100 throughput."""

from __future__ import annotations

import os

# Environment workaround (not a perf change): the worker's system nvcc is 12.4 while
# torch is cu130, so FlashInfer 0.7.3's JIT sampling kernel fails to compile
# (`nvcc fatal: Unknown option '--compress-mode=size'`). Use vLLM's native torch
# sampler instead; with temperature=0 (greedy) the result is identical.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams  # noqa: E402


def build_engine(model_id: str):
    return LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        enforce_eager=False,  # exp1: CUDA graphs + torch.compile (vLLM default compilation)
        # exp4: draft-model speculative decoding with the pre-cached 0.5B sibling
        speculative_config={"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4},
    )


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    # Match the reference's decoding semantics: eval_serve's HF `generate(do_sample=False)`
    # still applies Qwen2.5-Instruct's generation_config.json repetition_penalty=1.05,
    # whereas an explicit vLLM SamplingParams defaults to 1.0.
    params = SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
