"""Baseline vLLM serving engine — edit freely to maximize single-H100 throughput."""

from __future__ import annotations

from vllm import LLM, SamplingParams


def build_engine(model_id: str):
    return LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        enforce_eager=True,
    )


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
