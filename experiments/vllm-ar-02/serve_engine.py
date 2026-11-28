"""Baseline vLLM serving engine — edit freely to maximize single-H100 throughput."""

from __future__ import annotations

import os

# Env fix (not an optimization): the worker's system nvcc is CUDA 12.4, which cannot
# JIT-compile FlashInfer 0.7.3's sampling kernel (`--compress-mode=size` unsupported).
# Greedy decoding doesn't need it; fall back to vLLM's PyTorch sampler.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams

from draft_utils import padded_draft

SPEC_K = int(os.environ.get("AR_SPEC_K", "4"))  # sweep knob; 0 disables speculative decoding


def build_engine(model_id: str):
    spec = None
    if SPEC_K > 0:
        # exp3: speculative decoding with cached Qwen2.5-0.5B-Instruct draft (same tokenizer)
        spec = {
            "method": "draft_model",
            "model": padded_draft("Qwen/Qwen2.5-0.5B-Instruct", target_vocab=152064),
            "num_speculative_tokens": SPEC_K,
        }
    return LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        enforce_eager=False,  # exp1: CUDA graphs (FULL_AND_PIECEWISE) + torch.compile
        speculative_config=spec,
    )


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    # Fidelity fix (not an optimization): the eval reference is HF greedy generate(), which
    # still applies Qwen2.5-Instruct's generation_config repetition_penalty=1.05. Match it.
    params = SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
