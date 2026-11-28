"""Optimized vLLM serving engine for single-H100 Qwen2.5-7B-Instruct throughput.

Env knobs (AR_*) exist only for screening several hypotheses in one remote job; the committed
defaults are always the current best-kept configuration (see results.tsv).
"""

from __future__ import annotations

import os

# Env fix (not an optimization): the worker's system nvcc is CUDA 12.4, which cannot
# JIT-compile FlashInfer 0.7.3's sampling kernel (`--compress-mode=size` unsupported).
# Greedy decoding doesn't need it; fall back to vLLM's PyTorch sampler.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

if os.environ.get("AR_FP8_MARLIN", "0") == "1":
    # exp7 knob: force FP8 weight-only (W8A16) Marlin kernels instead of W8A8 CUTLASS
    os.environ["VLLM_TEST_FORCE_FP8_MARLIN"] = "1"

from vllm import LLM, SamplingParams

from draft_utils import padded_draft

SPEC_K = int(os.environ.get("AR_SPEC_K", "4"))  # 0 disables speculative decoding
ASYNC_SCHED = os.environ.get("AR_ASYNC", "0") == "1"  # exp4 knob
KV_DTYPE = os.environ.get("AR_KV_DTYPE", "auto")  # exp5 knob: "fp8" for FP8 KV cache
DRAFT_QUANT = os.environ.get("AR_DRAFT_QUANT", "")  # exp6 knob: "fp8" quantizes the draft only
TARGET_QUANT = os.environ.get("AR_TARGET_QUANT", "")  # exp2/exp7 knob: "fp8" for target weights


def build_engine(model_id: str):
    spec = None
    if SPEC_K > 0:
        # exp3: speculative decoding with cached Qwen2.5-0.5B-Instruct draft (same tokenizer)
        spec = {
            "method": "draft_model",
            "model": padded_draft("Qwen/Qwen2.5-0.5B-Instruct", target_vocab=152064),
            "num_speculative_tokens": SPEC_K,
        }
        if DRAFT_QUANT:
            spec["quantization"] = DRAFT_QUANT
    kwargs = {}
    if ASYNC_SCHED:
        kwargs["async_scheduling"] = True
    if TARGET_QUANT:
        kwargs["quantization"] = TARGET_QUANT
    return LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        enforce_eager=False,  # exp1: CUDA graphs (FULL_AND_PIECEWISE) + torch.compile
        speculative_config=spec,
        kv_cache_dtype=KV_DTYPE,
        **kwargs,
    )


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    # Fidelity fix (not an optimization): the eval reference is HF greedy generate(), which
    # still applies Qwen2.5-Instruct's generation_config repetition_penalty=1.05. Match it.
    params = SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
