"""Qwen/Qwen3.8-27B vLLM engine — tuned for single-H100 speculative decoding throughput."""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams
from vllm.config.speculative import SpeculativeConfig

# Speculative decoding config (None disables speculation).
SPECULATIVE_CONFIG = {"method": "draft_model", "model": "Qwen/Qwen3.5-0.8B", "num_speculative_tokens": 3}

_QWEN35_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text")
_orig_hf_config_override = SpeculativeConfig.hf_config_override


def _draft_model_hf_config_override(hf_config, *args, **kwargs):
    # vLLM 0.34 unconditionally rewrites any qwen3_5 draft config into the
    # Qwen3_5MTP head arch, which breaks method="draft_model" with a standalone
    # Qwen3.5 checkpoint. Keep standalone qwen3_5 drafts as full LMs.
    if getattr(hf_config, "model_type", None) in _QWEN35_TYPES:
        return hf_config
    return _orig_hf_config_override(hf_config, *args, **kwargs)


def build_engine(model_id: str):
    kwargs = dict(
        model=model_id,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        enforce_eager=False,  # CUDA graphs
        max_num_seqs=64,  # hybrid mamba: must be <= mamba cache blocks for cudagraph capture
        compilation_config={"max_cudagraph_capture_size": 512},  # draft GDN needs seqs*(k+2) tokens captured
        language_model_only=True,
        enable_prefix_caching=False,  # draft_model + hybrid GDN draft fails in mamba "align" cache mode
    )
    if SPECULATIVE_CONFIG is not None:
        if SPECULATIVE_CONFIG.get("method") == "draft_model":
            SpeculativeConfig.hf_config_override = staticmethod(_draft_model_hf_config_override)
        kwargs["speculative_config"] = dict(SPECULATIVE_CONFIG)
    return LLM(**kwargs)


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
