"""Qwen/Qwen3.8-27B vLLM engine tuned for single-H100 speculative-decoding throughput.

The engine configuration is selected by the ``SPEC_PRESET`` environment variable so that a
single workspace upload can sweep many candidate configs on the remote GPU worker. The
default preset is always the best *fidelity-passing* configuration found so far, so running
``python experiments/spec-q38-03/eval_specdec.py`` with no environment variables set
reproduces the committed best ``metrics.json``.

Fidelity note: the evaluator decodes greedily (temperature=0.0). Speculative decoding with
vLLM's default ``rejection_sample_method="standard"`` is *lossless* under greedy decoding --
a drafted token is kept only if it equals the target model's own argmax. Every preset below
therefore changes only *how fast* tokens are produced, never which tokens are produced.
Lossy accept-rate knobs (``rejection_sample_method="synthetic"``/``"fly"``) are deliberately
not used: they would inflate tok/s by accepting tokens the target model would not emit.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams

# Best fidelity-passing preset found so far (updated as the campaign progresses).
DEFAULT_PRESET = "cudagraph"

# Shared across every preset: matches the evaluator's reference engine settings.
BASE: dict = {
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "gpu_memory_utilization": 0.90,
    "language_model_only": True,
}


def _preset(name: str) -> dict:
    """Return the extra LLM kwargs for a named preset."""
    # --- row 0: untouched baseline -------------------------------------------------
    if name == "baseline":
        return {"enforce_eager": True}

    # --- iter 1: CUDA graphs / torch.compile instead of eager execution ------------
    if name == "cudagraph":
        return {"enforce_eager": False}

    if name == "cudagraph_async":
        return {"enforce_eager": False, "async_scheduling": True}

    raise KeyError(f"unknown SPEC_PRESET: {name!r}")


def build_engine(model_id: str):
    name = os.environ.get("SPEC_PRESET", DEFAULT_PRESET).strip() or DEFAULT_PRESET
    kwargs = {**BASE, **_preset(name)}
    print(f"[spec_engine] preset={name} kwargs={kwargs}", flush=True)
    return LLM(model=model_id, **kwargs)


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
