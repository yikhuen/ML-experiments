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
DEFAULT_PRESET = "mtp3"

# Cached small sibling used for draft-model speculative decoding (exact vocab match).
DRAFT_MODEL = "Qwen/Qwen3.5-0.8B"

# Shared across every preset: matches the evaluator's reference engine settings.
BASE: dict = {
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "gpu_memory_utilization": 0.90,
    "language_model_only": True,
}

# Qwen3.8-27B is a hybrid linear-attention model: every decode sequence holds one Mamba
# state block, and at gpu_memory_utilization=0.90 only ~349 such blocks fit alongside the
# 54 GB of bf16 weights. vLLM therefore refuses CUDA-graph capture at the default
# max_num_seqs=1024. The evaluator submits 24 prompts, so a cap of 32 keeps the whole
# batch resident (identical concurrency to the baseline) while allowing capture.
CG: dict = {"enforce_eager": False, "max_num_seqs": 32}


def _preset(name: str) -> dict:
    """Return the extra LLM kwargs for a named preset."""
    # --- row 0: untouched baseline -------------------------------------------------
    if name == "baseline":
        return {"enforce_eager": True}

    # --- iter 1: CUDA graphs / torch.compile instead of eager execution ------------
    if name == "cudagraph":
        return {**CG}

    if name == "cudagraph_async":
        return {**CG, "async_scheduling": True}

    # --- iter 2: native MTP speculative decoding (k sweep) -------------------------
    # The target checkpoint ships its own MTP head (mtp_num_hidden_layers=1), which
    # vLLM resolves to model_type "qwen3_5_mtp"; `model` defaults to the target repo,
    # so method + num_speculative_tokens is all that is required.
    if name.startswith("mtp") and name[3:].isdigit():
        k = int(name[3:])
        return {**CG, "speculative_config": {"method": "mtp", "num_speculative_tokens": k}}

    # --- iter 3: draft-model speculative decoding with the cached 0.8B sibling -----
    # Qwen3.5-0.8B shares the qwen3_5 architecture and the exact 248320-token vocab,
    # so it can draft for the 27B target with no vocab remapping.
    if name.startswith("draft") and name[5:].isdigit():
        k = int(name[5:])
        return {
            **CG,
            "speculative_config": {
                "method": "draft_model",
                "model": DRAFT_MODEL,
                "num_speculative_tokens": k,
                "draft_tensor_parallel_size": 1,
            },
        }

    # --- iter 4: prompt-lookup (n-gram) and suffix-automaton drafting --------------
    # Zero extra weights: drafts come from repeated token spans in the prompt/output.
    if name == "ngram":
        return {
            **CG,
            "speculative_config": {
                "method": "ngram",
                "num_speculative_tokens": 3,
                "prompt_lookup_min": 2,
                "prompt_lookup_max": 4,
            },
        }

    if name == "suffix":
        return {
            **CG,
            "speculative_config": {"method": "suffix", "num_speculative_tokens": 3},
        }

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
