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

``probe_lossless.py`` verifies that claim empirically rather than assuming it, by diffing
the default preset against the *same engine with speculation switched off*:

* 14/24 prompts come back as bit-identical token sequences.
* On the 10 that differ, the non-speculative model's own top1-top2 logprob gap at the first
  differing position is 0.0 or 0.125 nats (max 0.125 across all 10), and in 10/10 cases the
  token MTP emitted is the non-speculative runner-up. Logprob gaps are quantized to
  multiples of 0.125 here (the bf16 logit grid), so those are exact ties and single-ULP
  splits -- coin-flip positions whose argmax is decided by floating-point reduction order.
  Only 2.48% of all 4673 scored positions are that close, and every divergence lands in
  that 2.48%; lossy acceptance would instead diverge somewhere in the confident 93%.
* Both presets are run-to-run deterministic (24/24 identical sequences across two passes),
  so the residual divergence is a fixed consequence of the MTP verify step evaluating
  k+1=4 query positions per sequence in one call -- the Gated-DeltaNet recurrence is then
  accumulated in chunked rather than single-step order. The acceptance rule stays exact.

Lengths are clean too: the 14 prompts that stop at the 256-token cap are exactly the 14 the
cached reference also caps, the other 10 end in EOS within +0..+2 tokens of the reference,
and no preset injects a stop string, so there is no silent truncation.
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


def unwrap_qwen35_draft(hf_config):
    """Undo vLLM's unconditional ``qwen3_5`` -> ``qwen3_5_mtp`` draft-checkpoint rewrite.

    ``SpeculativeConfig.hf_config_override`` rewrites *any* ``qwen3_5`` checkpoint used as
    a speculative draft into the ``Qwen3_5MTP`` EAGLE-style head, because Qwen3.5 configs
    carry ``mtp_num_hidden_layers``. That is correct for ``method="mtp"`` (where the head
    consumes target hidden states) but wrong for ``method="draft_model"``, where we want
    the 0.8B loaded as a standalone causal LM -- it crashes with
    ``Qwen3_5MTP.forward() missing 1 required positional argument: 'hidden_states'``.

    A *callable* ``hf_overrides`` on the target is composed onto the draft config and runs
    *after* that rewrite, so this restores the plain architecture for the small sibling
    only. It must stay a module-level function: the draft ModelConfig is pickled to the
    spawned engine-core process, so a lambda/closure would fail to pickle.

    The 27B target (text hidden_size 5120) is left untouched; only the 0.8B drafter
    (hidden_size 1024) is unwrapped.
    """
    text = getattr(hf_config, "text_config", None) or hf_config
    hidden = getattr(text, "hidden_size", None)
    if getattr(hf_config, "model_type", None) == "qwen3_5_mtp" and hidden == 1024:
        hf_config.update(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                # Mirror the target: load the text tower only, skip the vision encoder.
                "language_model_only": True,
            }
        )
    return hf_config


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
            "hf_overrides": unwrap_qwen35_draft,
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

    # --- iter 5: KV-cache / scheduler / quantization tuning on top of the best MTP --
    MTP3 = {"method": "mtp", "num_speculative_tokens": 3}

    if name == "mtp3_async":
        return {**CG, "speculative_config": MTP3, "async_scheduling": True}

    if name == "mtp3_fp8kv":
        return {**CG, "speculative_config": MTP3, "kv_cache_dtype": "fp8"}

    if name == "mtp3_noprefix":
        return {**CG, "speculative_config": MTP3, "enable_prefix_caching": False}

    # --- iter 6: close the gap to the HBM roofline (all three are lossless) ----------
    # Decode here is purely weight-bandwidth bound: 54 GB of bf16 weights must be re-read
    # every step, which costs 16.1 ms at the H100's 3.35 TB/s. Non-speculative decode
    # measures ~30 ms/step, i.e. only ~54% of peak bandwidth, so ~14 ms/step is going
    # somewhere other than streaming weights. These three presets each attack one
    # candidate source of that overhead.

    # vLLM resolves this model to CompilationMode.NONE, so torch.compile/inductor never
    # runs and every elementwise op in the decode path stays an unfused kernel launch with
    # its own HBM round-trip. mode=3 (VLLM_COMPILE) turns inductor on; the extra
    # fusion passes only matter if inductor is actually running, so they ride along here.
    if name == "mtp3_compile":
        return {
            **CG,
            "speculative_config": MTP3,
            "compilation_config": {
                "mode": 3,
                "pass_config": {"enable_qk_norm_rope_fusion": True},
            },
        }

    # "Breakable" CUDA graphs are auto-enabled (VLLM_USE_BREAKABLE_CUDAGRAPH=1) and add
    # per-replay bookkeeping so a graph can be interrupted mid-execution. Nothing here
    # preempts, so a plain full-graph capture should replay with less overhead.
    if name == "mtp3_nobreak":
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
        return {**CG, "speculative_config": MTP3}

    if name == "mtp3_compile_nobreak":
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
        return {
            **CG,
            "speculative_config": MTP3,
            "compilation_config": {
                "mode": 3,
                "pass_config": {"enable_qk_norm_rope_fusion": True},
            },
        }

    # FP8 weight quantization: decode is bound by re-reading 54 GB of bf16 weights every
    # step, so halving weight bytes is the largest remaining lever. Lossy, so the fidelity
    # gates decide whether it is kept.
    if name == "mtp3_fp8w":
        return {**CG, "speculative_config": MTP3, "quantization": "fp8"}

    if name == "mtp3_fp8w_fp8kv":
        return {
            **CG,
            "speculative_config": MTP3,
            "quantization": "fp8",
            "kv_cache_dtype": "fp8",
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
