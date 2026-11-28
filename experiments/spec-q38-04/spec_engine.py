"""Optimized Qwen/Qwen3.8-27B vLLM engine for single-H100 speculative decoding.

The engine configuration lives in ``DEFAULT_CFG`` below, which holds the *best
known passing* configuration -- running ``eval_specdec.py`` with no extra
environment reproduces the committed ``metrics.json``.

For sweeps, ``sweep.py`` overrides individual keys through the ``SPEC_CFG``
environment variable (a JSON object). This keeps experimentation out of the
committed default path.
"""

from __future__ import annotations

import functools
import json
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams

# --------------------------------------------------------------------------
# Best known passing configuration (reproduces committed metrics.json).
# --------------------------------------------------------------------------
DEFAULT_CFG: dict = {
    # --- core model / memory ---
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "gpu_memory_utilization": 0.90,
    "language_model_only": True,
    "kv_cache_dtype": None,  # None -> vLLM default ("auto")
    # --- execution mode ---
    # CUDA graphs are a large win (+25%) but capture requires max_num_seqs to fit
    # in the available Mamba state blocks (~349 at gpu_mem_util=0.90) -- the stock
    # default of 1024 aborts capture on this hybrid linear-attention model.
    "enforce_eager": False,
    "compilation_config": None,
    # async_scheduling measured as a no-op for this offline batch workload.
    "async_scheduling": None,
    # --- scheduler / batching ---
    "max_num_seqs": 32,
    "max_num_batched_tokens": None,
    "enable_chunked_prefill": None,
    "enable_prefix_caching": None,
    # --- draft-model arch repair hook (see restore_draft_causal_lm) ---
    "hf_overrides": None,
    # --- speculative decoding ---
    # Native MTP head shipped in the 27B checkpoint (mtp_num_hidden_layers=1,
    # resolved by vLLM to model_type "qwen3_5_mtp"). k=3 measured best.
    "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
    # --- extra passthrough kwargs ---
    "extra": {},
}


def _restore_draft_arch(hf_config, arch: str):
    """Repair the draft config for `method="draft_model"` with Qwen/Qwen3.5-0.8B.

    `SpeculativeConfig.hf_config_override` rewrites *any* `qwen3_5` checkpoint
    that carries `mtp_num_hidden_layers` into an eagle-style `Qwen3_5MTP` head.
    The 0.8B sibling carries that field too, so a standalone draft model is
    mis-built as an MTP head and the autoregressive speculator then crashes with
    `Qwen3_5MTP.forward() missing 1 required positional argument: 'hidden_states'`.

    vLLM composes a *callable* target `hf_overrides` after that rewrite for the
    draft config, so this restores a normal decoder architecture. The 0.8B
    checkpoint also ships `visual.*` weights, which a text-only loader rejects
    ("no module or parameter named 'visual'"), so `language_model_only` is set
    the same way the 27B target sets it.

    Guarded on hidden_size==1024 so the 27B target and its real MTP draft (hidden
    size 5120) are untouched. Must stay module-level to remain picklable for the
    spawned engine-core process.
    """
    archs = list(getattr(hf_config, "architectures", None) or [])
    text_config = getattr(hf_config, "text_config", hf_config)
    if archs and archs[0] in ("Qwen3_5MTP", "Qwen3_5MoeMTP"):
        if getattr(text_config, "hidden_size", None) == 1024:
            hf_config.update({"architectures": [arch], "language_model_only": True})
    return hf_config


HF_OVERRIDE_HOOKS = {
    # text-only decoder class
    "restore_draft_causal_lm": functools.partial(
        _restore_draft_arch, arch="Qwen3_5ForCausalLM"
    ),
    # mirrors exactly what the 27B target uses (multimodal wrapper + lm-only)
    "restore_draft_condgen": functools.partial(
        _restore_draft_arch, arch="Qwen3_5ForConditionalGeneration"
    ),
}


def _load_cfg() -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CFG.items()}
    raw = os.environ.get("SPEC_CFG", "").strip()
    if raw:
        override = json.loads(raw)
        if not isinstance(override, dict):
            raise TypeError("SPEC_CFG must be a JSON object")
        unknown = set(override) - set(DEFAULT_CFG)
        if unknown:
            raise KeyError(f"Unknown SPEC_CFG keys: {sorted(unknown)}")
        cfg.update(override)
    return cfg


def _coerce_compilation_config(value):
    """Allow ``cudagraph_mode`` to be given as a plain string in ``SPEC_CFG``.

    ``CompilationConfig.cudagraph_mode`` is a ``CUDAGraphMode`` enum whose
    *values* are ints, so pydantic will not accept the human-readable name
    ("FULL_AND_PIECEWISE") that is natural to write in a JSON config. Map names
    through the enum here so sweep configs stay readable JSON.
    """
    if not isinstance(value, dict):
        return value
    mode = value.get("cudagraph_mode")
    if isinstance(mode, str):
        from vllm.config import CUDAGraphMode

        value = dict(value)
        value["cudagraph_mode"] = CUDAGraphMode[mode.upper()]
    return value


def _engine_kwargs(model_id: str, cfg: dict) -> dict:
    kwargs: dict = {
        "model": model_id,
        "dtype": cfg["dtype"],
        "max_model_len": cfg["max_model_len"],
        "gpu_memory_utilization": cfg["gpu_memory_utilization"],
        "language_model_only": cfg["language_model_only"],
        "enforce_eager": cfg["enforce_eager"],
    }
    for key in (
        "kv_cache_dtype",
        "compilation_config",
        "async_scheduling",
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "speculative_config",
    ):
        if cfg.get(key) is not None:
            kwargs[key] = cfg[key]
    if "compilation_config" in kwargs:
        kwargs["compilation_config"] = _coerce_compilation_config(kwargs["compilation_config"])
    if cfg.get("hf_overrides"):
        kwargs["hf_overrides"] = HF_OVERRIDE_HOOKS[cfg["hf_overrides"]]
    kwargs.update(cfg.get("extra") or {})
    return kwargs


def effective_cfg() -> dict:
    """The resolved config (DEFAULT_CFG + any SPEC_CFG override). For reporting."""
    return _load_cfg()


def sampling_params(max_new_tokens: int) -> SamplingParams:
    """Single source of truth for sampling, shared with ``audit_fidelity.py``.

    Greedy (``temperature=0.0``) with no truncation-inducing stop strings: the
    only length bound is the evaluator's own ``max_tokens`` cap, which the
    cached BF16 reference was generated under too.
    """
    return SamplingParams(temperature=0.0, max_tokens=max_new_tokens)


def build_engine(model_id: str):
    cfg = _load_cfg()
    kwargs = _engine_kwargs(model_id, cfg)
    printable = {k: v for k, v in kwargs.items() if k != "model"}
    print(f"[spec_engine] engine kwargs: {json.dumps(printable, default=str, sort_keys=True)}", flush=True)
    return LLM(**kwargs)


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    outputs = engine.generate(prompts, sampling_params(max_new_tokens), use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
