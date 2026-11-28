"""Optimized Qwen/Qwen3.8-27B vLLM engine for single-H100 speculative decoding.

The engine configuration lives in ``DEFAULT_CFG`` below, which holds the *best
known passing* configuration -- running ``eval_specdec.py`` with no extra
environment reproduces the committed ``metrics.json``.

For sweeps, ``sweep.py`` overrides individual keys through the ``SPEC_CFG``
environment variable (a JSON object). This keeps experimentation out of the
committed default path.
"""

from __future__ import annotations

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
    # --- speculative decoding ---
    # Native MTP head shipped in the 27B checkpoint (mtp_num_hidden_layers=1,
    # resolved by vLLM to model_type "qwen3_5_mtp"). k=3 measured best.
    "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
    # --- extra passthrough kwargs ---
    "extra": {},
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
    kwargs.update(cfg.get("extra") or {})
    return kwargs


def build_engine(model_id: str):
    cfg = _load_cfg()
    kwargs = _engine_kwargs(model_id, cfg)
    printable = {k: v for k, v in kwargs.items() if k != "model"}
    print(f"[spec_engine] engine kwargs: {json.dumps(printable, default=str, sort_keys=True)}", flush=True)
    return LLM(**kwargs)


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
