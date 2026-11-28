"""Qwen/Qwen3.8-27B vLLM engine — tuned for single-H100 speculative decoding throughput.

The committed CONFIG defaults are the configuration that is evaluated/reported.
For sweeps only, `SPEC_OVERRIDES='{"key": value, ...}'` shallow-merges into CONFIG
(e.g. `SPEC_OVERRIDES='{"speculative_config": {"method": "mtp", "num_speculative_tokens": 3}}'`).
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
# iter 9: opt out of vLLM's auto-enabled breakable CUDA graphs. Without a compiled submodule this
# makes vLLM fall back FULL_AND_PIECEWISE -> FULL_DECODE_ONLY: decode/verify steps stay fully
# graph-captured, prefill runs eager (same kernels as the eager greedy reference). Same throughput
# (1562 vs 1560-1617 tok/s noise band) but fidelity 0.927 -> 0.9725, pref32 0.905 -> 0.983.
# Must be set before LLM() spawns the EngineCore process (inherited via env).
os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")

from vllm import LLM, SamplingParams

CONFIG: dict = {
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "gpu_memory_utilization": 0.90,
    "enforce_eager": False,  # iter 1: enable CUDA graphs (vLLM 0.34 keeps compilation mode NONE; mode=3 gave no gain, iter 8)
    "max_num_seqs": 32,  # eval batch is 24; hybrid Mamba cache limits CUDA-graph capture (default 1024 fails)
    "language_model_only": True,
    # iter 6: no prefix caching (distinct prompts) -> Mamba/GDN cache mode "none" instead of "align"
    "enable_prefix_caching": False,
    # iter 2: native MTP head; sweep k=1..5 -> 1262/1520/1608/1478/1229 tok/s, k=3 best
    # (iter 10: k=4 re-checked under FULL_DECODE_ONLY -> 1405 tok/s, still worse)
    "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
}


def _resolved_config() -> dict:
    cfg = dict(CONFIG)
    overrides = os.environ.get("SPEC_OVERRIDES")
    if overrides:
        cfg.update(json.loads(overrides))
    cfg = {k: v for k, v in cfg.items() if v is not None}
    print(f"[spec_engine] LLM config: {json.dumps(cfg, sort_keys=True)}", flush=True)
    return cfg


def build_engine(model_id: str):
    return LLM(model=model_id, **_resolved_config())


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
