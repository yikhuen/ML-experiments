"""Throwaway probe: dump defaults + docstrings for vLLM config knobs of interest.

Not part of the eval path. Run on the remote H100 worker:
    python scripts/run_gpu.py --gpu h100-vllm --timeout 180 \
        --cmd "python experiments/spec-q38-04/probe_cfg.py"
"""

from __future__ import annotations

import dataclasses
import re

from vllm.config import CompilationConfig, SpeculativeConfig

SPEC_KEYS = [
    "parallel_drafting",
    "enable_adaptive_verification",
    "use_local_argmax_reduction",
    "enforce_eager",
    "index_share_for_mtp_iteration",
    "rejection_sample_method",
    "draft_sample_method",
    "attention_backend",
    "num_speculative_tokens_per_batch_size",
    "disable_eagle_block_drop",
    "disable_lookahead_block_hashes",
    "synthetic_acceptance_length",
    "draft_lm_head_quantization",
    "quantization",
    "kv_cache_dtype",
]

COMP_KEYS = [
    "cudagraph_mode",
    "cudagraph_capture_sizes",
    "max_cudagraph_capture_size",
    "max_decode_cudagraph_capture_tokens",
    "decode_cudagraph_capture_request_sizes",
    "max_decode_cudagraph_capture_requests",
    "cudagraph_decoder_replay",
    "decoder_replay_cudagraph_capture_sizes",
    "mode",
    "use_inductor_graph_partition",
]


def show(cls, names: list[str]) -> None:
    flds = {f.name: f for f in dataclasses.fields(cls)}
    doc = cls.__doc__ or ""
    for n in names:
        f = flds.get(n)
        if f is None:
            print(f"--- {n} | MISSING")
            continue
        if f.default is not dataclasses.MISSING:
            default = repr(f.default)
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            try:
                default = repr(f.default_factory())  # type: ignore[misc]
            except Exception:
                default = "<factory>"
        else:
            default = "<required>"
        print(f"--- {n} | default={default} | type={f.type}")
        # vLLM documents dataclass fields as the comment block above them, which
        # pdoc-style tooling folds into the class docstring; grep it out.
        m = re.search(rf"^\s*{re.escape(n)}:.*?$\n(.*?)(?=^\s*\w+:|\Z)", doc, re.M | re.S)
        if m:
            txt = re.sub(r"\s+", " ", m.group(1)).strip()
            if txt:
                print(f"    {txt[:500]}")


def main() -> None:
    import vllm

    print("vllm", vllm.__version__)
    print("########## SpeculativeConfig")
    show(SpeculativeConfig, SPEC_KEYS)
    print("########## CompilationConfig")
    show(CompilationConfig, COMP_KEYS)

    # Source-level docs are the reliable place for these; print the inline comments.
    import inspect

    src = inspect.getsource(SpeculativeConfig)
    for key in ("parallel_drafting", "enable_adaptive_verification",
                "use_local_argmax_reduction", "index_share_for_mtp_iteration",
                "num_speculative_tokens_per_batch_size", "enforce_eager"):
        m = re.search(rf"\n(    (?:#[^\n]*\n    )*){key}\s*:", src)
        print(f"\n===== src doc: {key} =====")
        if m:
            print(m.group(1).strip())
        idx = src.find(f"{key}:")
        if idx >= 0:
            print("    >>", re.sub(r"\s+", " ", src[idx:idx + 260]))


if __name__ == "__main__":
    main()
