"""Workaround for vLLM 0.34: SpeculativeConfig.compose_draft_hf_overrides applies
hf_config_override to *every* draft config, which rewrites any `qwen3_5` checkpoint
(including the standalone Qwen/Qwen3.5-0.8B draft) into the `Qwen3_5MTP` head
architecture -> `Qwen3_5MTP.forward() missing 'hidden_states'` crash.

Only imported when speculative_config.method == "draft_model". Requires the engine
core to run in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) so the patch is visible.
"""
from __future__ import annotations

import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm.config.speculative import SpeculativeConfig  # noqa: E402

_orig = SpeculativeConfig.hf_config_override
STANDALONE_DRAFTS = ("Qwen3.5-0.8B",)


def _patched(hf_config, transformers_mtp_overrides=None):
    name = str(getattr(hf_config, "_name_or_path", "") or "")
    if any(d in name for d in STANDALONE_DRAFTS):
        return hf_config  # keep the real Qwen3_5ForConditionalGeneration draft arch
    return _orig(hf_config, transformers_mtp_overrides)


SpeculativeConfig.hf_config_override = staticmethod(_patched)
print("[draft_patch] patched SpeculativeConfig.hf_config_override for standalone qwen3_5 drafts", flush=True)
