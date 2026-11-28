"""Baseline vLLM serving engine — edit freely to maximize single-H100 throughput."""

from __future__ import annotations

import os

# Environment workaround (not a perf change): the worker's system nvcc is 12.4 while
# torch is cu130, so FlashInfer 0.7.3's JIT sampling kernel fails to compile
# (`nvcc fatal: Unknown option '--compress-mode=size'`). Use vLLM's native torch
# sampler instead; with temperature=0 (greedy) the result is identical.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import json  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

from vllm import LLM, SamplingParams  # noqa: E402

DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
NUM_SPEC_TOKENS = int(os.environ.get("AR_SPEC_K", "4"))  # env override only for k-sweeps


def _padded_draft(target_id: str) -> str:
    """Return a local copy of the draft whose (tied) embedding is zero-padded to the
    target's vocab_size. Qwen2.5-0.5B and -7B share the exact same tokenizer; only the
    embedding padding differs (151936 vs 152064 rows), which vLLM rejects. Built once,
    outside the timed region, into an ephemeral, gitignored dir next to this file."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig

    out = Path(__file__).with_name("_draft_padded")
    target_vocab = AutoConfig.from_pretrained(target_id).vocab_size
    # Key on the weights file: run_gpu.py writes small artifacts back locally and never
    # uploads *.safetensors, so a stale config-only dir must trigger a rebuild.
    if (out / "model.safetensors").exists():
        return str(out)
    src = Path(snapshot_download(DRAFT_ID))
    out.mkdir(exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name != "config.json":
            shutil.copy(f, out / f.name)
    cfg = json.loads((src / "config.json").read_text())
    assert cfg.get("tie_word_embeddings", False), "expects tied embeddings"
    tensors = {}
    for shard in sorted(src.glob("*.safetensors")):
        tensors.update(load_file(shard))
    emb = tensors["model.embed_tokens.weight"]
    pad = torch.zeros(target_vocab - emb.shape[0], emb.shape[1], dtype=emb.dtype)
    tensors["model.embed_tokens.weight"] = torch.cat([emb, pad]).contiguous()
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    cfg["vocab_size"] = target_vocab
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    return str(out)


def build_engine(model_id: str):
    return LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        enforce_eager=False,  # exp1: CUDA graphs + torch.compile (vLLM default compilation)
        # exp4: draft-model speculative decoding with the pre-cached 0.5B sibling
        speculative_config={"model": _padded_draft(model_id), "num_speculative_tokens": NUM_SPEC_TOKENS},
    )


def generate_batch(engine, prompts: list[str], max_new_tokens: int) -> list[str]:
    # Match the reference's decoding semantics: eval_serve's HF `generate(do_sample=False)`
    # still applies Qwen2.5-Instruct's generation_config.json repetition_penalty=1.05,
    # whereas an explicit vLLM SamplingParams defaults to 1.0.
    params = SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=max_new_tokens)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    return [o.outputs[0].text for o in outputs]
