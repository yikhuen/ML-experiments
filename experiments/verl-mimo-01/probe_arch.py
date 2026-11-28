"""One-shot diagnostic: what does Qwen3.5-122B-A10B actually look like, and what can verl/vLLM do with it?

Answers the questions that the verl config depends on, without loading 250 GB of weights:
  1. Real module names (from the safetensors index) -> valid PEFT `target_modules`.
  2. Which attention projections exist on full-attention vs linear-attention (GatedDeltaNet) layers.
  3. Whether the chat template accepts `enable_thinking=False` (eval_mimo.py relies on it).
  4. Which HF auto-class verl will pick, and which attention impls are importable.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path


def find_index() -> Path:
    cands = list(Path("/cache/hf/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots").glob("*/model.safetensors.index.json"))
    if not cands:
        raise SystemExit("could not locate model.safetensors.index.json")
    return cands[0]


def main() -> None:
    idx = json.loads(find_index().read_text())
    keys = list(idx["weight_map"].keys())
    print(f"[probe] {len(keys)} tensors in index")

    # --- 1/2: module-name taxonomy -------------------------------------------------
    # Strip the trailing .weight/.bias and the layer index to get module "kinds".
    leaf = collections.Counter()
    for k in keys:
        parts = k.split(".")
        if parts[-1] in ("weight", "bias"):
            parts = parts[:-1]
        if parts:
            leaf[parts[-1]] += 1
    print("\n[probe] leaf module names (name: count):")
    for name, c in sorted(leaf.items(), key=lambda kv: -kv[1]):
        print(f"   {name:34s} {c}")

    # Show the full parameter list for one full-attention layer and one linear-attention layer.
    cfgp = find_index().parent / "config.json"
    cfg = json.loads(cfgp.read_text())
    layer_types = cfg["text_config"]["layer_types"]
    full_i = layer_types.index("full_attention")
    lin_i = layer_types.index("linear_attention")

    for label, i in (("full_attention", full_i), ("linear_attention", lin_i)):
        pat = re.compile(rf"\.layers\.{i}\.")
        sub = sorted({re.sub(r"\.\d+\.", ".N.", k) for k in keys if pat.search(k)})
        print(f"\n[probe] layer {i} ({label}) params ({len(sub)} distinct shapes):")
        for s in sub:
            print(f"   {s}")

    # Non-text (vision / mtp / embedding) top-level prefixes.
    prefixes = collections.Counter(k.split(".")[0] + "." + (k.split(".")[1] if "." in k[len(k.split(".")[0]) + 1 :] else "") for k in keys)
    print("\n[probe] top-level prefixes:")
    for p, c in sorted(prefixes.items(), key=lambda kv: -kv[1])[:15]:
        print(f"   {p:40s} {c}")

    # --- 3: chat template ----------------------------------------------------------
    print("\n[probe] chat template:")
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-122B-A10B")
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        base = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print(f"   default  : {base!r}")
        try:
            nothink = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            print(f"   nothink  : {nothink!r}")
            print(f"   enable_thinking=False accepted: True (changes output: {nothink != base})")
        except TypeError as e:
            print(f"   enable_thinking=False REJECTED (TypeError): {e}")
    except Exception as e:
        print(f"   tokenizer failed: {type(e).__name__}: {e}")

    # --- 4: verl auto-class + attention impls -------------------------------------
    print("\n[probe] verl/HF plumbing:")
    try:
        from transformers import AutoConfig

        from verl.utils.model import get_hf_auto_model_class

        hf_cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-122B-A10B")
        print(f"   config class        : {type(hf_cfg).__name__}")
        print(f"   model_type          : {hf_cfg.model_type}")
        print(f"   verl auto-class     : {get_hf_auto_model_class(hf_cfg).__name__}")
    except Exception as e:
        print(f"   verl auto-class failed: {type(e).__name__}: {e}")

    for mod in ("flash_attn", "flash_attn_2_cuda"):
        try:
            __import__(mod)
            print(f"   {mod:20s}: available")
        except Exception:
            print(f"   {mod:20s}: MISSING")

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        print(f"   attn impls          : {sorted(ALL_ATTENTION_FUNCTIONS.keys())}")
    except Exception as e:
        print(f"   attn impls failed   : {type(e).__name__}: {e}")

    # vLLM LoRA support for this architecture.
    try:
        from vllm.model_executor.models.registry import ModelRegistry

        arch = cfg["architectures"][0]
        cls = ModelRegistry._try_load_model_cls(arch) if hasattr(ModelRegistry, "_try_load_model_cls") else None
        print(f"   vLLM arch {arch}: resolved={cls is not None}")
        if cls is not None:
            print(f"   vLLM supports_lora  : {getattr(cls, 'supports_lora', 'n/a')}")
            print(f"   vLLM packed_modules : {getattr(cls, 'packed_modules_mapping', 'n/a')}")
    except Exception as e:
        print(f"   vLLM lora probe failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
