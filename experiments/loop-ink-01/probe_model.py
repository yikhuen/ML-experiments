"""Probe: how does `eval_loops.py`'s load path actually behave on H100?

Checks, in order:
  1. Which class `AutoModelForCausalLM` resolves `inkling2_loop` to.
  2. Whether the checkpoint (saved as `Inkling2LoopForConditionalGeneration`) loads into that
     class WITHOUT missing/unexpected keys (i.e. are the weights real or randomly initialised?).
  3. Whether the NVFP4 (modelopt) quantization loads at all on sm_90 (H100), and the memory cost.
  4. The chat template / tokenizer behaviour (does it inject a thinking block?).
  5. A greedy sanity generation at the default 3 passes, and at 1 / 6 passes by flipping
     `loop_num_passes`, to confirm the native loop honours arbitrary pass counts.

Writes nothing except stdout + probe_model.log.
"""

from __future__ import annotations

import json
import sys
import time

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"


def log(*a):
    print(*a, flush=True)


def main() -> None:
    log("torch", torch.__version__, "transformers", transformers.__version__)
    log("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))

    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    log("config class:", type(cfg).__name__, "| model_type:", cfg.model_type)
    log("architectures:", cfg.architectures)
    tc = cfg.text_config
    log(
        "text: layers=%d hidden=%d loop=[%d,%d) passes=%d gate_rank=%d"
        % (
            tc.num_hidden_layers,
            tc.hidden_size,
            tc.loop_layer_index_start,
            tc.loop_layer_index_end,
            tc.loop_num_passes,
            tc.loop_gate_rank,
        )
    )
    log("total_num_hidden_layers (p=3):", tc.total_num_hidden_layers)
    log("layer_types:", tc.layer_types)
    log("quantization_config:", getattr(cfg, "quantization_config", None))

    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
    )

    log("CAUSAL_LM mapping for inkling2_loop:", MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("inkling2_loop"))
    log("CAUSAL_LM mapping for inkling2_loop_text:", MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("inkling2_loop_text"))
    log("IMG_TEXT mapping for inkling2_loop:", MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES.get("inkling2_loop"))

    # ---- register so the read-only evaluator's AutoModelForCausalLM path resolves ----
    from transformers.models.inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopForConditionalGeneration,
    )

    AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)
    log("registered Inkling2LoopConfig -> Inkling2LoopForConditionalGeneration")

    # ---- 2/3: load exactly like the read-only evaluator does, but ask for loading info ----
    t0 = time.time()
    model, info = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        output_loading_info=True,
    )
    log("load seconds: %.1f" % (time.time() - t0))
    log("model class:", type(model).__name__)
    log("inner text model:", type(getattr(model, "model", None)).__name__)
    for k, v in info.items():
        v = list(v)
        log(f"loading_info[{k}]: n={len(v)} sample={v[:12]}")
    log("cuda mem allocated GB: %.2f" % (torch.cuda.memory_allocated() / 1e9))
    log("n params: %.3f B" % (sum(p.numel() for p in model.parameters()) / 1e9))
    dts = {}
    for n, p in model.named_parameters():
        dts[str(p.dtype)] = dts.get(str(p.dtype), 0) + 1
    log("param dtypes:", dts)

    mcfg = model.config
    log("model.config class:", type(mcfg).__name__)
    log("has text_config:", hasattr(mcfg, "text_config"))
    log("top-level children:", [n for n, _ in model.named_children()])
    log("model.model children:", [n for n, _ in model.model.named_children()])
    tm = model.model.language_model
    log("text model class:", type(tm).__name__)
    log("text model config loop_num_passes:", tm.config.loop_num_passes)
    log("n decoder layers:", len(tm.layers))
    log("layer classes:", [type(l).__name__ for l in tm.layers])
    log("has message_input:", hasattr(tm, "message_input"), tuple(tm.message_input.query.shape))

    # ---- 4: tokenizer / chat template ----
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    msgs = [{"role": "user", "content": "What is 2+2? Reply with only the number."}]
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    log("--- chat template render ---")
    log(repr(txt))
    log("eos:", tok.eos_token, tok.eos_token_id, "| pad:", tok.pad_token, tok.pad_token_id)
    log("padding_side:", tok.padding_side)

    # ---- 5: greedy generation at several pass counts via native loop_num_passes ----
    prompt = (
        "Follow the directed pointer chain from start node N01 for exactly 4 hops using these edges: "
        "N03->N04, N01->N02, N02->N03, N04->N05, N07->N08.\n"
        "What is the final node after 4 hops? Reply with ONLY the final node ID like N12."
    )
    enc = tok(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda")
    log("prompt tokens:", enc["input_ids"].shape)

    for p in (1, 3, 6):
        tm.config.loop_num_passes = p
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=24, do_sample=False)
        gen = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        log(f"[p={p}] {time.time()-t0:.1f}s total_layers={tm.config.total_num_hidden_layers} -> {gen!r}")

    # cache-layer structure check at p=6
    tm.config.loop_num_passes = 6
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache(config=tm.config)
    log("fresh DynamicCache layers:", len(cache.layers))
    with torch.no_grad():
        model(**enc, cache=cache, use_cache=True)
    log("after forward (p=6) cache layers:", len(cache.layers), "expected:", 24 + 5 * 12)
    log("is_sliding:", cache.is_sliding)
    log("per-layer seq len:", [cache.layers[i].get_seq_length() if hasattr(cache.layers[i], "get_seq_length") else None for i in range(len(cache.layers))])

    log("PROBE OK")


if __name__ == "__main__":
    sys.exit(main())
