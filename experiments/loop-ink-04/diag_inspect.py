"""Diagnostic: load Inkling-2-Mini, inspect loop config / module layout / cache layout, time default generation.

Run: python scripts/run_gpu.py --gpu h100 --cmd "python experiments/loop-ink-04/diag_inspect.py"
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from eval_loops import MODEL_ID, extract_node, make_multihop_benchmark  # noqa: E402


def main() -> None:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    # NOTE: stock AutoModelForCausalLM has no mapping for the top-level Inkling2LoopConfig (only the text config),
    # so the evaluator's AutoModelForCausalLM.from_pretrained raises unless the mapping is registered first.
    AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    print(f"[load] {time.time() - t0:.1f}s  class={type(model).__name__}")
    print("[mem] allocated GB:", round(torch.cuda.memory_allocated() / 2**30, 2))

    cfg = model.config
    tcfg = cfg.get_text_config()
    print("[cfg] text cfg class:", type(tcfg).__name__)
    for k in (
        "num_hidden_layers", "loop_layer_index_start", "loop_layer_index_end", "loop_num_passes",
        "loop_gate_rank", "total_num_hidden_layers", "n_layers_per_attn_res_block", "hidden_size",
        "_attn_implementation",
    ):
        print(f"   {k} = {getattr(tcfg, k, '<missing>')}")
    print("   layer_types =", tcfg.layer_types)
    print("   same text cfg object on text model:", end=" ")

    # locate the text model
    text_model = None
    for name, mod in model.named_modules():
        if type(mod).__name__ == "Inkling2LoopTextModel":
            text_model = mod
            print(f"text model at '{name}', config is tcfg: {mod.config is tcfg}")
            break
    assert text_model is not None
    for i, layer in enumerate(text_model.layers):
        print(f"   layer {i:2d}: {type(layer).__name__}  boundary={layer.is_block_boundary}")

    # param dtypes / sanity of gate weights
    dtypes = {}
    for n, p in model.named_parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    print("[params] by dtype:", {k: f"{v/1e9:.3f}B" for k, v in dtypes.items()})
    L6 = text_model.layers[6]
    for gname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
        g = getattr(L6, gname)
        print(
            f"   L6.{gname}: down {g.down_proj.weight.float().norm():.4f} "
            f"forget {g.forget_gate_proj.weight.float().norm():.4f} "
            f"message {g.message_gate_proj.weight.float().norm():.4f}"
        )
    print("   message_input.query norm:", text_model.message_input.query.float().norm().item(),
          tuple(text_model.message_input.query.shape))

    items = make_multihop_benchmark()
    print("[prompt example]\n" + items[0]["prompt"])
    for kwargs in ({}, {"reasoning_effort": "none"}):
        msgs = [{"role": "user", "content": items[0]["prompt"]}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
        print(f"[template {kwargs}] tail: {txt[-160:]!r}  head: {txt[:120]!r}")

    lens = []
    for it in items:
        txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                      add_generation_prompt=True)
        lens.append(len(tok(txt)["input_ids"]))
    print("[prompt token lens] min/max:", min(lens), max(lens))

    # default generate, inspect cache layout
    device = next(model.parameters()).device
    for kwargs in ({}, {"reasoning_effort": "none"}):
        n_ok = 0
        t1 = time.time()
        for idx in (0, 1, 8, 9, 16, 17, 24, 25):
            it = items[idx]
            txt = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                          add_generation_prompt=True, **kwargs)
            enc = tok(txt, return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=48, do_sample=False, return_dict_in_generate=True)
            gen_ids = out.sequences[0, enc["input_ids"].shape[1]:]
            raw = tok.decode(gen_ids, skip_special_tokens=False)
            clean = tok.decode(gen_ids, skip_special_tokens=True)
            ok = extract_node(clean) == it["answer"]
            n_ok += ok
            print(f"   [{kwargs}] {it['id']} ans={it['answer']} ok={ok} raw={raw!r}")
        print(f"   [{kwargs}] 8 items: {n_ok}/8 correct, {time.time() - t1:.1f}s")
        cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
        if cache is not None:
            print("   cache type:", type(cache).__name__, "n layers:", len(cache.layers))
            for li in (0, 5, 6, 17, 23, 24, 35, 36, 47):
                if li < len(cache.layers):
                    lay = cache.layers[li]
                    keys = getattr(lay, "keys", None)
                    print(f"     cache layer {li}: {type(lay).__name__} keys={None if keys is None else tuple(keys.shape)}")
        else:
            print("   no cache on generate output; fields:", list(out.keys()))


if __name__ == "__main__":
    main()
