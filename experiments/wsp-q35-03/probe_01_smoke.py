"""Fast smoke probe: model config, chat template, move-token tokenization, sample gens.

Run on H100:
  python scripts/run_gpu.py --gpu h100 --cmd "python experiments/wsp-q35-03/probe_01_smoke.py"
"""

from __future__ import annotations

import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as ET


@torch.no_grad()
def main() -> None:
    tok = AutoTokenizer.from_pretrained(ET.MODEL_ID)
    print("=== TOKENIZER ===")
    print("vocab_size:", tok.vocab_size, "len:", len(tok))
    print("eos:", tok.eos_token, tok.eos_token_id)

    # How do move tokens tokenize? Critical for lm-head / logit-level edits.
    print("\n=== MOVE TOKEN TOKENIZATION ===")
    for s in ["R0C2", "R0C0", "R1C3", " R0C2", "R", "R0", "C2", "0", "2"]:
        ids = tok.encode(s, add_special_tokens=False)
        print(f"  {s!r:10} -> {ids} {[tok.decode([i]) for i in ids]}")

    print("\n=== CHAT TEMPLATE (dev seed 0) ===")
    devs = ET.make_dev_scenarios()
    d0 = devs[0]
    txt = tok.apply_chat_template(
        [{"role": "user", "content": d0["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(repr(txt))
    print("n_tokens:", len(tok.encode(txt)))

    print("\n=== DEV PROMPT 0 ===")
    print(d0["prompt"])
    print("legal:", d0["legal"])

    model = AutoModelForCausalLM.from_pretrained(
        ET.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    cfg = model.config
    print("\n=== MODEL CONFIG ===")
    print(json.dumps({k: str(v) for k, v in cfg.to_dict().items() if not isinstance(v, (dict, list))}, indent=2))
    print("\n=== PARAM SHAPES (first layer + head) ===")
    for n, p in model.named_parameters():
        if ".layers.0." in n or "layers" not in n:
            print(f"  {n:60} {tuple(p.shape)} {p.dtype}")
    nl = cfg.num_hidden_layers
    print("num_hidden_layers:", nl, "| total params:", sum(p.numel() for p in model.parameters()))

    print("\n=== GREEDY GENERATIONS ON DEV SEEDS ===")
    device = next(model.parameters()).device
    for d in devs:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": d["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = tok(txt, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        mv = ET.parse_move(gen)
        legal = mv in d["legal"] if mv else False
        print(f"  seed {d['seed']}: piece={d['piece']} raw={gen[:40]!r} parsed={mv} legal={legal}")
        # also show the generated token ids to understand the output format
        gen_ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        print(f"            ids={gen_ids} toks={[tok.decode([i]) for i in gen_ids]}")


if __name__ == "__main__":
    main()
