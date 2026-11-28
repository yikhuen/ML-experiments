"""Diagnostic probe: inspect tokenizer/eos semantics, chat-template rendering, base-policy
failure modes, and the token cost of the optimal 3-round protocol.

Read-only w.r.t. eval_swarm.py (imported, never modified).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_swarm import MODEL_ID, SwarmCommEpisode, make_problems, num_to_words  # noqa: E402


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print("=== tokenizer ===")
    print("eos_token:", repr(tok.eos_token), tok.eos_token_id)
    print("pad_token:", repr(tok.pad_token), tok.pad_token_id)
    print("im_end id:", tok.convert_tokens_to_ids("<|im_end|>"))
    print("endoftext id:", tok.convert_tokens_to_ids("<|endoftext|>"))

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print("gen_config eos:", model.generation_config.eos_token_id)
    print("gen_config pad:", model.generation_config.pad_token_id)

    prob = make_problems(1, 4, seed_offset=1000)[0]
    ep = SwarmCommEpisode(prob)
    print("\n=== problem ===", prob)

    hist = [
        {"role": "system", "content": ep.system_prompt(0)},
        {"role": "user", "content": ep.user_prompt(0)},
    ]
    rendered = tok.apply_chat_template(hist, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("\n=== rendered prompt (agent 0) ===")
    print(rendered)
    print("prompt tokens:", len(tok(rendered)["input_ids"]))

    # --- base policy behaviour, round 1, all agents ---
    print("\n=== BASE round-1 generations ===")
    histories = [
        [
            {"role": "system", "content": ep.system_prompt(i)},
            {"role": "user", "content": ep.user_prompt(i)},
        ]
        for i in range(ep.n)
    ]
    prompts = [
        tok.apply_chat_template(h, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for h in histories
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
    plen = enc["input_ids"].shape[1]
    for i in range(ep.n):
        gen_ids = out[i, plen:]
        n_tok = int((gen_ids != tok.eos_token_id).sum().item())
        gen = tok.decode(gen_ids, skip_special_tokens=True).strip()
        obs, done = ep.step(i, gen)
        print(f"\n-- agent {i} ({ep.names[i]}, num={ep.nums[i]}={num_to_words(ep.nums[i])}) tokens={n_tok}")
        print("GEN:", repr(gen[:400]))
        print("OBS:", obs, "| done:", done)

    # --- token cost of the optimal protocol ---
    print("\n=== optimal protocol token costs ===")
    for label, s in [
        ("broadcast", 'TOOL: message(to="all", text="13")'),
        ("read", "TOOL: read_messages()"),
        ("submit_bare", "#### [13, 55, 86, 98]"),
        ("submit_trace4", "have 13 55 86 98 | min 13 | min 55 | min 86 | min 98\n#### [13, 55, 86, 98]"),
        ("submit_trace6", "have 7 58 61 98 99 99 | min 7 | min 58 | min 61 | min 98 | min 99 | min 99\n#### [7, 58, 61, 98, 99, 99]"),
    ]:
        print(f"{label:16s} {len(tok(s)['input_ids']):4d} tokens  {s!r}")

    # --- what the OBS looks like after a scripted broadcast round ---
    print("\n=== scripted expert: OBS strings ===")
    ep2 = SwarmCommEpisode(prob)
    for i in range(ep2.n):
        obs, _ = ep2.step(i, f'TOOL: message(to="all", text="{ep2.nums[i]}")')
        print(f"r1 agent{i} OBS: {obs}")
    for i in range(ep2.n):
        obs, _ = ep2.step(i, "TOOL: read_messages()")
        print(f"r2 agent{i} OBS: {obs}")
    obs, done = ep2.step(0, f"#### {sorted(ep2.nums)}".replace("'", ""))
    print("r3 agent0 OBS:", obs, "| done:", done, "| solved:", ep2.solved)


if __name__ == "__main__":
    main()
