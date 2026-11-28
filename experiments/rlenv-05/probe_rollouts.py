"""Diagnostic probe (not part of the graded eval): dump what Qwen3.5-9B actually emits.

Mirrors eval_rlenv.py's generation settings exactly (same model, chat template,
temperature, top_p, max_new_tokens and code extractor) but prints per-rollout
diagnostics instead of rewards:

  - generated token count and whether generation hit the 512-token cap
  - whether a closed ```python fence was found (the extractor needs one)
  - whether the extracted text even compiles
  - the head/tail of each generation

Usage (remote):
  python scripts/run_gpu.py --gpu h100 --timeout 900 \
      --cmd "python experiments/rlenv-05/probe_rollouts.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import eval_rlenv as E  # noqa: E402
import env_suite  # noqa: E402

K = 2  # rollouts per env for the probe


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    envs = env_suite.build_environments()

    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        E.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    sys_msg = (
        "You are a skilled Python programmer. Solve the problem accurately and concisely. "
        "Output ONLY a single clean ```python ... ``` code block implementing the requested interface."
    )

    prompts = []
    for env in envs:
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": env["prompt"]},
        ]
        try:
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(text)

    rows = []
    for idx, prompt in enumerate(prompts):
        batch = [prompt] * K
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=E.MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for row in range(K):
            new_ids = gen[row, in_len:]
            kept = [t for t in new_ids.tolist() if t != tok.pad_token_id]
            raw = tok.decode(new_ids, skip_special_tokens=True)
            code = E.extract_python_code(raw)
            closed_fence = raw.count("```") >= 2
            try:
                compile(code, "<c>", "exec")
                compiles = True
            except Exception:
                compiles = False
            rows.append(
                {
                    "env_id": envs[idx]["env_id"],
                    "prompt_tokens": in_len,
                    "gen_tokens": len(kept),
                    "capped": len(kept) >= E.MAX_NEW_TOKENS,
                    "fence": closed_fence,
                    "compiles": compiles,
                    "raw": raw,
                }
            )

    print("=" * 100)
    print(f"{'env_id':<34} {'ptok':>5} {'gtok':>5} {'capped':>7} {'fence':>6} {'compiles':>9}")
    print("=" * 100)
    for r in rows:
        print(
            f"{r['env_id']:<34} {r['prompt_tokens']:>5} {r['gen_tokens']:>5} "
            f"{str(r['capped']):>7} {str(r['fence']):>6} {str(r['compiles']):>9}"
        )

    print()
    print("=" * 100)
    print("GENERATION TAILS (last 240 chars) for rollouts the extractor could not compile")
    print("=" * 100)
    for r in rows:
        if r["compiles"]:
            continue
        print(f"\n----- {r['env_id']} (gen_tokens={r['gen_tokens']}, fence={r['fence']}) -----")
        print("HEAD:", repr(r["raw"][:200]))
        print("TAIL:", repr(r["raw"][-240:]))

    capped = sum(1 for r in rows if r["capped"])
    nofence = sum(1 for r in rows if not r["fence"])
    nocompile = sum(1 for r in rows if not r["compiles"])
    print()
    print(f"rollouts: {len(rows)} | hit 512-token cap: {capped} | no closed fence: {nofence} | not compilable: {nocompile}")


if __name__ == "__main__":
    main()
