"""READ-ONLY Held-Out Evaluator for Qwen/Qwen3.5-122B-A10B on 8x H100 (MiMo-V2.6 GRS/GAR).

DO NOT MODIFY THIS FILE.
Evaluates a base or LoRA/full checkpoint of `Qwen/Qwen3.5-122B-A10B` using vLLM TP=8 on the 12
held-out validation environments from `mimo_envs.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, str(Path(__file__).parent))
import mimo_envs

MODEL_ID = "Qwen/Qwen3.5-122B-A10B"


def evaluate_checkpoint(model_path: str = MODEL_ID, lora_path: str | None = None, tp: int = 8) -> dict:
    t0 = time.perf_counter()
    _, val_tasks = mimo_envs.get_splits()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    prompts = []
    for t in val_tasks:
        msgs = [
            {"role": "system", "content": "Solve the coding problem cleanly and concisely. Output ONLY one ```python ... ``` block."},
            {"role": "user", "content": t["prompt"]},
        ]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(s)

    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        enforce_eager=True,
        language_model_only=True,
        enable_lora=bool(lora_path),
        max_lora_rank=64 if lora_path else 16,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    lora_req = LoRARequest("rl_adapter", 1, lora_path) if lora_path else None
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)

    per_task = []
    out_toks = []
    for task, o in zip(val_tasks, outs):
        txt = o.outputs[0].text
        out_toks.append(len(o.outputs[0].token_ids))
        sc = mimo_envs.verify_rollout(task, txt)
        per_task.append({"task_id": task["task_id"], "out_tokens": len(o.outputs[0].token_ids), **sc})

    n = len(per_task)
    return {
        "model_path": model_path,
        "lora_path": lora_path,
        "val_n": n,
        "val_pass_at_1": round(sum(int(x["passed"]) for x in per_task) / n, 4),
        "val_grs_score": round(sum(x["r_grs"] for x in per_task) / n, 4),
        "mean_output_tokens": round(sum(out_toks) / n, 1),
        "hack_rate": round(sum(int(x["is_hack"]) for x in per_task) / n, 4),
        "eval_wall_s": round(time.perf_counter() - t0, 2),
        "per_task": per_task,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--lora", default=None)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    res = evaluate_checkpoint(args.model, args.lora, args.tp)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=2))


if __name__ == "__main__":
    main()
