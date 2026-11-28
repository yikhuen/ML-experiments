"""Held-out exact-match evaluator for Qwen2.5-7B-Instruct (base or LoRA checkpoint)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from math_data import get_dataset, verify_response


def evaluate(model_path: str, base_model: str = "Qwen/Qwen2.5-7B-Instruct", max_new_tokens: int = 192) -> dict:
    _, val = get_dataset()
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if Path(model_path).exists() and (Path(model_path) / "adapter_config.json").exists():
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base, model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    correct = 0
    batch_size = 20
    for i in range(0, len(val), batch_size):
        batch = val[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": ex["question"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for ex in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(new_toks, skip_special_tokens=True)
        for txt, ex in zip(texts, batch):
            correct += int(verify_response(txt, ex["answer"]) > 0.5)

    return {
        "model_path": model_path,
        "val_n": len(val),
        "val_correct": correct,
        "val_accuracy": round(correct / len(val), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    args = p.parse_args()
    print(json.dumps(evaluate(args.model, args.base), indent=2))


if __name__ == "__main__":
    main()
