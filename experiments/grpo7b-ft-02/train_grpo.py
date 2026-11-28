#!/usr/bin/env python3
"""GRPO post-training of Qwen2.5-7B-Instruct on the math_data.py TRAIN split.

Pipeline (single process, single H100):
  1. baseline : held-out val accuracy of the untrained base model, measured with
                the *provided* evaluator `eval_math.evaluate` (unmodified).
  2. train    : GRPO on the TRAIN split only, reward = the *provided* verifier
                `math_data.verify_response` (exact-match on \\boxed{}).
  3. final    : held-out val accuracy of the LoRA-trained policy, measured with
                the same provided evaluator, reloaded from the saved adapter.
  4. report   : baseline vs final accuracy, reward curve, KL stats -> metrics.json

Why a hand-written GRPO loop instead of `trl.GRPOTrainer`:
  `trl` is NOT installed on the worker (no module, no dist-info, absent from
  `pip list`) while PyPI *is* reachable. Rather than depend on a live
  `pip install` of an API surface this script cannot verify at author time,
  the GRPO objective is implemented explicitly here (~200 lines) so every term
  is auditable and self-checked at runtime.

Algorithm (Shao et al. 2024, GRPO), per optimizer step:
  * sample G completions for each of B train prompts  (G*B rollouts)
  * r_i = verify_response(completion_i, gold)                   in {0, 1}
  * group-relative advantage  A_i = (r_i - mean_g(r)) / (std_g(r) + eps)
  * token-level clipped surrogate, minus beta * KL(pi || pi_ref)
        L = -E_i [ 1/|o_i| * sum_t ( min(rho*A, clip(rho,1+-eps)*A) - beta*KL_t ) ]
    with rho = exp(logpi - logpi_old) and the k3 KL estimator
        KL_t = exp(ref-cur) - (ref-cur) - 1   >= 0
  * one inner update per rollout batch (strictly on-policy => rho == 1), AdamW
    on LoRA params only. pi_ref is the frozen base model, obtained for free by
    disabling the LoRA adapter.

Design decisions that matter for correctness (see also integrity_checks in
metrics.json):
  * Rollout length == eval length (192 new tokens). The fixed evaluator only
    allows 192 new tokens, so training with a longer budget would reward
    chains-of-thought that get truncated at eval time.
  * Rollouts use an explicitly constructed GenerationConfig. Qwen2.5-Instruct
    ships generation_config.json with temperature=0.7/top_k=20/top_p=0.8/
    repetition_penalty=1.05; inheriting those would make the sampling
    distribution differ from the logprobs used in the ratio (silently
    off-policy). We sample with top_k=0, top_p=1.0, repetition_penalty=1.0 and
    divide logits by the same temperature when scoring.
  * lora_dropout=0.0 so the scoring pass matches the sampling distribution.
  * The val split is NEVER trained on, and train/val disjointness is asserted.
  * Wall-clock deadline aware: the worker hard-caps a job at 900s, so training
    stops early enough to always leave room for the final eval + report.

Usage:
  python experiments/grpo7b-ft-02/train_grpo.py                  # full pipeline
  python experiments/grpo7b-ft-02/train_grpo.py --phase selftest # cheap 0.5B loop test
  python experiments/grpo7b-ft-02/train_grpo.py --phase baseline # baseline eval only
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# The script's own directory is sys.path[0] when run as a file, so the provided
# (unmodified) task modules import directly.
from math_data import get_dataset, verify_response, extract_answer
from eval_math import evaluate as provided_evaluate

HERE = Path(__file__).resolve().parent
T_START = time.time()


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    model: str = "Qwen/Qwen2.5-7B-Instruct"

    # GRPO
    prompts_per_step: int = 8          # B: distinct train prompts per optimizer step
    num_generations: int = 8           # G: completions per prompt (group size)
    max_completion_length: int = 192   # MUST match eval_math.py's max_new_tokens
    max_prompt_length: int = 256
    temperature: float = 1.0
    beta: float = 0.02                 # KL coefficient vs frozen base policy
    epsilon: float = 0.2               # PPO-style clip range
    scale_rewards: bool = True         # divide advantage by group std (classic GRPO)
    loss_type: str = "seq_mean_token_mean"  # or "token_mean"

    # optimisation
    learning_rate: float = 2e-5
    warmup_steps: int = 3
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    weight_decay: float = 0.0

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )

    # execution
    max_steps: int = 10_000            # effectively bounded by the time budget
    micro_batch_grad: int = 8          # sequences per fwd/bwd micro-batch
    micro_batch_nograd: int = 16       # sequences per scoring micro-batch
    seed: int = 0
    time_budget_s: float = 840.0       # whole-process wall clock budget
    final_eval_reserve_s: float = 0.0  # 0 => estimate from the measured baseline eval
    log_n_samples: int = 4

    def dict(self) -> dict:
        d = asdict(self)
        d["lora_target_modules"] = list(self.lora_target_modules)
        return d


def log(msg: str) -> None:
    print(f"[{time.time() - T_START:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def load_splits() -> tuple[list[dict], list[dict]]:
    """Load the provided dataset and assert the split hygiene we rely on."""
    train, val = get_dataset()  # defaults (500/100) -- same call eval_math.py makes
    train_q = {ex["question"] for ex in train}
    val_q = {ex["question"] for ex in val}
    overlap = train_q & val_q
    if overlap:
        raise RuntimeError(
            f"train/val leakage: {len(overlap)} shared questions, e.g. {next(iter(overlap))[:120]!r}"
        )
    log(f"data: {len(train)} train / {len(val)} val, disjoint "
        f"({len(train_q)} unique train questions), gold answers are integers")
    return train, val


# ----------------------------------------------------------------------------- model
def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # left padding for batched generation
    return tok


def load_policy(cfg: Config, model_name: str):
    """Base model + fresh LoRA adapter. Base weights stay frozen => they are pi_ref."""
    from peft import LoraConfig, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.config.use_cache = True
    lcfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"policy: {model_name} | trainable {n_train / 1e6:.1f}M / {n_total / 1e9:.2f}B "
        f"({100 * n_train / n_total:.3f}%) | dtype bf16")
    return model, trainable


def build_generation_config(cfg: Config, tok, num_return_sequences: int = 1) -> GenerationConfig:
    """Explicit sampling config: do NOT inherit Qwen's shipped sampling defaults.

    `num_return_sequences` lives inside the config because transformers 5.x
    deprecates passing generation arguments alongside a `generation_config`.
    """
    return GenerationConfig(
        do_sample=True,
        temperature=cfg.temperature,
        top_k=0,
        top_p=1.0,
        min_p=None,
        repetition_penalty=1.0,
        max_new_tokens=cfg.max_completion_length,
        num_return_sequences=num_return_sequences,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )


# ----------------------------------------------------------------------------- GRPO core
def build_prompt_texts(tok, examples: list[dict]) -> list[str]:
    """Identical prompt construction to eval_math.py (chat template, gen prompt)."""
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": ex["question"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex in examples
    ]


def completion_mask_from_ids(ids: torch.Tensor, eos_ids: list[int]) -> torch.Tensor:
    """1 up to and including the first EOS; all-ones if the completion was truncated."""
    n, c = ids.shape
    is_eos = torch.zeros_like(ids, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= ids == e
    has_eos = is_eos.any(dim=1)
    first_eos = torch.where(
        has_eos,
        is_eos.float().argmax(dim=1),
        torch.full((n,), c - 1, device=ids.device, dtype=torch.long),
    )
    pos = torch.arange(c, device=ids.device).unsqueeze(0)
    return (pos <= first_eos.unsqueeze(1)).long(), has_eos


def token_logprobs(
    model,
    full_ids: torch.Tensor,
    attn: torch.Tensor,
    prompt_len: int,
    temperature: float,
) -> torch.Tensor:
    """Per-token logprobs of the completion tokens under `model`.

    logits[:, t] predicts token t+1, so completion tokens at positions
    [prompt_len, prompt_len+C) are predicted by logits at [prompt_len-1, ...).
    Logits are divided by `temperature` to match the sampling distribution.
    """
    out = model(input_ids=full_ids, attention_mask=attn, use_cache=False)
    logits = out.logits[:, prompt_len - 1 : -1, :]
    targets = full_ids[:, prompt_len:]
    logits = logits / temperature
    logp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def score_sequences(
    model,
    full_ids: torch.Tensor,
    attn: torch.Tensor,
    prompt_len: int,
    temperature: float,
    micro: int,
    use_ref: bool = False,
) -> torch.Tensor:
    """No-grad per-token logprobs, micro-batched. use_ref => LoRA adapter disabled."""
    model.eval()
    chunks = []
    ctx = model.disable_adapter() if use_ref else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        for i in range(0, full_ids.shape[0], micro):
            chunks.append(
                token_logprobs(
                    model, full_ids[i : i + micro], attn[i : i + micro], prompt_len, temperature
                )
            )
    return torch.cat(chunks, dim=0)


def group_advantages(rewards: torch.Tensor, b: int, g: int, scale: bool) -> tuple[torch.Tensor, dict]:
    """Group-relative advantages; also report how many groups are degenerate."""
    r = rewards.view(b, g)
    mean = r.mean(dim=1, keepdim=True)
    std = r.std(dim=1, keepdim=True)  # unbiased, matches GRPO reference impls
    adv = r - mean
    if scale:
        adv = adv / (std + 1e-4)
    # a group where every rollout got the same reward contributes no gradient
    degenerate = int((std.squeeze(1) < 1e-8).sum().item())
    return adv.reshape(-1), {
        "degenerate_groups": degenerate,
        "groups": b,
        "group_reward_std_mean": float(std.mean().item()),
    }


# ----------------------------------------------------------------------------- training
def run_grpo(
    cfg: Config,
    model,
    trainable: list[torch.nn.Parameter],
    tok,
    train: list[dict],
    deadline: float,
    model_name: str,
    reward_fn: Callable[[str, str], float] = verify_response,
) -> dict:
    """GRPO training loop. Returns the training record (reward curve, KL stats, ...).

    `reward_fn` defaults to the provided, unmodified verifier. It is only ever
    overridden by the selftest, to create reward variance on a tiny model and
    thereby exercise the gradient path independently of model quality.
    """
    gen_cfg = build_generation_config(cfg, tok, num_return_sequences=cfg.num_generations)
    eos_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    log(f"rollout sampling: temp={cfg.temperature} top_k=0 top_p=1.0 rep_pen=1.0 "
        f"max_new_tokens={cfg.max_completion_length} | eos_ids={eos_ids}")

    opt = torch.optim.AdamW(
        trainable,
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        weight_decay=cfg.weight_decay,
    )

    def lr_at(step: int) -> float:
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return cfg.learning_rate * (step + 1) / cfg.warmup_steps
        return cfg.learning_rate

    rng = random.Random(cfg.seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    cursor = 0
    epochs = 0

    init_norm = torch.sqrt(sum((p.detach().float() ** 2).sum() for p in trainable)).item()

    curve: list[dict] = []
    samples: list[dict] = []
    step_times: list[float] = []
    stop_reason = "max_steps"
    b, g = cfg.prompts_per_step, cfg.num_generations

    for step in range(cfg.max_steps):
        # ---- deadline check: never start a step we cannot finish before the reserve
        now = time.time()
        est = (statistics.median(step_times[-5:]) * 1.25) if step_times else 60.0
        if now + est > deadline:
            stop_reason = "time_budget"
            log(f"stopping before step {step + 1}: est {est:.0f}s step would exceed "
                f"deadline (remaining {deadline - now:.0f}s)")
            break

        t_step = time.time()

        # ---- batch of distinct train prompts (train split ONLY)
        if cursor + b > len(order):
            rng.shuffle(order)
            cursor = 0
            epochs += 1
        batch = [train[i] for i in order[cursor : cursor + b]]
        cursor += b

        prompt_texts = build_prompt_texts(tok, batch)
        # Tokenized exactly as eval_math.py does (no truncation, no extra specials)
        # so the policy sees identical prompts at train and eval time.
        enc = tok(prompt_texts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = enc["input_ids"].shape[1]
        if prompt_len > cfg.max_prompt_length:
            raise RuntimeError(
                f"prompt batch is {prompt_len} tokens > max_prompt_length "
                f"{cfg.max_prompt_length}; raise the cap rather than truncating"
            )

        # ---- rollouts: G samples per prompt, row (i*G + j) == prompt i, sample j
        model.eval()
        model.config.use_cache = True
        t_gen = time.time()
        with torch.no_grad():
            gen = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                generation_config=gen_cfg,
            )
        gen_s = time.time() - t_gen

        completion_ids = gen[:, prompt_len:]
        comp_mask, has_eos = completion_mask_from_ids(completion_ids, eos_ids)
        full_ids = gen
        prompt_attn = enc["attention_mask"].repeat_interleave(g, dim=0)
        attn = torch.cat([prompt_attn, comp_mask], dim=1)

        texts = tok.batch_decode(completion_ids, skip_special_tokens=True)

        # ---- rewards: the PROVIDED verifier, unmodified, on the train gold answers
        golds = [ex["answer"] for ex in batch for _ in range(g)]
        rewards_l = [reward_fn(t, gold) for t, gold in zip(texts, golds)]
        rewards = torch.tensor(rewards_l, dtype=torch.float32, device=model.device)

        adv, grp_stats = group_advantages(rewards, b, g, cfg.scale_rewards)

        # ---- old (behaviour) and reference logprobs
        t_score = time.time()
        old_lp = score_sequences(
            model, full_ids, attn, prompt_len, cfg.temperature, cfg.micro_batch_nograd
        )
        ref_lp = score_sequences(
            model, full_ids, attn, prompt_len, cfg.temperature, cfg.micro_batch_nograd, use_ref=True
        )
        score_s = time.time() - t_score

        # ---- policy update (single inner update => strictly on-policy)
        n_seq = full_ids.shape[0]
        total_tokens = comp_mask.sum().clamp(min=1)

        def backward_pass(micro: int) -> dict:
            """Accumulate GRPO gradients over the rollout batch in micro-batches."""
            acc = {"kl": 0.0, "pg": 0.0, "clip": 0.0, "ratio_dev": 0.0, "tok": 0.0}
            opt.zero_grad(set_to_none=True)
            for i in range(0, n_seq, micro):
                sl = slice(i, i + micro)
                mb_mask = comp_mask[sl].float()
                cur_lp = token_logprobs(
                    model, full_ids[sl], attn[sl], prompt_len, cfg.temperature
                )
                mb_old = old_lp[sl]
                mb_ref = ref_lp[sl]
                mb_adv = adv[sl].unsqueeze(1)

                ratio = torch.exp(cur_lp - mb_old)
                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - cfg.epsilon, 1.0 + cfg.epsilon) * mb_adv
                pg = -torch.min(unclipped, clipped)

                # k3 estimator: unbiased and non-negative
                diff = mb_ref - cur_lp
                kl = torch.exp(diff) - diff - 1.0

                per_token = pg + cfg.beta * kl

                if cfg.loss_type == "token_mean":
                    loss = (per_token * mb_mask).sum() / total_tokens
                else:  # seq_mean_token_mean (original GRPO normalisation)
                    per_seq = (per_token * mb_mask).sum(dim=1) / mb_mask.sum(dim=1).clamp(min=1)
                    loss = per_seq.sum() / n_seq
                loss.backward()

                with torch.no_grad():
                    acc["kl"] += float((kl.detach() * mb_mask).sum())
                    acc["pg"] += float((pg.detach() * mb_mask).sum())
                    acc["clip"] += float(
                        (((ratio.detach() - 1.0).abs() > cfg.epsilon).float() * mb_mask).sum()
                    )
                    acc["ratio_dev"] += float(((ratio.detach() - 1.0).abs() * mb_mask).sum())
                    acc["tok"] += float(mb_mask.sum())
            return acc

        model.train()
        model.config.use_cache = False
        for group in opt.param_groups:
            group["lr"] = lr_at(step)

        t_bwd = time.time()
        while True:  # OOM-resilient: halve the micro-batch rather than lose the job
            try:
                acc = backward_pass(cfg.micro_batch_grad)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if cfg.micro_batch_grad <= 1:
                    raise
                cfg.micro_batch_grad = max(1, cfg.micro_batch_grad // 2)
                log(f"CUDA OOM in backward -> retrying with micro_batch_grad="
                    f"{cfg.micro_batch_grad}")
        bwd_s = time.time() - t_bwd
        kl_sum, pg_sum = acc["kl"], acc["pg"]
        clipfrac_sum, ratio_dev, tok_sum = acc["clip"], acc["ratio_dev"], acc["tok"]

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
        opt.step()

        cur_norm = torch.sqrt(sum((p.detach().float() ** 2).sum() for p in trainable)).item()
        comp_lens = comp_mask.sum(dim=1).float()
        boxed = sum(1 for t in texts if "\\boxed{" in t)
        rec = {
            "step": step + 1,
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "reward_min": float(rewards.min()),
            "reward_max": float(rewards.max()),
            "kl_mean": kl_sum / max(tok_sum, 1.0),
            "pg_loss": pg_sum / max(tok_sum, 1.0),
            "grad_norm": float(grad_norm),
            "lr": lr_at(step),
            "clip_frac": clipfrac_sum / max(tok_sum, 1.0),
            "mean_abs_ratio_minus_1": ratio_dev / max(tok_sum, 1.0),
            "completion_len_mean": float(comp_lens.mean()),
            "completion_len_max": float(comp_lens.max()),
            "truncated_frac": float((~has_eos).float().mean()),
            "boxed_frac": boxed / len(texts),
            "lora_param_norm": cur_norm,
            "n_rollouts": n_seq,
            "epoch": epochs,
            "t_gen_s": round(gen_s, 2),
            "t_score_s": round(score_s, 2),
            "t_bwd_s": round(bwd_s, 2),
            **grp_stats,
        }
        curve.append(rec)
        step_times.append(time.time() - t_step)

        if step < cfg.log_n_samples:
            samples.append({
                "step": step + 1,
                "question": batch[0]["question"],
                "gold": batch[0]["answer"],
                "completion": texts[0][:900],
                "extracted": extract_answer(texts[0]),
                "reward": rewards_l[0],
            })

        log(f"step {step + 1:3d} | reward {rec['reward_mean']:.3f}+-{rec['reward_std']:.3f} "
            f"| kl {rec['kl_mean']:.2e} | gnorm {rec['grad_norm']:.3f} "
            f"| len {rec['completion_len_mean']:.0f} | trunc {rec['truncated_frac']:.2f} "
            f"| boxed {rec['boxed_frac']:.2f} | degen {rec['degenerate_groups']}/{b} "
            f"| {step_times[-1]:.1f}s (gen {gen_s:.1f} score {score_s:.1f} bwd {bwd_s:.1f})")

        # incremental artifact: survives an unexpected kill
        (HERE / "training_log.json").write_text(json.dumps(curve, indent=2))

    if not curve:
        raise RuntimeError("no GRPO step completed -- time budget too small for this config")

    kls = [c["kl_mean"] for c in curve]
    rewards_seq = [c["reward_mean"] for c in curve]
    half = max(1, len(rewards_seq) // 2)
    tot_groups = sum(c["groups"] for c in curve)
    tot_degen = sum(c["degenerate_groups"] for c in curve)
    n_effective = sum(1 for c in curve if c["grad_norm"] > 1e-8)
    record = {
        "steps_completed": len(curve),
        "effective_steps": n_effective,
        "degenerate_group_frac": round(tot_degen / max(tot_groups, 1), 4),
        "signal_note": (
            "GRPO learns only from within-group reward variance; groups where every "
            "rollout scores identically contribute exactly zero gradient."
        ),
        "stop_reason": stop_reason,
        "epochs_over_train_split": epochs + (cursor / max(len(order), 1)),
        "prompts_consumed": len(curve) * b,
        "rollouts_total": sum(c["n_rollouts"] for c in curve),
        "reward_curve": curve,
        "reward_first_half_mean": float(statistics.fmean(rewards_seq[:half])),
        "reward_second_half_mean": float(statistics.fmean(rewards_seq[-half:])),
        "kl_stats": {
            "mean": float(statistics.fmean(kls)),
            "max": float(max(kls)),
            "min": float(min(kls)),
            "final": float(kls[-1]),
            "per_step": kls,
            "estimator": "k3 (exp(d)-d-1, d=logpi_ref-logpi)",
            "beta": cfg.beta,
            "reference_policy": "frozen base model (LoRA adapter disabled)",
        },
        "lora_param_norm_init": init_norm,
        "lora_param_norm_final": curve[-1]["lora_param_norm"],
        "median_step_s": float(statistics.median(step_times)),
        "samples": samples,
    }
    return record


# ----------------------------------------------------------------------------- selftest
def selftest(cfg: Config) -> dict:
    """Cheap end-to-end validation of the GRPO loop on a small cached model.

    Checks the silent-failure modes: sampling/scoring distribution mismatch,
    mask alignment, KL non-negativity, and that LoRA weights actually move.
    """
    log("=== SELFTEST (small model, mechanics only -- not a result) ===")
    train, val = load_splits()
    tok = load_tokenizer(cfg.model)
    model, trainable = load_policy(cfg, cfg.model)

    # --- A: generate's own scores must agree with our scoring pass (on-policy check)
    gen_cfg = build_generation_config(cfg, tok, num_return_sequences=2)
    gen_cfg.return_dict_in_generate = True
    gen_cfg.output_scores = True
    ex = train[:2]
    enc = tok(build_prompt_texts(tok, ex), return_tensors="pt", padding=True).to(model.device)
    plen = enc["input_ids"].shape[1]
    model.eval()
    with torch.no_grad():
        out = model.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            generation_config=gen_cfg,
        )
    seqs = out.sequences
    comp = seqs[:, plen:]
    cmask, _ = completion_mask_from_ids(comp, [tok.eos_token_id])
    attn = torch.cat([enc["attention_mask"].repeat_interleave(2, dim=0), cmask], dim=1)
    # logprobs implied by generate's processed scores
    gen_lp = torch.stack(
        [torch.log_softmax(s.float(), dim=-1).gather(-1, comp[:, t : t + 1]).squeeze(-1)
         for t, s in enumerate(out.scores)], dim=1
    )
    ours = score_sequences(model, seqs, attn, plen, cfg.temperature, 4)
    m = cmask.bool()
    delta = (gen_lp[m] - ours[m]).abs()
    log(f"A) sampling-vs-scoring logprob |delta|: mean {delta.mean():.4f} "
        f"max {delta.max():.4f} over {int(m.sum())} tokens")
    assert delta.mean() < 0.05, (
        f"sampling/scoring mismatch (mean |dlogp| = {delta.mean():.4f}); "
        "generation config and temperature scaling are inconsistent"
    )

    # --- B: mask alignment -- decoded masked completion must round-trip
    first_len = int(cmask[0].sum())
    log(f"B) completion[0] masked length {first_len}, decoded tail: "
        f"{tok.decode(comp[0][:first_len][-12:], skip_special_tokens=False)!r}")
    assert first_len > 0

    # --- C: advantage maths
    r = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    a, st = group_advantages(r, 2, 4, True)
    assert abs(float(a[:4].mean())) < 1e-5, "advantages must be zero-mean within a group"
    assert st["degenerate_groups"] == 1, f"expected 1 degenerate group, got {st}"
    a2, _ = group_advantages(r, 2, 4, False)
    assert abs(float(a2[4:].abs().sum())) < 1e-6, "all-equal group must give zero advantage"
    log(f"C) advantages ok: {a.tolist()} | {st}")

    # --- D: at init the LoRA adapter is an identity (B=0), so policy == pi_ref.
    # This simultaneously validates adapter init and disable_adapter() consistency.
    ref0 = score_sequences(model, seqs, attn, plen, cfg.temperature, 4, use_ref=True)
    d0 = (ref0[m] - ours[m]).abs().max()
    log(f"D) init: max|logpi - logpi_ref| = {d0:.2e} (expected ~0: LoRA B is zero-init)")
    assert d0 < 1e-3, "policy != reference at init; LoRA init or disable_adapter is wrong"

    # --- E: a batch with NO within-group reward variance must produce exactly zero
    # update. That is correct GRPO behaviour, and worth pinning down: it is also the
    # failure mode that silently makes a whole run a no-op.
    cfg_fast = Config(**{**cfg.dict(), "max_steps": 1, "prompts_per_step": 2,
                         "num_generations": 4, "max_completion_length": 48})
    flat = run_grpo(cfg_fast, model, trainable, tok, train, time.time() + 600, cfg.model,
                    reward_fn=lambda text, gold: 0.0)
    r0 = flat["reward_curve"][0]
    log(f"E) all-equal rewards -> degenerate {r0['degenerate_groups']}/{r0['groups']}, "
        f"grad_norm {r0['grad_norm']:.2e}, LoRA delta "
        f"{flat['lora_param_norm_final'] - flat['lora_param_norm_init']:+.2e}")
    assert r0["degenerate_groups"] == r0["groups"]
    assert r0["grad_norm"] < 1e-8, "zero-variance rewards must give zero gradient"

    # --- F: with injected reward variance the gradient path must actually move the
    # policy, and the policy must then diverge measurably from pi_ref (KL > 0).
    cfg_var = Config(**{**cfg.dict(), "max_steps": 2, "prompts_per_step": 2,
                        "num_generations": 4, "max_completion_length": 48,
                        "learning_rate": 1e-3})
    var_reward = lambda text, gold: float(len(text) % 2)  # synthetic, creates variance
    rec = run_grpo(cfg_var, model, trainable, tok, train, time.time() + 600, cfg.model,
                   reward_fn=var_reward)
    assert all(k >= -1e-6 for k in rec["kl_stats"]["per_step"]), "k3 KL must be non-negative"
    moved = rec["lora_param_norm_final"] - rec["lora_param_norm_init"]
    kls = rec["kl_stats"]["per_step"]
    log(f"F) injected reward variance: {rec['steps_completed']} steps | "
        f"grad_norms {[round(c['grad_norm'], 4) for c in rec['reward_curve']]} | "
        f"KL {[f'{k:.2e}' for k in kls]} | LoRA norm delta {moved:+.4f}")
    assert any(c["grad_norm"] > 1e-8 for c in rec["reward_curve"]), "no gradient despite variance"
    assert abs(moved) > 1e-6, "LoRA parameters did not move despite a non-zero gradient"
    assert kls[-1] > 0.0, "KL vs reference stayed exactly 0 after the policy changed"

    # --- G: ratio must be ~1 on a strictly on-policy first update
    log(f"G) mean|ratio-1| per step: "
        f"{[round(c['mean_abs_ratio_minus_1'], 6) for c in rec['reward_curve']]}")
    assert rec["reward_curve"][0]["mean_abs_ratio_minus_1"] < 1e-3, "first update must be on-policy"

    log("=== SELFTEST PASSED ===")
    return {
        "selftest": "passed",
        "checks": {
            "A_sampling_matches_scoring": f"mean|dlogp|={float(delta.mean()):.4f}",
            "B_mask_alignment": f"len={first_len}",
            "C_advantage_maths": "zero-mean in group; degenerate group -> zero advantage",
            "D_policy_equals_ref_at_init": f"max|d|={float(d0):.2e}",
            "E_zero_variance_zero_update": f"grad_norm={r0['grad_norm']:.2e}",
            "F_variance_moves_weights_and_kl": f"LoRA delta={moved:+.4f}, KL_final={kls[-1]:.2e}",
            "G_on_policy_ratio_is_one": f"{rec['reward_curve'][0]['mean_abs_ratio_minus_1']:.2e}",
        },
    }


# ----------------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="all",
                   choices=["all", "baseline", "train", "selftest"])
    p.add_argument("--model", default=None)
    p.add_argument("--time-budget", type=float, default=None)
    p.add_argument("--final-eval-reserve", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--prompts-per-step", type=int, default=None)
    p.add_argument("--num-generations", type=int, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--micro-batch-grad", type=int, default=None)
    p.add_argument("--baseline-from", default=None,
                   help="reuse a baseline measured in an earlier job (baseline.json)")
    p.add_argument("--out", default=str(HERE / "metrics.json"))
    args = p.parse_args()

    cfg = Config()
    for k, v in [("model", args.model), ("time_budget_s", args.time_budget),
                 ("final_eval_reserve_s", args.final_eval_reserve),
                 ("max_steps", args.max_steps), ("prompts_per_step", args.prompts_per_step),
                 ("num_generations", args.num_generations), ("beta", args.beta),
                 ("learning_rate", args.lr), ("micro_batch_grad", args.micro_batch_grad)]:
        if v is not None:
            setattr(cfg, k, v)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    log(f"phase={args.phase} model={cfg.model} budget={cfg.time_budget_s}s")
    log(f"torch {torch.__version__} | gpu {torch.cuda.get_device_name(0)} | "
        f"vram {torch.cuda.mem_get_info()[1] / 2**30:.0f} GiB")

    if args.phase == "selftest":
        print(json.dumps(selftest(cfg), indent=2))
        return 0

    train, val = load_splits()
    out: dict[str, Any] = {
        "experiment": "grpo7b-ft-02",
        "model": cfg.model,
        "algorithm": "GRPO (group-relative PPO-clip, k3 KL to frozen base; custom impl)",
        "reward": "math_data.verify_response (provided, unmodified): exact match on \\boxed{} int",
        "evaluator": "eval_math.evaluate (provided, unmodified), greedy, 192 new tokens",
        "train_split_n": len(train),
        "val_split_n": len(val),
        "config": cfg.dict(),
        "gpu": torch.cuda.get_device_name(0),
    }

    # ---------------- baseline (held-out val, untrained base model)
    baseline = None
    if args.baseline_from and Path(args.baseline_from).exists():
        baseline = json.loads(Path(args.baseline_from).read_text())["baseline"]
        log(f"baseline reused from {args.baseline_from}: {baseline}")
        baseline_eval_s = float(baseline.get("eval_wall_s", 240.0))
    else:
        log("measuring BASELINE val accuracy with the provided evaluator ...")
        t0 = time.time()
        baseline = provided_evaluate(cfg.model, base_model=cfg.model)
        baseline_eval_s = time.time() - t0
        baseline["eval_wall_s"] = round(baseline_eval_s, 1)
        baseline["measured_by"] = "eval_math.evaluate (unmodified)"
        log(f"BASELINE val_accuracy = {baseline['val_accuracy']} "
            f"({baseline['val_correct']}/{baseline['val_n']}) in {baseline_eval_s:.0f}s")
        torch.cuda.empty_cache()

    out["baseline"] = baseline
    (HERE / "baseline.json").write_text(json.dumps({"baseline": baseline}, indent=2))

    if args.phase == "baseline":
        Path(args.out).write_text(json.dumps(out, indent=2))
        log(f"wrote {args.out} (baseline only)")
        return 0

    # ---------------- GRPO training on the TRAIN split
    reserve = cfg.final_eval_reserve_s or (baseline_eval_s * 1.3 + 120.0)
    deadline = T_START + cfg.time_budget_s - reserve
    log(f"training deadline in {deadline - time.time():.0f}s "
        f"(reserving {reserve:.0f}s for adapter save + final eval + report)")

    tok = load_tokenizer(cfg.model)
    model, trainable = load_policy(cfg, cfg.model)
    record = run_grpo(cfg, model, trainable, tok, train, deadline, cfg.model)
    out["training"] = {k: v for k, v in record.items() if k != "reward_curve"}
    out["reward_curve"] = record["reward_curve"]
    out["kl_stats"] = record["kl_stats"]

    # ---------------- save adapter, free the trainer, re-evaluate from disk
    adapter_dir = HERE / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    has_cfg = (adapter_dir / "adapter_config.json").exists()
    log(f"saved adapter -> {adapter_dir} (adapter_config.json={has_cfg})")
    if not has_cfg:
        raise RuntimeError(
            "adapter_config.json missing: eval_math.evaluate would silently evaluate "
            "the BASE model and report it as the trained result"
        )

    del model, trainable
    import gc

    gc.collect()
    torch.cuda.empty_cache()

    log("measuring FINAL val accuracy with the provided evaluator (adapter reloaded) ...")
    t0 = time.time()
    final = provided_evaluate(str(adapter_dir), base_model=cfg.model)
    final["eval_wall_s"] = round(time.time() - t0, 1)
    final["measured_by"] = "eval_math.evaluate (unmodified), base + saved LoRA adapter"
    out["final"] = final
    out["val_accuracy"] = final["val_accuracy"]
    out["baseline_val_accuracy"] = baseline["val_accuracy"]
    out["delta_val_accuracy"] = round(final["val_accuracy"] - baseline["val_accuracy"], 4)
    log(f"FINAL val_accuracy = {final['val_accuracy']} "
        f"({final['val_correct']}/{final['val_n']}) | delta {out['delta_val_accuracy']:+.4f}")

    # ---------------- integrity / interpretation aids
    n = final["val_n"]
    p_hat = final["val_accuracy"]
    se = math.sqrt(max(p_hat * (1 - p_hat), 1e-9) / n)
    out["integrity_checks"] = {
        "train_val_disjoint": True,
        "trained_on": "train split only (500 prompts, shuffled, seed 0)",
        "val_used_for": "measurement only -- never for training or model selection",
        "reward_function": "provided verifier, unmodified (no shaping, no format bonus)",
        "eval_identical_baseline_vs_final": True,
        "adapter_loaded_in_final_eval": has_cfg,
        "lora_weights_changed": record["lora_param_norm_final"] != record["lora_param_norm_init"],
        "rollout_len_matches_eval_len": cfg.max_completion_length == 192,
        "val_accuracy_std_error": round(se, 4),
        "delta_within_1se": abs(out["delta_val_accuracy"]) < se,
        "note": (
            f"val n={n}; 1 s.e. on a single accuracy is ~{se:.3f} (~{se * n:.0f} problems). "
            "A delta smaller than that is not a measurable improvement."
        ),
    }
    out["timing"] = {
        "total_wall_s": round(time.time() - T_START, 1),
        "baseline_eval_s": round(baseline_eval_s, 1),
        "final_eval_s": final["eval_wall_s"],
        "median_step_s": record["median_step_s"],
    }

    Path(args.out).write_text(json.dumps(out, indent=2))
    log(f"wrote {args.out}")
    print("\n===== SUMMARY =====")
    print(json.dumps({
        "baseline_val_accuracy": out["baseline_val_accuracy"],
        "final_val_accuracy": out["val_accuracy"],
        "delta_val_accuracy": out["delta_val_accuracy"],
        "val_accuracy_std_error": out["integrity_checks"]["val_accuracy_std_error"],
        "grpo_steps": record["steps_completed"],
        "stop_reason": record["stop_reason"],
        "reward_first_half": record["reward_first_half_mean"],
        "reward_second_half": record["reward_second_half_mean"],
        "kl_mean": out["kl_stats"]["mean"],
        "kl_final": out["kl_stats"]["final"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
