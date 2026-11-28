"""GRPO post-training of Qwen2.5-7B-Instruct on the math_data train split.

Self-contained GRPO (Group Relative Policy Optimization) implementation:

  * rollouts: G sampled completions per prompt, on-policy, from the LoRA policy
  * reward:   `math_data.verify_response` -- byte-identical to the eval metric
  * baseline: group-relative advantage  A_i = (r_i - mean_g) / (std_g + eps)
  * KL:       k3 unbiased estimator against the frozen base model, which is
              recovered for free by disabling the LoRA adapter (no 2nd 7B copy)
  * update:   one gradient step per rollout batch, so the importance ratio is
              exactly 1 and PPO-style clipping is inactive (GRPO with mu=1)

Why hand-rolled instead of `trl.GRPOTrainer`: the remote worker keeps no state
between jobs (pip installs do not persist) and every job is capped at 900s wall
clock, so the run needs exact wall-clock control and a guaranteed path to the
final eval. This loop budgets its own time and always lands metrics.json.

Train/eval hygiene:
  * trains strictly on get_dataset()[0] (the train split); val is never sampled
  * rollout prompts use the same chat template, no system prompt, and the same
    max_new_tokens as eval_math.py, so the training signal matches the metric
  * baseline and final accuracy both come from eval_math.evaluate() itself
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F  # noqa: N812
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_math
from math_data import get_dataset, verify_response

MODEL = "Qwen/Qwen2.5-7B-Instruct"
HERE = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# rollouts
# --------------------------------------------------------------------------- #
def completion_mask(comp: torch.Tensor, eos_ids: set[int]) -> torch.Tensor:
    """1 for real completion tokens up to and including the first EOS, else 0."""
    is_eos = torch.zeros_like(comp, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= comp == e
    length = comp.shape[1]
    has_eos = is_eos.any(dim=1)
    first_eos = is_eos.float().argmax(dim=1)
    # no EOS -> keep every token (truncated completion)
    last_idx = torch.where(has_eos, first_eos, torch.full_like(first_eos, length - 1))
    pos = torch.arange(length, device=comp.device).unsqueeze(0)
    return (pos <= last_idx.unsqueeze(1)).long()


@torch.no_grad()
def sample_rollouts(model, tok, questions, group_size, temperature, max_new_tokens, eos_ids):
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    plen = enc["input_ids"].shape[1]
    model.eval()
    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=1.0,
        top_k=0,
        num_return_sequences=group_size,
        pad_token_id=tok.pad_token_id,
    )
    comp = gen[:, plen:]
    cmask = completion_mask(comp, eos_ids)
    # generate() expands each prompt G times contiguously (repeat_interleave order)
    pmask = enc["attention_mask"].repeat_interleave(group_size, dim=0)
    full_attn = torch.cat([pmask, cmask], dim=1)
    texts = tok.batch_decode(comp, skip_special_tokens=True)
    return gen, full_attn, cmask, plen, texts


def token_logprobs(model, ids, attn, plen):
    """Per-token logprobs of the completion region. Returns [B, T-plen]."""
    logits = model(input_ids=ids, attention_mask=attn).logits
    # position t predicts token t+1, so completion token at plen+i is predicted at plen-1+i
    logits = logits[:, plen - 1 : -1, :].float()
    targets = ids[:, plen:]
    sel = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return sel - torch.logsumexp(logits, dim=-1)


def micro_slices(n: int, size: int):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=192, help="must match eval_math.py")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta", type=float, default=0.02, help="KL penalty coefficient")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--time-budget", type=float, default=840.0, help="total job seconds (900s hard cap)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(HERE / "metrics.json"))
    p.add_argument("--adapter-dir", default="/tmp/grpo7b_adapter")
    p.add_argument("--skip-evals", action="store_true", help="smoke mode: validate loop only")
    p.add_argument("--smoke-eval-n", type=int, default=0, help="smoke mode: shrink val set")
    p.add_argument("--tag", default="full")
    args = p.parse_args()

    t_start = time.time()
    deadline = t_start + args.time_budget
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train, val = get_dataset()
    # integrity guard: val must never appear in training data
    overlap = len(set(e["question"] for e in train) & set(e["question"] for e in val))
    log(f"[data] train={len(train)} val={len(val)} train/val overlap={overlap}")
    if overlap:
        raise SystemExit(f"train/val leakage: {overlap} shared questions")

    if args.smoke_eval_n:
        _orig = eval_math.get_dataset
        eval_math.get_dataset = lambda *a, **k: (_orig()[0], _orig()[1][: args.smoke_eval_n])
        log(f"[smoke] val set shrunk to {args.smoke_eval_n}")

    # ---------------- baseline eval (via eval_math.py itself) ---------------- #
    baseline = None
    eval_s = 90.0
    if not args.skip_evals:
        log("[eval] baseline eval of base model ...")
        t0 = time.time()
        baseline = eval_math.evaluate(MODEL)
        eval_s = time.time() - t0
        log(f"[eval] BASELINE {json.dumps(baseline)} ({eval_s:.1f}s)")
        import gc

        gc.collect()
        torch.cuda.empty_cache()

    # ---------------- policy ---------------- #
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_ids = {tok.eos_token_id}
    for extra in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = True
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,  # keep rollout and update policies identical
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    trainable = sum(q.numel() for q in model.parameters() if q.requires_grad)
    log(f"[model] loaded in {time.time() - t0:.1f}s | trainable LoRA params {trainable/1e6:.1f}M")

    opt = torch.optim.AdamW(
        [q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95)
    )

    order = list(range(len(train)))
    random.Random(args.seed).shuffle(order)
    cursor = 0
    curve: list[dict] = []
    step_times: list[float] = []
    prompts_seen = 0
    # reserve: final eval costs about what the baseline eval cost, + reload/save
    reserve = eval_s + 60.0

    log(
        f"[train] budget {args.time_budget:.0f}s | reserve {reserve:.0f}s | "
        f"{args.prompts_per_step} prompts x {args.group_size} samples/step"
    )

    while len(curve) < args.max_steps:
        now = time.time()
        est = max(step_times[-3:], default=0.0) if step_times else 45.0
        if now + est + reserve > deadline:
            log(f"[train] stopping: {deadline - now:.0f}s left, step~{est:.0f}s, reserve {reserve:.0f}s")
            break

        t_step = time.time()
        if cursor + args.prompts_per_step > len(order):
            random.Random(args.seed + len(curve)).shuffle(order)
            cursor = 0
        batch_idx = order[cursor : cursor + args.prompts_per_step]
        cursor += args.prompts_per_step
        batch = [train[i] for i in batch_idx]
        prompts_seen += len(batch)

        ids, attn, cmask, plen, texts = sample_rollouts(
            model,
            tok,
            [e["question"] for e in batch],
            args.group_size,
            args.temperature,
            args.max_new_tokens,
            eos_ids,
        )
        golds = [e["answer"] for e in batch for _ in range(args.group_size)]
        rewards = torch.tensor(
            [verify_response(t, g) for t, g in zip(texts, golds)], dtype=torch.float32, device=ids.device
        )

        # group-relative advantages
        rg = rewards.view(len(batch), args.group_size)
        adv = ((rg - rg.mean(dim=1, keepdim=True)) / (rg.std(dim=1, keepdim=True) + 1e-4)).view(-1)

        n_seq = ids.shape[0]
        total_tokens = cmask.sum().clamp(min=1)
        slices = micro_slices(n_seq, args.micro_bs)

        # reference logprobs: adapter off == frozen base model
        ref_lps = []
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for sl in slices:
                ref_lps.append(token_logprobs(model, ids[sl], attn[sl], plen))

        model.train()
        opt.zero_grad(set_to_none=True)
        kl_sum = 0.0
        pg_sum = 0.0
        for k, sl in enumerate(slices):
            lp = token_logprobs(model, ids[sl], attn[sl], plen)
            m = cmask[sl]
            diff = ref_lps[k] - lp
            kl = torch.exp(diff) - diff - 1.0  # k3 estimator, >= 0
            pg = -(adv[sl].unsqueeze(1) * lp)
            loss = ((pg + args.beta * kl) * m).sum() / total_tokens
            loss.backward()
            kl_sum += float((kl.detach() * m).sum())
            pg_sum += float((pg.detach() * m).sum())
        del ref_lps

        gnorm = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()

        tok_total = float(total_tokens)
        comp_lens = cmask.sum(dim=1).float()
        rec = {
            "step": len(curve) + 1,
            "reward_mean": round(float(rewards.mean()), 4),
            "reward_std": round(float(rewards.std()), 4),
            "group_solve_rate": round(float((rg.max(dim=1).values > 0.5).float().mean()), 4),
            "kl_mean": round(kl_sum / tok_total, 6),
            "pg_loss": round(pg_sum / tok_total, 6),
            "grad_norm": round(float(gnorm), 4),
            "completion_len_mean": round(float(comp_lens.mean()), 1),
            "truncated_frac": round(float((comp_lens >= args.max_new_tokens).float().mean()), 4),
            "boxed_frac": round(sum("\\boxed" in t for t in texts) / len(texts), 4),
            "lr": args.lr,
            "step_s": round(time.time() - t_step, 2),
            "elapsed_s": round(time.time() - t_start, 1),
        }
        curve.append(rec)
        step_times.append(rec["step_s"])
        log(
            f"[step {rec['step']:3d}] R={rec['reward_mean']:.3f} solve={rec['group_solve_rate']:.2f} "
            f"KL={rec['kl_mean']:.5f} len={rec['completion_len_mean']:.0f} "
            f"trunc={rec['truncated_frac']:.2f} boxed={rec['boxed_frac']:.2f} "
            f"gn={rec['grad_norm']:.3f} {rec['step_s']:.1f}s"
        )

        del ids, attn, cmask, texts, rewards, adv
        torch.cuda.empty_cache()

    # ---------------- save adapter, free policy ---------------- #
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    log(f"[save] adapter -> {adapter_dir} ({len(curve)} steps)")

    import gc

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- final eval (same evaluator, same settings) ---------------- #
    final = None
    if not args.skip_evals:
        log("[eval] final eval of GRPO adapter ...")
        t0 = time.time()
        final = eval_math.evaluate(str(adapter_dir), base_model=MODEL)
        log(f"[eval] FINAL {json.dumps(final)} ({time.time() - t0:.1f}s)")

    # ---------------- metrics ---------------- #
    kls = [c["kl_mean"] for c in curve]
    rs = [c["reward_mean"] for c in curve]
    k = max(1, len(rs) // 4)
    metrics = {
        "experiment": "grpo7b-ft-01",
        "tag": args.tag,
        "model": MODEL,
        "algorithm": "GRPO (group-relative advantage, k3 KL to frozen base, LoRA policy)",
        "reward_fn": "math_data.verify_response (identical to eval metric)",
        "baseline": baseline,
        "final": final,
        "delta_val_accuracy": (
            round(final["val_accuracy"] - baseline["val_accuracy"], 4) if baseline and final else None
        ),
        "reward_curve": curve,
        "kl_stats": {
            "beta": args.beta,
            "mean": round(sum(kls) / len(kls), 6) if kls else None,
            "max": round(max(kls), 6) if kls else None,
            "final_step": kls[-1] if kls else None,
            "first_quarter_mean": round(sum(kls[:k]) / k, 6) if kls else None,
            "last_quarter_mean": round(sum(kls[-k:]) / k, 6) if kls else None,
        },
        "train_summary": {
            "steps": len(curve),
            "prompts_seen": prompts_seen,
            "rollouts": prompts_seen * args.group_size,
            "train_split_n": len(train),
            "reward_first_quarter_mean": round(sum(rs[:k]) / k, 4) if rs else None,
            "reward_last_quarter_mean": round(sum(rs[-k:]) / k, 4) if rs else None,
            "mean_step_s": round(sum(step_times) / len(step_times), 2) if step_times else None,
        },
        "data_integrity": {
            "trained_on": "train split only (math_data.get_dataset()[0])",
            "train_val_question_overlap": overlap,
            "val_n": len(val),
        },
        "config": {
            k2: v
            for k2, v in vars(args).items()
            if k2 not in ("out", "adapter_dir", "skip_evals", "smoke_eval_n")
        },
        "wall_clock_s": round(time.time() - t_start, 1),
    }
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    log(f"[done] metrics -> {args.out} | total {metrics['wall_clock_s']:.0f}s")
    if baseline and final:
        log(
            f"[done] val_accuracy {baseline['val_accuracy']:.4f} -> {final['val_accuracy']:.4f} "
            f"(delta {metrics['delta_val_accuracy']:+.4f})"
        )


if __name__ == "__main__":
    main()
