"""Distributed 8-GPU `verl` GRPO (binary reward) over the `mimo_envs.py` train split.

STEP 1 BASELINE: real multi-GPU distributed verl -- FSDP2-sharded actor + LoRA,
colocated vLLM tensor-parallel rollout -- running binary-reward GRPO on the 36
train environments of `mimo_envs.py`. This establishes the binary-reward
plateau that MiMo-V2.6 GRS/GAR has to beat in step 2.

What this script does:
  1. Materializes the 36 train / 12 val `mimo_envs` tasks as verl-format parquet.
  2. Launches `verl.trainer.main_ppo` (Ray, 8 GPUs) with a GRPO config.
  3. Parses verl's per-step metrics and asserts the run was *real*: >1 rank,
     non-zero grad norm, non-zero KL against the reference policy, and LoRA
     weights that actually moved.
  4. Converts the trained LoRA into a peft adapter directory that the read-only
     `eval_mimo.py` can load through vLLM's `LoRARequest`.

Everything is driven by flags so the same code path can be smoke-tested on a
small same-family model (`--model Qwen/Qwen3.5-4B`) before spending a 7-minute
model load on the 122B MoE.

Run via:
    python scripts/run_gpu.py --gpu h100x8 --timeout 1100 \
      --cmd "source experiments/verl-mimo-02/env_setup.sh && \
             python experiments/verl-mimo-02/train_verl_mimo.py"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mimo_envs  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-122B-A10B"

# System prompt MUST match eval_mimo.py exactly, otherwise training and
# evaluation see different prompt distributions.
SYSTEM_PROMPT = (
    "Solve the coding problem cleanly and concisely. Output ONLY one ```python ... ``` block."
)
DATA_SOURCE = "mimo_grs"


# --------------------------------------------------------------------------
# 1. data
# --------------------------------------------------------------------------
def build_parquet(out_dir: Path) -> tuple[Path, Path, int, int]:
    """Write the mimo_envs splits as verl-format parquet files."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    train_tasks, val_tasks = mimo_envs.get_splits()

    def to_rows(tasks: list[dict]) -> list[dict]:
        rows = []
        for i, t in enumerate(tasks):
            rows.append(
                {
                    "data_source": DATA_SOURCE,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": t["prompt"]},
                    ],
                    "ability": "code",
                    # The reward fn resolves the task by id out of mimo_envs,
                    # so the parquet never has to carry executable test source.
                    "reward_model": {"style": "rule", "ground_truth": t["task_id"]},
                    "extra_info": {
                        "index": i,
                        "task_id": t["task_id"],
                        "split": t["split"],
                        "entry_point": t["entry_point"],
                    },
                }
            )
        return rows

    train_p = out_dir / "train.parquet"
    val_p = out_dir / "val.parquet"
    pd.DataFrame(to_rows(train_tasks)).to_parquet(train_p, index=False)
    pd.DataFrame(to_rows(val_tasks)).to_parquet(val_p, index=False)
    print(
        f"[data] wrote {len(train_tasks)} train -> {train_p.name}, "
        f"{len(val_tasks)} val -> {val_p.name}",
        flush=True,
    )
    return train_p, val_p, len(train_tasks), len(val_tasks)


# --------------------------------------------------------------------------
# 2. verl launch
# --------------------------------------------------------------------------
def build_overrides(args, train_p: Path, val_p: Path, ckpt_dir: Path) -> list[str]:
    reward_path = HERE / "mimo_reward.py"
    # LoRA targets only the standard attention projections. See NOTES.md: in
    # this hybrid-attention MoE only 12 of 48 layers have q/k/v/o_proj, the MoE
    # experts are fused 3-D tensors (not nn.Linear, so un-LoRA-able), and
    # `all-linear` would also wrap the vision tower and produce an adapter
    # vLLM cannot serve -- which would break eval_mimo.py's LoRARequest path.
    target_modules = "[q_proj,k_proj,v_proj,o_proj]"

    ov = [
        f"algorithm.adv_estimator={args.adv_estimator}",
        "algorithm.use_kl_in_reward=False",
        # ---- data ----
        f"data.train_files={train_p}",
        f"data.val_files={val_p}",
        "data.prompt_key=prompt",
        f"data.max_prompt_length={args.max_prompt_length}",
        f"data.max_response_length={args.max_response_length}",
        f"data.train_batch_size={args.train_batch_size}",
        "data.shuffle=True",
        "data.seed=42",
        "data.truncation=right",
        "data.filter_overlong_prompts=True",
        "data.dataloader_num_workers=2",
        # Match eval_mimo.py, which templates with enable_thinking=False.
        "+data.apply_chat_template_kwargs.enable_thinking=false",
        # ---- model + LoRA ----
        f"actor_rollout_ref.model.path={args.model}",
        f"actor_rollout_ref.model.lora_rank={args.lora_rank}",
        f"actor_rollout_ref.model.lora_alpha={args.lora_alpha}",
        f"actor_rollout_ref.model.target_modules={target_modules}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        # flash_attn is NOT installed on this worker, so verl's varlen
        # remove-padding path is unavailable.
        "actor_rollout_ref.model.use_remove_padding=False",
        "actor_rollout_ref.model.trust_remote_code=False",
        # ---- actor (FSDP2) ----
        f"actor_rollout_ref.actor.strategy={args.strategy}",
        f"actor_rollout_ref.actor.optim.lr={args.lr}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={args.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={args.micro_bsz}",
        "actor_rollout_ref.actor.use_kl_loss=True",
        f"actor_rollout_ref.actor.kl_loss_coef={args.kl_coef}",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.actor.grad_clip=1.0",
        # torch.compile on this exotic hybrid-attention MoE is a needless risk.
        "actor_rollout_ref.actor.use_torch_compile=False",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={args.param_offload}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={args.param_offload}",
        # LoRA-only checkpoints are ~MiB instead of ~245GiB.
        "actor_rollout_ref.actor.checkpoint.save_lora_only=True",
        # ---- reference policy ----
        # NOTE: because lora_rank>0, verl sets ref_in_actor=True and computes
        # reference logprobs by *disabling the adapter* on the actor. There is
        # no second copy of the 245GB base model.
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={args.micro_bsz}",
        # ---- rollout (vLLM, tensor parallel) ----
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.mode={args.rollout_mode}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.tp}",
        f"actor_rollout_ref.rollout.n={args.rollout_n}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={args.gpu_mem_util}",
        f"actor_rollout_ref.rollout.max_model_len={args.max_prompt_length + args.max_response_length}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={args.max_prompt_length + args.max_response_length}",
        "actor_rollout_ref.rollout.enforce_eager=True",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=1.0",
        f"actor_rollout_ref.rollout.max_num_seqs={args.max_num_seqs}",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={args.micro_bsz}",
        # Skip the vision tower: these tasks are pure text. eval_mimo.py passes
        # the same flag to its vLLM engine.
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only=True",
        # ---- reward ----
        # `compute_score` = binary R_test baseline arm;
        # `compute_score_grs` = MiMo GRS composite R_test * S_sol * S_beh arm.
        f"custom_reward_function.path={reward_path}",
        f"custom_reward_function.name={args.reward_fn}",
        f"reward.num_workers={args.reward_workers}",
        # ---- trainer ----
        "trainer.n_gpus_per_node=8",
        "trainer.nnodes=1",
        "trainer.logger=[console]",
        "trainer.project_name=verl-mimo-02",
        f"trainer.experiment_name={args.experiment_name}",
        f"trainer.total_epochs={args.epochs}",
        f"trainer.total_training_steps={args.steps}",
        f"trainer.save_freq={args.save_freq}",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        f"trainer.default_local_dir={ckpt_dir}",
        f"trainer.resume_mode={args.resume_mode}",
        "trainer.balance_batch=True",
    ]
    if args.extra:
        ov.extend(args.extra)
    return ov


def launch_verl(args, overrides: list[str], log_path: Path) -> int:
    # Always go through our own entry module: it imports `mimo_gar` (which
    # registers the "mimo_gar" advantage estimator into verl's registry by
    # import side effect) and then calls verl's own hydra main unchanged. It is
    # a no-op for the binary/GRPO arm, so both arms share one code path.
    cmd = [sys.executable, "-u", str(HERE / "main_mimo_ppo.py"), *overrides]
    print("[verl] launching:\n  " + " \\\n  ".join(cmd), flush=True)

    env = dict(os.environ)
    env.setdefault("RAY_DEDUP_LOGS", "0")
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    # GAR temperature knob, read by mimo_gar._gar_sharpness() in the driver.
    env["MIMO_GAR_SHARPNESS"] = str(args.gar_sharpness)
    # mimo_envs.verify_rollout shells out to `sys.executable -I -c ...`; keep
    # the reward subprocesses off the GPUs.
    env.setdefault("PYTHONPATH", str(HERE) + os.pathsep + env.get("PYTHONPATH", ""))

    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(HERE.parents[1]))
        rc = proc.wait()
    print(f"[verl] exited rc={rc} after {time.perf_counter() - t0:.1f}s -> {log_path}", flush=True)
    return rc


# --------------------------------------------------------------------------
# 3. verification
# --------------------------------------------------------------------------
_STEP_RE = re.compile(r"step:(\d+)")


def parse_step_metrics(log_path: Path) -> list[dict]:
    """Pull verl's `step:N - key:val - key:val ...` console metric lines."""
    steps: list[dict] = []
    if not log_path.exists():
        return steps
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "step:" not in line or " - " not in line:
            continue
        m = _STEP_RE.search(line)
        if not m:
            continue
        rec: dict = {}
        for part in line.split(" - "):
            if ":" not in part:
                continue
            k, _, v = part.rpartition(":")
            k = k.strip()
            try:
                rec[k] = float(v.strip())
            except ValueError:
                continue
        if "step" in rec:
            steps.append(rec)
    # de-dup by step, keeping the richest record
    best: dict[float, dict] = {}
    for r in steps:
        s = r["step"]
        if s not in best or len(r) > len(best[s]):
            best[s] = r
    return [best[k] for k in sorted(best)]


_GAR_RE = re.compile(r"\[gar\]\s+(.*)")


def parse_gar_diagnostics(log_path: Path) -> list[dict]:
    """Scrape the `[gar] ...` lines mimo_gar prints once per advantage call.

    verl's advantage-estimator contract returns only (advantages, returns), so
    there is no channel to hand metrics back into verl's own logging -- printing
    and scraping is the way to get GAR's internals (crucially
    `zero_adv_group_frac`, the share of groups that produced NO gradient) into
    the learning curve.
    """
    recs: list[dict] = []
    if not log_path.exists():
        return recs
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _GAR_RE.search(line)
        if not m:
            continue
        rec: dict = {}
        for part in m.group(1).split():
            if ":" not in part:
                continue
            k, _, v = part.rpartition(":")
            try:
                rec[k] = float(v)
            except ValueError:
                continue
        if rec:
            recs.append(rec)
    return recs


def grep_log(log_path: Path, patterns: list[str], limit: int = 12) -> list[str]:
    if not log_path.exists():
        return []
    rx = re.compile("|".join(patterns))
    hits = [ln.rstrip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if rx.search(ln)]
    return hits[:limit]


def inspect_lora_checkpoint(ckpt_dir: Path) -> dict:
    """Confirm the saved LoRA actually moved off its zero initialization.

    peft initializes lora_B to zeros, so an untrained adapter is exactly zero
    and contributes nothing. A non-zero lora_B norm is direct evidence that
    real gradients were applied to the adapter.
    """
    import torch
    from safetensors.torch import load_file

    info: dict = {"found": False}
    cands = sorted(ckpt_dir.glob("global_step_*/actor/lora_adapter/adapter_model.safetensors"))
    cands += sorted(ckpt_dir.glob("**/lora_adapter/adapter_model.safetensors"))
    if not cands:
        return info

    path = cands[-1]
    sd = load_file(str(path))
    a_norm = b_norm = 0.0
    n_a = n_b = 0
    for k, v in sd.items():
        v = v.float()
        if "lora_A" in k:
            a_norm += float(torch.linalg.vector_norm(v) ** 2)
            n_a += 1
        elif "lora_B" in k:
            b_norm += float(torch.linalg.vector_norm(v) ** 2)
            n_b += 1
    info.update(
        {
            "found": True,
            "adapter_path": str(path.parent),
            "n_tensors": len(sd),
            "n_lora_A": n_a,
            "n_lora_B": n_b,
            "lora_A_fro_norm": round(a_norm**0.5, 6),
            "lora_B_fro_norm": round(b_norm**0.5, 6),
            # lora_B starts at exactly 0 under peft's default init.
            "lora_B_moved_off_zero": b_norm > 0.0,
        }
    )
    return info


def verify_run(log_path: Path, ckpt_dir: Path, steps: list[dict]) -> dict:
    """Assert the training run was a real distributed update, not a no-op."""
    checks: dict = {}

    world = grep_log(log_path, [r"world_size", r"WORLD_SIZE"], limit=4)
    ranks = set()
    for ln in grep_log(log_path, [r"rank\s*[:=]\s*\d+"], limit=400):
        ranks.update(int(x) for x in re.findall(r"rank\s*[:=]\s*(\d+)", ln))

    def last(key: str):
        for r in reversed(steps):
            if key in r:
                return r[key]
        return None

    kl = [r["actor/kl_loss"] for r in steps if "actor/kl_loss" in r]
    gn = [r["actor/grad_norm"] for r in steps if "actor/grad_norm" in r]
    pg = [r["actor/pg_loss"] for r in steps if "actor/pg_loss" in r]

    lora = inspect_lora_checkpoint(ckpt_dir)

    checks["n_steps_logged"] = len(steps)
    checks["world_size_lines"] = world
    checks["distinct_ranks_seen"] = sorted(ranks)[:16]
    checks["kl_loss_per_step"] = kl
    checks["grad_norm_per_step"] = gn
    checks["pg_loss_per_step"] = pg
    checks["reward_mean_per_step"] = [
        r.get("critic/score/mean", r.get("critic/rewards/mean")) for r in steps
    ]
    checks["lora_checkpoint"] = lora

    checks["PASS_ran_steps"] = len(steps) > 0
    checks["PASS_nonzero_kl"] = any(abs(x) > 0 for x in kl)
    checks["PASS_nonzero_grad_norm"] = any(x > 0 for x in gn)
    checks["PASS_lora_updated"] = bool(lora.get("lora_B_moved_off_zero"))
    checks["PASS_multi_gpu"] = len(ranks) > 1 or any("8" in w for w in world)
    checks["ALL_PASS"] = all(v for k, v in checks.items() if k.startswith("PASS_"))
    return checks


# --------------------------------------------------------------------------
# 4. LoRA export for eval_mimo.py
# --------------------------------------------------------------------------
def export_lora_adapter(ckpt_dir: Path, out_dir: Path) -> Path | None:
    """Turn verl's latest actor checkpoint into a peft adapter dir.

    `verl.model_merger` auto-detects LoRA state dicts and writes
    `<target_dir>/lora_adapter/{adapter_config.json,adapter_model.safetensors}`,
    which is exactly what `eval_mimo.py --lora` feeds to vLLM's LoRARequest.
    """
    steps_dirs = sorted(
        ckpt_dir.glob("global_step_*"),
        key=lambda p: int(p.name.rsplit("_", 1)[-1]) if p.name.rsplit("_", 1)[-1].isdigit() else -1,
    )
    if not steps_dirs:
        print("[merge] no global_step_* checkpoint found", flush=True)
        return None
    actor_dir = steps_dirs[-1] / "actor"
    if not actor_dir.exists():
        print(f"[merge] no actor dir under {steps_dirs[-1]}", flush=True)
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", "-m", "verl.model_merger", "merge",
        "--backend", "fsdp",
        "--local_dir", str(actor_dir),
        "--target_dir", str(out_dir),
    ]
    print("[merge] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout or "")[-3000:], flush=True)
    if r.returncode != 0:
        print("[merge] STDERR:\n" + (r.stderr or "")[-3000:], flush=True)

    adapter = out_dir / "lora_adapter"
    if (adapter / "adapter_model.safetensors").exists():
        print(f"[merge] adapter ready: {adapter}", flush=True)
        return adapter
    # Fall back to an adapter the checkpoint manager may already have written.
    for c in sorted(ckpt_dir.glob("**/lora_adapter/adapter_model.safetensors")):
        print(f"[merge] using existing adapter: {c.parent}", flush=True)
        return c.parent
    return None


# --------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--steps", type=int, default=3, help="total_training_steps")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--train-batch-size", type=int, default=12, dest="train_batch_size")
    p.add_argument("--ppo-mini-batch-size", type=int, default=12, dest="ppo_mini_batch_size")
    p.add_argument("--micro-bsz", type=int, default=1, dest="micro_bsz")
    p.add_argument("--rollout-n", type=int, default=8, dest="rollout_n")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--lora-rank", type=int, default=32, dest="lora_rank")
    p.add_argument("--lora-alpha", type=int, default=64, dest="lora_alpha")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-coef", type=float, default=0.001, dest="kl_coef")
    p.add_argument("--adv-estimator", default="grpo", dest="adv_estimator",
                   help="'grpo' for the baseline arm, 'mimo_gar' for the MiMo GAR arm")
    p.add_argument("--reward-fn", default="compute_score", dest="reward_fn",
                   choices=["compute_score", "compute_score_grs"],
                   help="'compute_score' = binary R_test, 'compute_score_grs' = GRS composite")
    p.add_argument("--gar-sharpness", type=float, default=2.0, dest="gar_sharpness",
                   help="GAR inverse temperature (1/tau). 0 == exact GRPO limit")
    p.add_argument("--strategy", default="fsdp2")
    p.add_argument("--rollout-mode", default="async", dest="rollout_mode")
    p.add_argument("--gpu-mem-util", type=float, default=0.55, dest="gpu_mem_util")
    p.add_argument("--max-prompt-length", type=int, default=1024, dest="max_prompt_length")
    p.add_argument("--max-response-length", type=int, default=768, dest="max_response_length")
    p.add_argument("--max-num-seqs", type=int, default=32, dest="max_num_seqs")
    p.add_argument("--param-offload", default="True", dest="param_offload")
    p.add_argument("--reward-workers", type=int, default=8, dest="reward_workers")
    p.add_argument("--save-freq", type=int, default=1, dest="save_freq")
    p.add_argument("--resume-mode", default="auto", dest="resume_mode")
    p.add_argument("--experiment-name", default="grpo_binary_lora", dest="experiment_name")
    # Checkpoints default to the PERSISTENT /cache volume so a run can span
    # several jobs (the worker caps a job at 1200s, and the 122B needs ~7min
    # just to load).
    p.add_argument("--ckpt-dir", default="/cache/hf/_verl_mimo02_ckpt", dest="ckpt_dir")
    p.add_argument("--out", default=str(HERE / "metrics_train.json"))
    p.add_argument("--data-dir", default=None, dest="data_dir")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-merge", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="build data + print config, do not launch")
    p.add_argument("extra", nargs="*", help="extra raw hydra overrides")
    args = p.parse_args()

    t_start = time.perf_counter()
    data_dir = Path(args.data_dir) if args.data_dir else HERE / "_data"
    ckpt_dir = Path(args.ckpt_dir) / args.experiment_name
    log_path = HERE / f"train_{args.experiment_name}.log"

    train_p, val_p, n_train, n_val = build_parquet(data_dir)
    overrides = build_overrides(args, train_p, val_p, ckpt_dir)

    if args.dry_run:
        print("\n".join(overrides))
        return 0

    rc = 0
    if not args.skip_train:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        rc = launch_verl(args, overrides, log_path)

    steps = parse_step_metrics(log_path)
    checks = verify_run(log_path, ckpt_dir, steps)

    adapter = None
    if not args.skip_merge and checks.get("PASS_ran_steps"):
        adapter = export_lora_adapter(ckpt_dir, HERE / "_lora_export")

    result = {
        "model": args.model,
        "n_train_envs": n_train,
        "n_val_envs": n_val,
        "verl_returncode": rc,
        "arm": args.experiment_name,
        "config": {
            "adv_estimator": args.adv_estimator,
            "reward_fn": args.reward_fn,
            "gar_sharpness": args.gar_sharpness,
            "strategy": args.strategy,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "rollout_n": args.rollout_n,
            "tensor_parallel": args.tp,
            "train_batch_size": args.train_batch_size,
            "kl_loss_coef": args.kl_coef,
            "lr": args.lr,
            "steps_requested": args.steps,
            "gpu_memory_utilization": args.gpu_mem_util,
            "param_offload": args.param_offload,
        },
        "step_metrics": steps,
        "gar_diagnostics": parse_gar_diagnostics(log_path),
        "verification": checks,
        "lora_adapter_path": str(adapter) if adapter else None,
        "wall_s": round(time.perf_counter() - t_start, 2),
    }
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n===== VERIFICATION =====", flush=True)
    print(json.dumps({k: v for k, v in checks.items() if k != "world_size_lines"}, indent=2), flush=True)
    if not checks.get("ALL_PASS"):
        print("\n----- log tail -----", flush=True)
        if log_path.exists():
            print("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
