"""Distributed `verl` RL post-training of Qwen/Qwen3.5-122B-A10B on 8x H100, with the
MiMo-V2.6 groupwise grading algorithms (`--algo grs_gar`, the default) or the Step-1
binary-GRPO baseline (`--algo binary_grpo`).

MiMo-V2.6 GRS + GAR
-------------------
* **GRS** (Groupwise Reward Synthesis) -- `mimo_reward.py` with `MIMO_REWARD_MODE=grs` scores
  each rollout as `R_i = R_i^test * S_i^sol * S_i^beh`. Failing or reward-hacking trajectories
  stay hard 0; passing ones are differentiated by craftsmanship and conciseness. The rubric
  terms come from the read-only `mimo_envs.score_craftsmanship`, so this is numerically the
  `r_grs` that the read-only `eval_mimo.py` reports as `val_grs_score`.
* **GAR** (Groupwise Advantage Redistribution) -- `mimo_gar_hook.py` registers a `grs_gar`
  advantage estimator that takes verl's own GRPO advantages and redistributes them inside each
  rollout group: hacking trajectories are zeroed, and the passing set `P` is rescaled by
  `lambda = sum_{j in P} A_j / sum_{j in P} (f_j A_j)`, `A'_i = lambda f_i A_i`, which preserves
  `sum_P A` exactly. The algorithms live in `mimo_grs_gar.py` and are unit-tested in
  `test_grs_gar.py`.

What this actually runs
-----------------------
A genuine `verl` PPO/GRPO job (`verl.trainer.main_ppo`) on a Ray cluster over all 8 GPUs:
  * **Actor**  : FSDP2-sharded `Qwen3_5MoeForConditionalGeneration` (~250 GB bf16) + PEFT LoRA.
  * **Rollout**: vLLM engine, tensor-parallel across the same 8 GPUs (hybrid/colocated engine),
                 weights resynced from the FSDP actor every step.
  * **Ref**    : the same FSDP module with the LoRA adapter *disabled* (verl's `ref_in_actor`
                 path, auto-enabled when `lora_rank > 0`), so the KL term is well-defined
                 without a second 250 GB model copy.
  * **Reward** : `mimo_reward.compute_score` -> `mimo_envs.verify_rollout`, binary pass/fail.

Binary GRPO (the Step-1 baseline) means `algorithm.adv_estimator=grpo` with the scalar reward
set to the hard test outcome `r_test in {0,1}`. Group-relative advantages come from
`rollout.n` samples per prompt. The MiMo craftsmanship rubrics are logged but excluded from
the reward -- that is exactly what GRS/GAR will change in Step 2.

Operational notes
-----------------
The remote worker caps a single job at ~1100 s, which is shorter than a full training run for
a 122B model (weight load alone is minutes). So this script is built to be **resumable**: the
checkpoint dir lives on the persistent Modal volume and `trainer.resume_mode=auto` picks up
where the last invocation stopped. Re-invoke with a larger `--total-steps` to continue.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import threading
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3.5-122B-A10B"

# Persistent (Modal volume) workspace: survives between run_gpu.py invocations, and is shared
# across worker containers -- the `h100x8` tier is heterogeneous (seen: 8x H100 80GB and
# 8x H200 143GB), so a later poll may land on a different box than the one that is training.
PERSIST = Path(os.environ.get("MIMO_PERSIST_DIR", "/cache/hf/verl-mimo-01"))


def gpu_mem_gib() -> float:
    """Per-GPU total memory in GiB (0.0 if undetectable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        vals = [float(x) for x in out.split() if x.strip().isdigit()]
        return min(vals) / 1024.0 if vals else 0.0
    except Exception:
        return 0.0


def sh(cmd: list[str], env: dict | None = None, log_path: Path | None = None, timeout: float | None = None) -> int:
    """Run a command, streaming output to stdout and optionally tee-ing to a log file.

    The soft timeout is enforced by a watchdog thread rather than checked inside the stdout
    loop. Checking it per line only works while the child keeps talking: a child that hangs
    silently (or just goes quiet during a long model load) would never be terminated, the job
    would run into the worker's hard ~1200 s kill, and this script would die before writing its
    metrics summary. Since the whole run is built around being resumable from per-step
    checkpoints, losing the summary to a hard kill is the expensive failure mode.
    """
    print(f"\n$ {' '.join(shlex.quote(c) for c in cmd)}\n", flush=True)
    f = log_path.open("a", encoding="utf-8") if log_path else None
    timer = None
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
        )
        assert proc.stdout is not None

        if timeout is not None:
            def _stop() -> None:
                print(
                    f"\n[train] soft timeout after {timeout}s -- terminating child\n", flush=True
                )
                try:
                    proc.terminate()
                except Exception:
                    pass

            timer = threading.Timer(timeout, _stop)
            timer.daemon = True
            timer.start()

        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if f:
                f.write(line)
                f.flush()
        return proc.wait()
    finally:
        if timer is not None:
            timer.cancel()
        if f:
            f.close()


# verl's console logger emits lines like:
#   step:3 - actor/kl:0.0012 - critic/score/mean:0.25 - ...
_STEP_RE = re.compile(r"^step:(\d+)\s+-\s+(.*)$")


def parse_metrics(log_text: str) -> list[dict]:
    """Extract verl's per-step metric dicts from the training log."""
    steps = []
    for line in log_text.splitlines():
        line = line.strip()
        m = _STEP_RE.match(line)
        if not m:
            continue
        rec: dict = {"step": int(m.group(1))}
        for field in m.group(2).split(" - "):
            if ":" not in field:
                continue
            k, _, v = field.rpartition(":")
            try:
                rec[k.strip()] = float(v)
            except ValueError:
                rec[k.strip()] = v.strip()
        steps.append(rec)
    return steps


# mimo_gar_hook prints one such line per advantage computation, e.g.
#   [GAR] call=3 base=grs groups=12 applied=7 capped=0 hacks_zeroed=0 passing=31/96 ...
_GAR_RE = re.compile(
    r"\[GAR\] call=(\d+) base=(\w+) groups=(\d+) applied=(\d+) capped=(\d+) "
    r"hacks_zeroed=(\d+) passing=(\d+)/(\d+) "
    r"lam_mean=(\S+) max_sum_drift=(\S+) skips=(.*)$"
)


def parse_gar(log_text: str) -> dict:
    """Extract proof from the training log that GAR actually ran (and stayed sum-preserving)."""
    calls, drifts = [], []
    registered = "registered adv_estimator 'grs_gar'" in log_text
    inactive = "GAR is NOT active" in log_text
    for line in log_text.splitlines():
        m = _GAR_RE.search(line.strip())
        if not m:
            continue
        try:
            drift = float(m.group(10))
        except ValueError:
            drift = float("nan")
        calls.append(
            {
                "call": int(m.group(1)),
                "base": m.group(2),
                "groups": int(m.group(3)),
                "applied": int(m.group(4)),
                "capped": int(m.group(5)),
                "hacks_zeroed": int(m.group(6)),
                "passing": int(m.group(7)),
                "n": int(m.group(8)),
                "lam_mean": m.group(9),
                "max_sum_drift": drift,
                "skips": m.group(11),
            }
        )
        drifts.append(drift)
    return {
        "estimator_registered": registered,
        "fell_back_to_plain_grpo": inactive,
        "n_gar_calls": len(calls),
        "groups_redistributed": sum(c["applied"] for c in calls),
        "groups_lambda_capped": sum(c["capped"] for c in calls),
        "hacks_zeroed": sum(c["hacks_zeroed"] for c in calls),
        # The headline invariant, measured on real rollouts rather than only in unit tests.
        "max_sum_drift_observed": max(drifts) if drifts else None,
        "calls": calls[-20:],
    }


# The worker's PATH nvcc is CUDA 12.4, but torch is built for cu130 and FlashInfer's JIT
# passes `--compress-mode=size` (CUDA >= 12.8 only), so vLLM engine init dies with
# "nvcc fatal : Unknown option '--compress-mode=size'". torch ships a complete CUDA 13.5
# toolkit in site-packages; point CUDA_HOME/PATH at it instead.
CU13 = Path("/usr/local/lib/python3.11/site-packages/nvidia/cu13")

# ...but pointing CUDA_HOME straight at the cu13 wheel is what broke the Step-1 smoke run:
# FlashInfer's JIT emits `-L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs`, while the wheel keeps
# its libraries in `lib/` and ships no `lib64/` at all, so linking died with
#   /usr/bin/ld: cannot find -lcudart: No such file or directory
# during vLLM engine init. Build a small shim CUDA_HOME on the persistent volume that has the
# `lib64/` layout FlashInfer expects (plus a `lib64/stubs/libcuda.so` -> the driver library).
CUDA_SHIM = PERSIST / "cudahome"


def ensure_cuda_home() -> Path | None:
    """Create/refresh the shim CUDA_HOME and return it (None if cu13 is absent)."""
    if not (CU13 / "bin" / "nvcc").exists():
        return None
    lib64 = CUDA_SHIM / "lib64"
    stubs = lib64 / "stubs"
    stubs.mkdir(parents=True, exist_ok=True)

    def link(src: Path, dst: Path) -> None:
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and os.readlink(dst) == str(src):
                return
            dst.unlink()
        dst.symlink_to(src)

    for sub in ("bin", "include", "nvvm", "cccl"):
        if (CU13 / sub).exists():
            link(CU13 / sub, CUDA_SHIM / sub)
    for so in (CU13 / "lib").iterdir():
        link(so, lib64 / so.name)
    # `-lcudart` needs an unversioned soname; the wheel only ships libcudart.so.13.
    link(CU13 / "lib" / "libcudart.so.13", lib64 / "libcudart.so")
    for cand in (
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so"),
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
    ):
        if cand.exists():
            link(cand, stubs / "libcuda.so")
            break
    print(f"[train] CUDA_HOME shim ready at {CUDA_SHIM} (lib64 -> {CU13}/lib)")
    return CUDA_SHIM

# Extra site dir on the persistent volume holding packages the worker image is missing
# (currently just torchdata). Populated by `--install-deps`.
PYLIBS = PERSIST / "pylibs"
MISSING_DEPS = ["torchdata"]

# Ray worker setup hook that registers the GAR advantage estimator (see mimo_gar_hook.py).
GAR_HOOK = "mimo_gar_hook.setup"


def ensure_deps() -> None:
    """Install the worker image's missing packages into PYLIBS (idempotent).

    `--no-deps` is essential: a plain `pip install --target` drags in a second torch
    (~5 GB) that would shadow the image's torch 2.14+cu130 once PYLIBS is on PYTHONPATH.
    """
    PYLIBS.mkdir(parents=True, exist_ok=True)
    for pkg in MISSING_DEPS:
        if list(PYLIBS.glob(f"{pkg}*")):
            print(f"[train] dep already present: {pkg}")
            continue
        print(f"[train] installing {pkg} -> {PYLIBS}")
        rc = sh([sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir",
                 "--no-deps", "--target", str(PYLIBS), pkg])
        if rc != 0:
            raise SystemExit(f"failed to install {pkg} (rc={rc})")


def gar_env(a: argparse.Namespace) -> dict:
    """GRS/GAR settings, read by mimo_reward.py and mimo_gar_hook.py.

    Defined once here and reused for both the launcher's subprocess env and Ray's
    `runtime_env.env_vars`, so the trainer actor and the reward workers cannot drift apart.
    """
    return {
        "MIMO_REWARD_MODE": "grs" if a.algo == "grs_gar" else "binary",
        "MIMO_GAR_BASE": a.gar_base,
        "MIMO_GAR_F_MIN": str(a.gar_f_min),
        "MIMO_GAR_EPS": str(a.gar_eps),
        "MIMO_GAR_LAM_CAP": str(a.gar_lam_cap),
        "MIMO_GAR_RECENTER": "0" if a.gar_no_recenter else "1",
    }


def build_env(a: argparse.Namespace | None = None) -> dict:
    """Environment for the verl subprocess: correct nvcc + JIT caches on the persistent volume."""
    env = dict(os.environ)
    cache = PERSIST / "cache"
    for sub in ("flashinfer", "vllm", "triton", "inductor"):
        (cache / sub).mkdir(parents=True, exist_ok=True)

    env.update(
        {
            "HF_HOME": env.get("HF_HOME", "/cache/hf"),
            "TOKENIZERS_PARALLELISM": "false",
            "RAY_DEDUP_LOGS": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            # Belt-and-braces for the Step-1 engine-init crash: even with a correct CUDA_HOME,
            # there is no reason to JIT-build FlashInfer's *multi-node* NVLink allreduce
            # (trtllm_mnnvl_comm) for a single-node TP=8 job. Keep vLLM on its own allreduce.
            "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VERL_LOGGING_LEVEL": "INFO",
            "PYTHONUNBUFFERED": "1",
            # Persist JIT/compile artifacts so resumed runs skip recompilation.
            "FLASHINFER_CACHE_DIR": str(cache / "flashinfer"),
            "VLLM_CACHE_ROOT": str(cache / "vllm"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            # HERE: mimo_reward.py imports mimo_envs from the experiment dir inside Ray workers.
            # PYLIBS: torchdata (StatefulDataLoader), which the legacy RayPPOTrainer imports but
            # the worker image lacks. Installed with --no-deps so it cannot shadow the real torch.
            "PYTHONPATH": os.pathsep.join([str(HERE), str(PYLIBS), env.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        }
    )
    # ---- GRS / GAR knobs, read by mimo_reward.py and mimo_gar_hook.py -----------------
    if a is not None:
        env.update(gar_env(a))
        print(
            f"[train] algo={a.algo} reward_mode={env['MIMO_REWARD_MODE']} "
            f"gar_base={a.gar_base} f_min={a.gar_f_min} lam_cap={a.gar_lam_cap or 'uncapped'}"
        )

    cuda_home = ensure_cuda_home()
    if cuda_home is not None:
        env["CUDA_HOME"] = str(cuda_home)
        env["CUDA_PATH"] = str(cuda_home)
        env["PATH"] = str(cuda_home / "bin") + os.pathsep + env.get("PATH", "")
        # The cu13 wheel pairs a 13.5 nvcc with 13.0 toolkit headers, and FlashInfer's vendored
        # CCCL demands an exact major.minor match, so JIT dies with "CUDA compiler and CUDA
        # toolkit headers are incompatible". 13.5-compiler/13.0-headers is within CUDA's minor
        # version compatibility guarantee, so take CCCL's documented escape hatch.
        prepend = "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
        existing = env.get("NVCC_PREPEND_FLAGS", "")
        env["NVCC_PREPEND_FLAGS"] = f"{existing} {prepend}".strip()
        print(f"[train] CUDA_HOME -> {cuda_home}; NVCC_PREPEND_FLAGS={env['NVCC_PREPEND_FLAGS']}")
    else:
        print(f"[train] WARNING: {CU13} not found; FlashInfer JIT may fail against PATH nvcc")
    return env


def build_overrides(a: argparse.Namespace, data_dir: Path, ckpt_dir: Path) -> list[str]:
    targets = "[" + ",".join(a.target_modules.split(",")) + "]"
    # `grs_gar` is our estimator from mimo_gar_hook: verl's own GRPO advantages followed by
    # MiMo-V2.6 GAR redistribution. `grpo` reproduces the Step-1 binary baseline.
    adv_est = "grs_gar" if a.algo == "grs_gar" else "grpo"
    ov = [
        # ---------------- algorithm ----------------
        f"algorithm.adv_estimator={adv_est}",
        "algorithm.norm_adv_by_std_in_grpo=True",
        "algorithm.use_kl_in_reward=False",  # KL enters via the actor loss, not the reward
        # ---------------- data ----------------
        f"data.train_files={data_dir / 'train.parquet'}",
        f"data.val_files={data_dir / 'val.parquet'}",
        f"data.train_batch_size={a.train_batch_size}",
        f"data.max_prompt_length={a.max_prompt_length}",
        f"data.max_response_length={a.max_response_length}",
        "data.filter_overlong_prompts=True",
        "data.truncation=error",
        "data.shuffle=True",
        "data.seed=1",
        # Match eval_mimo.py's non-thinking prompt format. The schema declares this as an
        # empty struct dict, so a plain override fails with "Key 'enable_thinking' is not in
        # struct"; '++' force-adds the key.
        "++data.apply_chat_template_kwargs={enable_thinking:false}",
        # ---------------- model + LoRA ----------------
        f"actor_rollout_ref.model.path={a.model}",
        f"actor_rollout_ref.model.lora_rank={a.lora_rank}",
        f"actor_rollout_ref.model.lora_alpha={a.lora_alpha}",
        f"actor_rollout_ref.model.target_modules={targets}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        f"actor_rollout_ref.model.use_remove_padding={a.use_remove_padding}",
        # verl defaults the HF attn_implementation to flash_attention_2, but flash_attn is not
        # installed on this worker, so model init dies with "FlashAttention2 has been toggled
        # on, but ... doesn't seem to be installed". sdpa is correct and needs no extra package
        # (and with use_remove_padding=False there is no varlen requirement).
        # override_config is an empty struct dict in the schema, hence '++'.
        f"++actor_rollout_ref.model.override_config.attn_implementation={a.attn_impl}",
        # ---------------- actor: FSDP2 ----------------
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bf16",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={a.param_offload}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={a.param_offload}",
        "actor_rollout_ref.actor.fsdp_config.fsdp_size=-1",
        f"actor_rollout_ref.actor.optim.lr={a.lr}",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={a.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={a.micro_bsz}",
        "actor_rollout_ref.actor.ppo_epochs=1",
        "actor_rollout_ref.actor.clip_ratio=0.2",
        "actor_rollout_ref.actor.entropy_coeff=0.0",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        # Non-zero KL: explicit KL-in-loss against the adapter-disabled base policy.
        "actor_rollout_ref.actor.use_kl_loss=True",
        f"actor_rollout_ref.actor.kl_loss_coef={a.kl_coef}",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.use_torch_compile=False",
        # LoRA-only checkpoints (MiB, not GiB) on the persistent volume.
        "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]",
        # Not declared on the actor's checkpoint subclass schema (only on the base
        # CheckpointConfig), so force-add it; the checkpoint manager reads it via getattr/.get.
        "++actor_rollout_ref.actor.checkpoint.save_lora_only=True",
        # ---------------- rollout: vLLM TP=8, colocated ----------------
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.mode={a.rollout_mode}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={a.rollout_tp}",
        f"actor_rollout_ref.rollout.n={a.group_size}",
        f"actor_rollout_ref.rollout.temperature={a.temperature}",
        "actor_rollout_ref.rollout.top_p=1.0",
        "actor_rollout_ref.rollout.top_k=-1",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={a.gpu_mem_util}",
        f"actor_rollout_ref.rollout.max_model_len={a.max_prompt_length + a.max_response_length}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={a.max_prompt_length + a.max_response_length}",
        "actor_rollout_ref.rollout.enforce_eager=True",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        "actor_rollout_ref.rollout.enable_chunked_prefill=False",
        "actor_rollout_ref.rollout.enable_prefix_caching=False",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={a.micro_bsz}",
        # Greedy validation inside verl, mirroring eval_mimo.py.
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.0",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=False",
        "actor_rollout_ref.rollout.val_kwargs.n=1",
        # ---------------- ref policy ----------------
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={a.micro_bsz}",
        # ---------------- reward ----------------
        f"reward.custom_reward_function.path={HERE / 'mimo_reward.py'}",
        "reward.custom_reward_function.name=compute_score",
        "reward.reward_manager.name=naive",
        f"reward.num_workers={a.reward_workers}",
        # ---------------- trainer ----------------
        "trainer.n_gpus_per_node=8",
        "trainer.nnodes=1",
        f"trainer.total_training_steps={a.total_steps}",
        f"trainer.total_epochs={a.epochs}",
        f"trainer.save_freq={a.save_freq}",
        f"trainer.test_freq={a.test_freq}",
        f"trainer.val_before_train={a.val_before_train}",
        "trainer.logger=[console]",
        "trainer.project_name=verl_mimo_01",
        f"trainer.experiment_name={a.algo}_qwen35_122b_a10b",
        f"trainer.default_local_dir={ckpt_dir}",
        "trainer.resume_mode=auto",
        "trainer.critic_warmup=0",
        "trainer.balance_batch=True",
        # verl 0.9.1's default V1 TaskRunner unconditionally does `import transfer_queue`
        # and force-sets transfer_queue.enable=True; that package is not installed on this
        # worker, so V1 cannot start. The legacy RayPPOTrainer is also the better-tested
        # FSDP + PEFT LoRA + vLLM path (it is what implements ref_in_actor).
        "trainer.use_v1=False",
    ]

    if adv_est == "grs_gar":
        # verl resolves the advantage estimator inside the TaskRunner Ray *actor*, so the
        # estimator has to be registered in that process. Ray runs
        # `runtime_env.worker_process_setup_hook` at startup in every worker process, which is
        # where mimo_gar_hook.setup() installs the `grs_gar` estimator. PYTHONPATH is pinned
        # explicitly because runtime_env.env_vars replaces (not extends) the worker env.
        pythonpath = os.pathsep.join([str(HERE), str(PYLIBS)])
        ov += [
            f"++trainer.ray_init.runtime_env.worker_process_setup_hook={GAR_HOOK}",
            f"++trainer.ray_init.runtime_env.env_vars.PYTHONPATH={pythonpath}",
        ]
        ov += [
            f"++trainer.ray_init.runtime_env.env_vars.{k}={v}" for k, v in gar_env(a).items()
        ]

    if a.extra:
        ov.extend(a.extra)
    return ov


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID, help="HF model id (use a small cached Qwen3.5 for pipeline smoke tests)")
    # Algorithm: Step-1 baseline vs Step-2 MiMo-V2.6 GRS+GAR
    p.add_argument(
        "--algo",
        default="grs_gar",
        choices=["binary_grpo", "grs_gar"],
        help="binary_grpo = Step-1 baseline (binary r_test reward, plain GRPO advantages); "
        "grs_gar = Step-2 MiMo-V2.6 (GRS multiplicative reward + GAR advantage redistribution)",
    )
    p.add_argument("--gar-f-min", type=float, default=0.5, help="GAR quality factors f in [f_min, 1]")
    p.add_argument("--gar-eps", type=float, default=1e-8, help="GAR: |denominator| below this falls back to the original advantages")
    p.add_argument(
        "--gar-lam-cap",
        type=float,
        default=0.0,
        help="GAR: cap on |lambda| (<=0 means the paper's uncapped update, whose sum identity is exact)",
    )
    p.add_argument(
        "--gar-base",
        default="grs",
        choices=["grs", "binary"],
        help="reward forming A_i = R_i - R_bar: 'binary' is paper-exact Eq. (3); 'grs' is the "
        "GRS+GAR composition (needed because a binary base makes an all-pass group degenerate)",
    )
    p.add_argument("--gar-no-recenter", action="store_true", help="skip the paper's final zero-mean recentering")
    # Scale / schedule
    p.add_argument("--total-steps", type=int, default=6, help="trainer.total_training_steps (cumulative across resumes)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--train-batch-size", type=int, default=12, help="prompts per step (36 train tasks)")
    p.add_argument("--ppo-mini-batch-size", type=int, default=12, help="prompts per optimizer step (== batch => on-policy)")
    p.add_argument("--micro-bsz", type=int, default=1, help="sequences per GPU per micro-step")
    p.add_argument("--group-size", type=int, default=8, help="rollout.n -- GRPO group size")
    # Lengths
    p.add_argument("--max-prompt-length", type=int, default=512)
    p.add_argument("--max-response-length", type=int, default=640)
    # Optimization
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-coef", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=1.0)
    # LoRA
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    # Engine knobs
    p.add_argument("--rollout-tp", type=int, default=8)
    # verl 0.9.1 removed rollout.mode=sync (RolloutConfig.__post_init__ raises); async is the
    # only supported value. Colocation is controlled by hybrid_engine, not by this flag.
    p.add_argument("--rollout-mode", default="async", choices=["async"])
    p.add_argument(
        "--gpu-mem-util",
        type=float,
        default=None,
        help="vLLM fraction of TOTAL GPU memory. Default: auto (0.45 on 80GB cards, 0.60 on >=120GB).",
    )
    p.add_argument("--param-offload", default="False", choices=["True", "False"])
    p.add_argument("--use-remove-padding", default="False", choices=["True", "False"])
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    p.add_argument("--reward-workers", type=int, default=8)
    # Bookkeeping
    p.add_argument("--save-freq", type=int, default=1)
    p.add_argument("--test-freq", type=int, default=-1)
    p.add_argument("--val-before-train", default="False", choices=["True", "False"])
    p.add_argument("--soft-timeout", type=float, default=None, help="terminate verl after N seconds (checkpoints are per-step)")
    p.add_argument("--run-tag", default="run")
    p.add_argument("--dry-run", action="store_true", help="print the verl command and exit")
    p.add_argument("--extra", nargs="*", default=[], help="extra raw hydra overrides")
    a = p.parse_args()

    # The h100x8 tier is heterogeneous, so size the vLLM pool from the card we actually got.
    if a.gpu_mem_util is None:
        mem = gpu_mem_gib()
        a.gpu_mem_util = 0.60 if mem >= 120 else 0.45
        print(f"[train] detected {mem:.0f} GiB/GPU -> rollout.gpu_memory_utilization={a.gpu_mem_util}")

    data_dir = HERE / "data"
    # Per-run-tag checkpoint dir: resume_mode=auto must never pick up a checkpoint from a
    # different model/LoRA shape (e.g. a small-model smoke test).
    ckpt_dir = PERSIST / "ckpt" / a.run_tag
    log_dir = PERSIST / "logs"
    for d in (data_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---- 0. missing worker-image deps -----------------------------------------
    ensure_deps()

    # ---- 1. datasets -----------------------------------------------------------
    rc = sh([sys.executable, str(HERE / "prepare_data.py"), "--out-dir", str(data_dir)])
    if rc != 0:
        raise SystemExit(f"prepare_data.py failed with {rc}")

    # ---- 2. environment --------------------------------------------------------
    env = build_env(a)

    # ---- 3. launch verl --------------------------------------------------------
    overrides = build_overrides(a, data_dir, ckpt_dir)
    cmd = [sys.executable, "-m", "verl.trainer.main_ppo"] + overrides

    if a.dry_run:
        print("\n".join(overrides))
        return

    log_path = log_dir / f"train_{a.run_tag}.log"
    t0 = time.perf_counter()
    rc = sh(cmd, env=env, log_path=log_path, timeout=a.soft_timeout)
    wall = time.perf_counter() - t0

    # ---- 4. metrics ------------------------------------------------------------
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    steps = parse_metrics(log_text)
    gar_evidence = parse_gar(log_text)

    ckpts = sorted(
        (d for d in ckpt_dir.glob("global_step_*") if d.is_dir()),
        key=lambda d: int(d.name.rsplit("_", 1)[-1]),
    )
    summary = {
        "run_tag": a.run_tag,
        "returncode": rc,
        "wall_s": round(wall, 2),
        "n_steps_logged": len(steps),
        "checkpoints": [d.name for d in ckpts],
        "latest_checkpoint": str(ckpts[-1]) if ckpts else None,
        "gar": gar_evidence,
        "config": {
            "model": a.model,
            "algo": a.algo,
            "adv_estimator": "grs_gar" if a.algo == "grs_gar" else "grpo",
            "reward": "R_test*S_sol*S_beh (GRS)" if a.algo == "grs_gar" else "binary r_test",
            "gar_base": a.gar_base,
            "gar_f_min": a.gar_f_min,
            "gar_lam_cap": a.gar_lam_cap or "uncapped",
            "gar_recenter": not a.gar_no_recenter,
            "lora_rank": a.lora_rank,
            "lora_alpha": a.lora_alpha,
            "target_modules": a.target_modules,
            "group_size": a.group_size,
            "train_batch_size": a.train_batch_size,
            "lr": a.lr,
            "kl_loss_coef": a.kl_coef,
            "total_steps": a.total_steps,
        },
        "steps": steps,
    }

    out_local = HERE / f"train_metrics_{a.run_tag}.json"
    out_persist = PERSIST / f"train_metrics_{a.run_tag}.json"
    for pth in (out_local, out_persist):
        try:
            pth.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except OSError as e:
            print(f"[train] could not write {pth}: {e}")

    print("\n===== TRAIN SUMMARY =====")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("steps", "gar")}, indent=2))
    print("\n----- GAR -----")
    print(json.dumps({k: v for k, v in gar_evidence.items() if k != "calls"}, indent=2))
    for s in steps:
        keys = ("step", "critic/score/mean", "critic/rewards/mean", "actor/kl_loss", "actor/kl", "actor/pg_loss", "actor/grad_norm")
        print({k: s[k] for k in keys if k in s})
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
