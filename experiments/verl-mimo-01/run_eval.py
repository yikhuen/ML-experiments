"""Launcher for the read-only `eval_mimo.py` on the 8xH100 worker.

`eval_mimo.py` must not be modified, but it needs the same worker-environment fixes that
`train_verl_mimo.py` discovered the hard way (a `lib64`-shaped `CUDA_HOME` shim for FlashInfer's
JIT, FlashInfer's multi-node allreduce disabled, JIT caches on the persistent volume, and
`sitecustomize.py` on `PYTHONPATH` so the vLLM `WeightsMapper` shim reaches the engine's
`multiprocessing` children). So this wrapper reuses `train_verl_mimo.build_env()` verbatim and
execs the evaluator as a subprocess under it -- the environment is fixed *around* the read-only
file rather than inside it.

It also tees the evaluator's stdout to the persistent volume and copies the resulting metrics
JSON back into the experiment directory, so `run_gpu.py`'s small-artifact sync returns it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_verl_mimo as T  # noqa: E402  (reuse the proven env setup)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=T.MODEL_ID)
    p.add_argument("--lora", default=None, help="path to a LoRA adapter dir (vLLM LoRARequest)")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--tag", default="base", help="names the output file: eval_<tag>.json")
    args = p.parse_args()

    out_persist = T.PERSIST / f"eval_{args.tag}.json"
    out_persist.parent.mkdir(parents=True, exist_ok=True)
    log_path = T.PERSIST / "logs" / f"eval_{args.tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = T.build_env()
    # eval_mimo.py imports mimo_envs via sys.path, but its verify_rollout subprocess runs
    # `python -I -c`, which ignores PYTHONPATH -- that is fine, the runner is self-contained.

    cmd = [
        sys.executable,
        str(HERE / "eval_mimo.py"),
        "--model", args.model,
        "--tp", str(args.tp),
        "--out", str(out_persist),
    ]
    if args.lora:
        cmd += ["--lora", args.lora]

    t0 = time.perf_counter()
    rc = T.sh(cmd, env=env, log_path=log_path)
    wall = time.perf_counter() - t0
    print(f"\n[run_eval] tag={args.tag} rc={rc} wall={wall:.1f}s")

    if out_persist.exists():
        local = HERE / f"eval_{args.tag}.json"
        shutil.copyfile(out_persist, local)
        res = json.loads(out_persist.read_text(encoding="utf-8"))
        print("\n===== EVAL SUMMARY =====")
        print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=2))
    else:
        print(f"[run_eval] no metrics written to {out_persist}")

    raise SystemExit(rc)


if __name__ == "__main__":
    main()
