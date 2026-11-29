"""Assemble `metrics.json` from the artifacts the GPU runs actually produced.

Deliberately *not* a place where numbers are typed in by hand: every field is read out of a
file written by a run (`eval_*.json`, `train_metrics_*.json`, `gar_verification.json`,
`env_fingerprint.json`). Anything missing is recorded as `null` with a `status` note rather
than filled in, so a partial experiment reports as partial.

Run: `python experiments/verl-mimo-01/collect_metrics.py --out metrics.json`
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_load_error": f"{type(exc).__name__}: {exc}"}


def git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=HERE, capture_output=True, text=True, timeout=30
        ).stdout.strip() or None
    except Exception:
        return None


def eval_summary(d: dict | None) -> dict | None:
    if not d:
        return None
    return {k: v for k, v in d.items() if k != "per_task"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "metrics.json"))
    ap.add_argument("--train-tag", default="grsgar122b")
    ap.add_argument("--baseline-tag", default="base")
    ap.add_argument("--trained-tag", default="grsgar")
    args = ap.parse_args()

    base_eval = load(HERE / f"eval_{args.baseline_tag}.json")
    trained_eval = load(HERE / f"eval_{args.trained_tag}.json")
    verification = load(HERE / "gar_verification.json")
    fingerprint = load(HERE / "env_fingerprint.json")

    # Every train_metrics_*.json on disk, so multi-invocation (resumed) runs all show up.
    train_runs = {}
    for p in sorted(HERE.glob("train_metrics_*.json")):
        tag = p.name[len("train_metrics_"):-len(".json")]
        train_runs[tag] = load(p)

    main_run = train_runs.get(args.train_tag)

    # ---- headline comparison ------------------------------------------------------------
    comparison = None
    if base_eval and trained_eval:
        def d(key: str) -> float | None:
            a, b = base_eval.get(key), trained_eval.get(key)
            return None if a is None or b is None else round(b - a, 4)

        comparison = {
            "metric_source": "read-only eval_mimo.py on the 12 held-out val environments",
            "baseline": {
                "val_pass_at_1": base_eval.get("val_pass_at_1"),
                "val_grs_score": base_eval.get("val_grs_score"),
                "mean_output_tokens": base_eval.get("mean_output_tokens"),
                "hack_rate": base_eval.get("hack_rate"),
            },
            "grs_gar_lora": {
                "val_pass_at_1": trained_eval.get("val_pass_at_1"),
                "val_grs_score": trained_eval.get("val_grs_score"),
                "mean_output_tokens": trained_eval.get("mean_output_tokens"),
                "hack_rate": trained_eval.get("hack_rate"),
            },
            "delta": {
                "val_pass_at_1": d("val_pass_at_1"),
                "val_grs_score": d("val_grs_score"),
                "mean_output_tokens": d("mean_output_tokens"),
                "hack_rate": d("hack_rate"),
            },
        }

    # ---- GAR-actually-ran evidence, straight from the training log ----------------------
    gar_runtime = None
    if main_run and isinstance(main_run.get("gar"), dict):
        g = main_run["gar"]
        gar_runtime = {
            "estimator_registered": g.get("estimator_registered"),
            "fell_back_to_plain_grpo": g.get("fell_back_to_plain_grpo"),
            "n_gar_calls": g.get("n_gar_calls"),
            "groups_redistributed": g.get("groups_redistributed"),
            "groups_lambda_capped": g.get("groups_lambda_capped"),
            "hacks_zeroed": g.get("hacks_zeroed"),
            "max_sum_drift_observed": g.get("max_sum_drift_observed"),
            "note": (
                "max_sum_drift_observed is the largest |sum_P A' - sum_P A| measured on real "
                "122B rollouts over the groups where Eq. (3)'s identity is claimed (uncapped)."
            ),
        }

    out = {
        "experiment": "verl-mimo-01",
        "title": (
            "Distributed 8xH100 verl RL post-training of Qwen/Qwen3.5-122B-A10B with "
            "MiMo-V2.6 GRS + GAR"
        ),
        "model": "Qwen/Qwen3.5-122B-A10B",
        "hardware": "8x NVIDIA H100 80GB HBM3 (640 GB VRAM), single node",
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "environment": fingerprint,
        "offline_verification": verification,
        "baseline_eval": eval_summary(base_eval),
        "post_training_eval": eval_summary(trained_eval),
        "comparison": comparison,
        "gar_runtime_evidence": gar_runtime,
        "training_runs": train_runs,
    }

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[collect] wrote {args.out}")
    for k in ("baseline_eval", "post_training_eval", "comparison", "gar_runtime_evidence"):
        print(f"  {k}: {'present' if out[k] else 'MISSING'}")
    print(f"  training_runs: {list(train_runs)}")


if __name__ == "__main__":
    main()
