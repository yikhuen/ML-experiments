"""Build verl-format parquet datasets from the read-only `mimo_envs.py` task splits.

verl's `RLHFDataset` expects one row per prompt with columns:
  - `prompt`      : list[dict] chat messages (role/content)
  - `data_source` : str, routed to the reward manager
  - `reward_model`: {"style": ..., "ground_truth": ...}
  - `extra_info`  : dict, passed through to the custom reward fn

The system prompt here is byte-identical to the one `eval_mimo.py` uses, so the
training distribution matches the held-out evaluation distribution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mimo_envs  # noqa: E402

# Must match eval_mimo.py exactly.
SYSTEM_PROMPT = "Solve the coding problem cleanly and concisely. Output ONLY one ```python ... ``` block."
DATA_SOURCE = "mimo_envs"


def to_rows(tasks: list[dict], split: str) -> list[dict]:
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
                "reward_model": {"style": "rule", "ground_truth": t["task_id"]},
                "extra_info": {
                    "index": i,
                    "split": split,
                    "task_id": t["task_id"],
                    "entry_point": t["entry_point"],
                },
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(_HERE / "data"))
    args = ap.parse_args()

    import pandas as pd

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_tasks, val_tasks = mimo_envs.get_splits()
    assert len(train_tasks) == 36, f"expected 36 train tasks, got {len(train_tasks)}"
    assert len(val_tasks) == 12, f"expected 12 val tasks, got {len(val_tasks)}"

    train_p = out / "train.parquet"
    val_p = out / "val.parquet"
    pd.DataFrame(to_rows(train_tasks, "train")).to_parquet(train_p, index=False)
    pd.DataFrame(to_rows(val_tasks, "val")).to_parquet(val_p, index=False)

    print(f"[prepare_data] wrote {train_p} ({len(train_tasks)} train tasks)")
    print(f"[prepare_data] wrote {val_p} ({len(val_tasks)} val tasks)")
    print(f"[prepare_data] train task_ids: {[t['task_id'] for t in train_tasks]}")
    print(f"[prepare_data] val   task_ids: {[t['task_id'] for t in val_tasks]}")


if __name__ == "__main__":
    main()
