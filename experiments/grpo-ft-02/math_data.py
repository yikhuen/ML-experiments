"""Deterministic multi-step arithmetic & linear equation dataset with exact verifier."""

from __future__ import annotations

import random
import re


def _make_problem(rng: random.Random) -> dict:
    kind = rng.choice(["arith", "linear", "word_rate"])
    if kind == "arith":
        a = rng.randint(12, 95)
        b = rng.randint(7, 48)
        c = rng.randint(3, 19)
        d = rng.randint(10, 80)
        ans = (a * b) - (c * d)
        q = f"Compute ({a} * {b}) - ({c} * {d}). Put your final integer answer inside \\boxed{{}}."
    elif kind == "linear":
        x = rng.randint(-25, 45)
        m = rng.randint(3, 14)
        k = rng.randint(5, 60)
        rhs = m * x + k
        ans = x
        q = f"Solve for x: {m}x + {k} = {rhs}. Put your final integer answer inside \\boxed{{}}."
    else:
        r1 = rng.randint(4, 18)
        t1 = rng.randint(2, 9)
        r2 = rng.randint(5, 22)
        t2 = rng.randint(2, 8)
        ans = r1 * t1 + r2 * t2
        q = (
            f"A machine produces {r1} units/hour for {t1} hours, then {r2} units/hour for {t2} hours. "
            f"How many total units are produced? Put your final integer answer inside \\boxed{{}}."
        )
    return {"question": q, "answer": str(ans)}


def get_dataset(n_train: int = 400, n_val: int = 80) -> tuple[list[dict], list[dict]]:
    rng_tr = random.Random(12345)
    rng_va = random.Random(99999)
    train = [_make_problem(rng_tr) for _ in range(n_train)]
    val = [_make_problem(rng_va) for _ in range(n_val)]
    return train, val


def extract_answer(text: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if matches:
        raw = matches[-1].strip().replace(",", "")
        m = re.search(r"-?\d+", raw)
        if m:
            return m.group(0)
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def verify_response(text: str, gold: str) -> float:
    pred = extract_answer(text)
    if pred is None:
        return 0.0
    return 1.0 if pred == gold.strip() else 0.0
