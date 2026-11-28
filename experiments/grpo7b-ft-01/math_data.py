"""Deterministic multi-step math & algebra benchmark with exact programmatic verifier."""

from __future__ import annotations

import random
import re


def _make_problem(rng: random.Random) -> dict:
    kind = rng.choice(["quad_eval", "linear_sys", "modular", "rate_chain"])
    if kind == "quad_eval":
        a = rng.randint(2, 9)
        b = rng.randint(-15, 15)
        c = rng.randint(-40, 40)
        x = rng.randint(-12, 12)
        ans = a * x * x + b * x + c
        q = f"Evaluate {a}x^2 + ({b})x + ({c}) at x = {x}. Put your final integer answer inside \\boxed{{}}."
    elif kind == "linear_sys":
        x = rng.randint(-20, 30)
        y = rng.randint(-20, 30)
        a1, b1 = rng.randint(2, 7), rng.randint(2, 7)
        a2, b2 = rng.randint(1, 6), -rng.randint(1, 6)
        r1 = a1 * x + b1 * y
        r2 = a2 * x + b2 * y
        ans = x + y
        q = (
            f"Solve the system: {a1}x + {b1}y = {r1} and {a2}x + ({b2})y = {r2}. "
            f"What is x + y? Put your final integer answer inside \\boxed{{}}."
        )
    elif kind == "modular":
        a = rng.randint(17, 199)
        b = rng.randint(13, 149)
        c = rng.randint(23, 97)
        m = rng.randint(7, 29)
        ans = (a * b + c * c) % m
        q = f"Compute ({a} * {b} + {c}^2) mod {m}. Put your final integer answer inside \\boxed{{}}."
    else:
        r1 = rng.randint(12, 48)
        t1 = rng.randint(3, 14)
        r2 = rng.randint(15, 55)
        t2 = rng.randint(2, 11)
        loss = rng.randint(10, 95)
        ans = r1 * t1 + r2 * t2 - loss
        q = (
            f"A factory produces {r1} units/hr for {t1} hours, then {r2} units/hr for {t2} hours, "
            f"and {loss} defective units are discarded. How many good units remain? "
            f"Put your final integer answer inside \\boxed{{}}."
        )
    return {"question": q, "answer": str(ans)}


def get_dataset(n_train: int = 500, n_val: int = 100) -> tuple[list[dict], list[dict]]:
    rng_tr = random.Random(202601)
    rng_va = random.Random(202699)
    return [_make_problem(rng_tr) for _ in range(n_train)], [_make_problem(rng_va) for _ in range(n_val)]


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
    return 1.0 if (pred is not None and pred == gold.strip()) else 0.0
