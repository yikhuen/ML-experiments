"""Auxiliary task families for Reptile meta-training in wsp-ft-02 (pure Python, no torch).

Every family here is disjoint by construction from eval_adapt.py's held-out families:
  seq_rule : 3x iterated affine map f(f(f(x0))) with f(n) = k*n + c
  bit_xor  : (a XOR b) + c
  poly_mod : (a^2 - b^2) mod m
No family below uses bitwise ops, modular reduction, powers/squares, or function
iteration/composition, and no prompt wrapper reuses the eval template ("Compute ... Answer:",
"Define f(n) ..."). Shared primitives (+, -, x on small integers) are basic arithmetic the base
model already knows from pretraining; they are not a held-out task family.

All randomness comes from this module's own seeds; check_leakage.py regenerates the exact
streams consumed by program_weights.py and audits every sample against the eval splits.
"""

from __future__ import annotations

import random
import string
from typing import Callable, Iterator

Sample = tuple[str, str]  # (prompt, answer) -- answer has a leading space, EOS added by trainer
TaskFn = Callable[[random.Random], tuple[str, int]]


def _fmt(xs: list[int]) -> str:
    return ", ".join(str(x) for x in xs)


def list_sum(rng: random.Random) -> tuple[str, int]:
    xs = [rng.randint(1, 60) for _ in range(rng.randint(3, 5))]
    return f"What is the sum of {_fmt(xs)}?", sum(xs)


def list_max(rng: random.Random) -> tuple[str, int]:
    xs = rng.sample(range(1, 100), rng.randint(4, 7))
    return f"What is the largest number in the list {_fmt(xs)}?", max(xs)


def list_min(rng: random.Random) -> tuple[str, int]:
    xs = rng.sample(range(1, 100), rng.randint(4, 7))
    return f"What is the smallest number in the list {_fmt(xs)}?", min(xs)


def signed_diff(rng: random.Random) -> tuple[str, int]:
    a, b = rng.randint(0, 80), rng.randint(0, 80)
    return f"What is {a} minus {b}?", a - b


def product(rng: random.Random) -> tuple[str, int]:
    a, b = rng.randint(2, 12), rng.randint(2, 40)
    return f"What is {a} times {b}?", a * b


def count_occ(rng: random.Random) -> tuple[str, int]:
    target = rng.randint(0, 9)
    xs = [rng.randint(0, 9) for _ in range(rng.randint(6, 10))]
    seq = " ".join(str(x) for x in xs)
    return f"How many times does {target} appear in the sequence {seq}?", xs.count(target)


def alpha_pos(rng: random.Random) -> tuple[str, int]:
    i = rng.randint(0, 25)
    letter = string.ascii_lowercase[i]
    return f"What is the position of the letter '{letter}' in the English alphabet?", i + 1


def digit_sum(rng: random.Random) -> tuple[str, int]:
    n = rng.randint(100, 99999)
    return f"What is the sum of the digits of {n}?", sum(int(d) for d in str(n))


# ---- Meta-validation families (never trained on). Each composes two trained primitives,
# mirroring how the eval families compose primitives, but none touches the eval operators.
def list_range(rng: random.Random) -> tuple[str, int]:
    """max, min and subtraction."""
    xs = rng.sample(range(1, 100), rng.randint(4, 6))
    return (
        f"What is the difference between the largest and smallest of {_fmt(xs)}?",
        max(xs) - min(xs),
    )


def count_greater(rng: random.Random) -> tuple[str, int]:
    """comparison and counting."""
    xs = rng.sample(range(1, 100), rng.randint(5, 7))
    thr = rng.randint(20, 80)
    return f"How many numbers in the list {_fmt(xs)} are greater than {thr}?", sum(x > thr for x in xs)


def first_plus_last(rng: random.Random) -> tuple[str, int]:
    """positional selection and addition."""
    xs = [rng.randint(1, 60) for _ in range(rng.randint(4, 6))]
    return f"What is the first number plus the last number in the list {_fmt(xs)}?", xs[0] + xs[-1]


META_TRAIN_FAMILIES: dict[str, TaskFn] = {
    "alpha_pos": alpha_pos,
    "count_occ": count_occ,
    "digit_sum": digit_sum,
    "list_max": list_max,
    "list_min": list_min,
    "list_sum": list_sum,
    "product": product,
    "signed_diff": signed_diff,
}
META_VAL_FAMILIES: dict[str, TaskFn] = {
    "count_greater": count_greater,
    "first_plus_last": first_plus_last,
    "list_range": list_range,
}

# Prompt wrappers deliberately avoid the eval template ("... Answer:").
WRAPPERS = ("Q: {q}\nA:", "Question: {q}\nReply:", "{q}\nResult:")


def render(rng: random.Random, fn: TaskFn) -> Sample:
    q, ans = fn(rng)
    return rng.choice(WRAPPERS).format(q=q), f" {ans}"


def training_stream(
    seed: int, outer_steps: int, inner_steps: int, batch_size: int
) -> Iterator[tuple[str, list[list[Sample]]]]:
    """Yields (family, inner_batches) per Reptile outer step; one family per inner loop."""
    rng = random.Random(1_000_003 * (seed + 1))
    names = sorted(META_TRAIN_FAMILIES)
    for _ in range(outer_steps):
        name = rng.choice(names)
        fn = META_TRAIN_FAMILIES[name]
        yield name, [[render(rng, fn) for _ in range(batch_size)] for _ in range(inner_steps)]


def meta_val_splits(n_adapt: int = 160, n_test: int = 96) -> dict[str, tuple[list[Sample], list[Sample]]]:
    """Held-out *auxiliary* families used for model selection and diagnostics.

    Same split sizes/protocol shape as the locked benchmark (160 adapt, cycled over 40 x bs 8),
    but built only from META_VAL_FAMILIES -- never from eval_adapt.py's task families.
    """
    out = {}
    for k, (name, fn) in enumerate(sorted(META_VAL_FAMILIES.items())):
        rng_a, rng_t = random.Random(424_241 + 10 * k), random.Random(424_243 + 10 * k)
        out[name] = (
            [render(rng_a, fn) for _ in range(n_adapt)],
            [render(rng_t, fn) for _ in range(n_test)],
        )
    return out
