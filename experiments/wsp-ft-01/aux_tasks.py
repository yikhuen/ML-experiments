"""Auxiliary algorithmic task families for weight-space programming.

LEAKAGE FIREWALL
----------------
`eval_adapt.py` holds out three task families that we must NEVER train on:

  * `seq_rule`  -- iterated affine map, f(n) = k*n + c applied 3x
  * `bit_xor`   -- bitwise XOR of two integers, then an addition
  * `poly_mod`  -- difference of squares, reduced modulo m

So every family defined here is forbidden from using any of the following
operations, which are the *defining skills* of the held-out families:

  * multiplication or any iterated/composed map (f(f(f(x))))
  * bitwise operations (XOR/AND/OR/shifts)
  * modular arithmetic / remainders
  * squaring or differences of squares

What the auxiliary families DO share with the held-out families is the
*response interface*: a short natural-language prompt ending in "Answer:"
whose completion is a single integer followed by EOS. That is deliberate and
is the thing meta-initialization is supposed to transfer. It is disclosed
explicitly in the write-up rather than hidden, because a reader must be able
to separate "learned the output interface" from "learned the held-out skill".

Three disjoint pools, so that selection never touches the official benchmark:

  META  -- used to meta-initialize / fine-tune the checkpoint (gradients flow)
  PROXY -- used ONLY to score candidate programs (hyperparameter selection)
  (official seq_rule/bit_xor/poly_mod -- never generated for training, and
   only ever measured by the locked eval_adapt.py harness)

`verify_firewall()` asserts the ban list and string-level disjointness from
the official splits. Reading the official prompts in order to *exclude* them
is a firewall, not training.
"""

from __future__ import annotations

import random

# Operations that define the held-out families. No auxiliary family may use them.
FORBIDDEN_OPS = (
    "multiplication",
    "iterated_affine_map",
    "bitwise_xor",
    "modular_arithmetic",
    "squaring",
)

# Substrings that must never appear in an auxiliary prompt. These target the
# *operations*, not incidental English: "how many times does X appear" is
# counting, so the multiplication test looks for the symbol and the verb rather
# than the word "times".
FORBIDDEN_SUBSTRINGS = (
    "XOR",
    "xor",
    " mod ",
    "modulo",
    "remainder",
    "^2",
    "squared",
    "square of",
    "f(f(",
    "f(n)",
    "*",            # catches "3*n" and any multiplication expression
    "multiply",
    "multiplied",
    "product of",
    "double the",
    "triple the",
)

_WORDS = [
    "elephant", "banana", "strawberry", "mountain", "keyboard", "umbrella",
    "lantern", "crocodile", "pineapple", "telescope", "waterfall", "notebook",
    "butterfly", "chocolate", "sunflower", "avalanche", "dictionary", "harmonica",
    "porcupine", "windmill", "cathedral", "lemonade", "tambourine", "zeppelin",
]

_SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "a small boat drifted past the harbour at dawn",
    "she packed three books and a thermos of tea",
    "rain fell steadily on the tin roof all night",
    "the old library smelled of dust and paper",
    "two cyclists waited patiently at the crossing",
]


# --------------------------------------------------------------------------
# META pool: used for meta-initialization (gradients flow through these).
# Counting, ordering, lookup and string structure. No multiplication, no
# bitwise ops, no modular arithmetic, no squares, no composed maps.
# --------------------------------------------------------------------------

def _t_count_occurrences(rng: random.Random) -> tuple[str, str]:
    target = rng.randint(1, 9)
    n = rng.randint(5, 9)
    xs = [rng.randint(1, 9) for _ in range(n)]
    k = rng.randint(1, 3)
    for pos in rng.sample(range(n), min(k, n)):
        xs[pos] = target
    return (
        f"How many times does {target} appear in the list {xs}? Answer:",
        f" {xs.count(target)}",
    )


def _t_list_max(rng: random.Random) -> tuple[str, str]:
    xs = [rng.randint(3, 97) for _ in range(rng.randint(4, 7))]
    return f"What is the largest value in the list {xs}? Answer:", f" {max(xs)}"


def _t_list_min(rng: random.Random) -> tuple[str, str]:
    xs = [rng.randint(3, 97) for _ in range(rng.randint(4, 7))]
    return f"What is the smallest value in the list {xs}? Answer:", f" {min(xs)}"


def _t_index_lookup(rng: random.Random) -> tuple[str, str]:
    xs = [rng.randint(2, 89) for _ in range(rng.randint(4, 7))]
    i = rng.randint(1, len(xs))
    return (
        f"In the list {xs}, what is the element at position {i} (1-indexed)? Answer:",
        f" {xs[i - 1]}",
    )


def _t_rank_lookup(rng: random.Random) -> tuple[str, str]:
    xs = rng.sample(range(2, 95), rng.randint(4, 6))
    i = rng.randint(1, len(xs))
    return (
        f"After sorting the list {xs} in increasing order, which value is in "
        f"position {i}? Answer:",
        f" {sorted(xs)[i - 1]}",
    )


def _t_word_length(rng: random.Random) -> tuple[str, str]:
    w = rng.choice(_WORDS)
    return f"How many letters are in the word '{w}'? Answer:", f" {len(w)}"


def _t_vowel_count(rng: random.Random) -> tuple[str, str]:
    w = rng.choice(_WORDS)
    return (
        f"How many vowels are in the word '{w}'? Answer:",
        f" {sum(ch in 'aeiou' for ch in w)}",
    )


def _t_set_intersection(rng: random.Random) -> tuple[str, str]:
    a = rng.sample(range(1, 20), rng.randint(4, 6))
    b = rng.sample(range(1, 20), rng.randint(4, 6))
    return (
        f"How many values appear in both {sorted(a)} and {sorted(b)}? Answer:",
        f" {len(set(a) & set(b))}",
    )


def _t_digit_reverse(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(1023, 9876)
    return (
        f"Write the digits of {n} in reverse order. Answer:",
        f" {str(n)[::-1]}",
    )


def _t_longest_run(rng: random.Random) -> tuple[str, str]:
    letters = "abcd"
    s = ""
    while len(s) < rng.randint(7, 11):
        s += rng.choice(letters) * rng.randint(1, 4)
    best = cur = 1
    for i in range(1, len(s)):
        cur = cur + 1 if s[i] == s[i - 1] else 1
        best = max(best, cur)
    return (
        f"In the string '{s}', how long is the longest run of one repeated "
        f"letter? Answer:",
        f" {best}",
    )


def _t_word_count(rng: random.Random) -> tuple[str, str]:
    s = rng.choice(_SENTENCES)
    return f"How many words are in the sentence \"{s}\"? Answer:", f" {len(s.split())}"


META_FAMILIES = {
    "count_occurrences": _t_count_occurrences,
    "list_max": _t_list_max,
    "list_min": _t_list_min,
    "index_lookup": _t_index_lookup,
    "rank_lookup": _t_rank_lookup,
    "word_length": _t_word_length,
    "vowel_count": _t_vowel_count,
    "set_intersection": _t_set_intersection,
    "digit_reverse": _t_digit_reverse,
    "longest_run": _t_longest_run,
    "word_count": _t_word_count,
}


# --------------------------------------------------------------------------
# PROXY pool: used ONLY to score candidate programs. Disjoint from META
# (so a meta-initialized model cannot have memorized them) and from the
# official families. Multi-step but additive/comparative only.
# --------------------------------------------------------------------------

def _p_list_sum(rng: random.Random) -> tuple[str, str]:
    xs = [rng.randint(4, 48) for _ in range(rng.randint(3, 4))]
    return f"What is the total when you add up {xs}? Answer:", f" {sum(xs)}"


def _p_digit_sum(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(1000, 9999)
    return (
        f"Add together the individual digits of {n}. Answer:",
        f" {sum(int(d) for d in str(n))}",
    )


def _p_char_position(rng: random.Random) -> tuple[str, str]:
    w = rng.choice(_WORDS)
    ch = rng.choice(sorted(set(w)))
    return (
        f"At which position (1-indexed) does the letter '{ch}' first appear "
        f"in '{w}'? Answer:",
        f" {w.index(ch) + 1}",
    )


def _p_count_between(rng: random.Random) -> tuple[str, str]:
    xs = [rng.randint(1, 60) for _ in range(rng.randint(5, 8))]
    lo = rng.randint(5, 25)
    hi = lo + rng.randint(8, 25)
    return (
        f"How many values in {xs} are strictly greater than {lo} and strictly "
        f"less than {hi}? Answer:",
        f" {sum(lo < x < hi for x in xs)}",
    )


def _p_running_total(rng: random.Random) -> tuple[str, str]:
    start = rng.randint(10, 60)
    adds = [rng.randint(3, 19) for _ in range(3)]
    return (
        f"A counter starts at {start}. It then increases by {adds[0]}, then by "
        f"{adds[1]}, then by {adds[2]}. What does it read? Answer:",
        f" {start + sum(adds)}",
    )


PROXY_FAMILIES = {
    "list_sum": _p_list_sum,
    "digit_sum": _p_digit_sum,
    "char_position": _p_char_position,
    "count_between": _p_count_between,
    "running_total": _p_running_total,
}


# --------------------------------------------------------------------------
# Samplers
# --------------------------------------------------------------------------

def sample_pool(families: dict, n: int, seed: int) -> list[tuple[str, str]]:
    """Sample n (prompt, answer) pairs uniformly across the given families."""
    rng = random.Random(seed)
    names = sorted(families)
    return [families[rng.choice(names)](rng) for _ in range(n)]


def meta_task_batches(n_tasks: int, batches_per_task: int, bs: int, seed: int):
    """Yield (family_name, [batch, ...]) for meta-training.

    Each "task" is one auxiliary family, so the inner loop adapts to a single
    coherent skill -- which is what makes this meta-learning over task
    families rather than plain multi-task mixing.
    """
    rng = random.Random(seed)
    names = sorted(META_FAMILIES)
    out = []
    for _ in range(n_tasks):
        fam = rng.choice(names)
        fn = META_FAMILIES[fam]
        batches = [[fn(rng) for _ in range(bs)] for _ in range(batches_per_task)]
        out.append((fam, batches))
    return out


def proxy_splits(seed_adapt: int = 90001, seed_test: int = 90099, n_test: int = 240):
    """Mirror eval_adapt.get_adaptation_splits() on the PROXY pool.

    The adaptation split keeps the official size (160, so the locked 40x8 step
    schedule wraps exactly twice, as it does officially), but the test split is
    enlarged to 240 by default: selection across ~20 arms needs a smaller
    standard error than the official n=80 provides (SE 1.7% vs 3.0%).
    """
    adapt = sample_pool(PROXY_FAMILIES, 160, seed_adapt)
    test = sample_pool(PROXY_FAMILIES, n_test, seed_test)
    return adapt, test


# --------------------------------------------------------------------------
# Firewall verification
# --------------------------------------------------------------------------

def verify_firewall(verbose: bool = True) -> dict:
    """Assert auxiliary families never touch held-out skills or prompts."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_adapt import get_adaptation_splits  # official held-out splits

    off_adapt, off_test = get_adaptation_splits()
    official_prompts = {p for p, _ in off_adapt} | {p for p, _ in off_test}

    # Large sample from both auxiliary pools.
    aux = sample_pool(META_FAMILIES, 4000, 12345) + sample_pool(PROXY_FAMILIES, 4000, 54321)

    bad_substr = []
    for prompt, _ in aux:
        for frag in FORBIDDEN_SUBSTRINGS:
            if frag in prompt:
                bad_substr.append((frag, prompt))
    if bad_substr:
        raise AssertionError(f"Forbidden operation surfaced in aux prompt: {bad_substr[:3]}")

    aux_prompts = {p for p, _ in aux}
    overlap = aux_prompts & official_prompts
    if overlap:
        raise AssertionError(f"Aux prompt collides with official prompt: {list(overlap)[:3]}")

    # Positive control: the ban list must actually be able to detect the
    # held-out operations. Every official prompt has to trip it, otherwise the
    # firewall above would be passing vacuously.
    undetected = [
        p for p in official_prompts
        if not any(frag in p for frag in FORBIDDEN_SUBSTRINGS)
    ]
    if undetected:
        raise AssertionError(
            "Ban list failed its positive control -- these held-out prompts were "
            f"NOT detected as forbidden: {undetected[:3]}"
        )

    meta_prompts = {p for p, _ in sample_pool(META_FAMILIES, 4000, 777)}
    proxy_prompts = {p for p, _ in sample_pool(PROXY_FAMILIES, 4000, 778)}
    meta_proxy_overlap = meta_prompts & proxy_prompts
    if meta_proxy_overlap:
        raise AssertionError(f"META/PROXY pools overlap: {list(meta_proxy_overlap)[:3]}")

    report = {
        "n_meta_families": len(META_FAMILIES),
        "n_proxy_families": len(PROXY_FAMILIES),
        "aux_prompts_checked": len(aux),
        "official_prompts_checked": len(official_prompts),
        "forbidden_substring_hits": 0,
        "aux_official_prompt_overlap": 0,
        "meta_proxy_prompt_overlap": 0,
        "ban_list_positive_control": "all official prompts correctly flagged",
        "forbidden_ops": list(FORBIDDEN_OPS),
        "shared_with_official_by_design": "response interface only (prompt ends 'Answer:', completion is one integer + EOS)",
    }
    if verbose:
        print("[firewall] PASS")
        for k, v in report.items():
            print(f"  {k}: {v}")
    return report


if __name__ == "__main__":
    verify_firewall()
    print("\n-- META samples --")
    for p, a in sample_pool(META_FAMILIES, 6, 1):
        print(f"  {p!r} -> {a!r}")
    print("\n-- PROXY samples --")
    for p, a in sample_pool(PROXY_FAMILIES, 6, 2):
        print(f"  {p!r} -> {a!r}")
