"""Algorithms-category coding RL environments (3 envs).

Each verifier is deterministic: fixed hand-checked cases plus seeded
(`random.Random(fixed_seed)`) inputs graded against an *independently
implemented* brute-force oracle, so off-by-one and greedy-shortcut errors are
caught rather than rewarded.
"""

from __future__ import annotations

ENVS: list[dict] = [
    # ------------------------------------------------------------------ 1
    {
        "env_id": "alg_weighted_interval_schedule",
        "category": "algorithms",
        "entry_point": "max_schedule_value",
        "prompt": """Implement a Python function `max_schedule_value(jobs: list[tuple[int, int, int]]) -> int`.

Each job is a tuple `(start, end, value)` and occupies the half-open time interval `[start, end)`.
Two jobs conflict if their intervals share at least one point in time; jobs that merely touch
(one ends exactly where the next one starts) do NOT conflict.

Return the maximum total value obtainable by selecting a subset of pairwise non-conflicting jobs.

Rules:
- Skip any job whose `end <= start`; such a job can never be scheduled.
- `value` may be negative or zero, and selecting no job at all is allowed, so the answer is never negative.
- `start`, `end` and `value` are arbitrary ints (negatives allowed). `jobs` may be empty and is not sorted.
- Duplicate jobs may appear and each copy may be selected separately (if they do not conflict).
- Your solution must run in O(n log n) time for n up to 100000 jobs; an O(n^2) scan is too slow.

Examples:
- `max_schedule_value([]) == 0`
- `max_schedule_value([(1, 3, 5), (3, 5, 7)]) == 12`
- `max_schedule_value([(1, 4, 5), (3, 5, 7)]) == 7`
- `max_schedule_value([(1, 2, -3), (5, 6, 4)]) == 4`
- `max_schedule_value([(0, 10, 10), (1, 2, 3), (3, 4, 3), (5, 6, 3), (7, 8, 3)]) == 12`
""",
        "reference_solution": r'''
import bisect


def max_schedule_value(jobs):
    usable = [(s, e, v) for s, e, v in jobs if e > s]
    usable.sort(key=lambda job: job[1])
    finish = [job[1] for job in usable]
    best = [0] * (len(usable) + 1)
    for i in range(len(usable)):
        s, e, v = usable[i]
        j = bisect.bisect_right(finish, s, 0, i)
        take = best[j] + v
        skip = best[i]
        best[i + 1] = take if take > skip else skip
    return best[len(usable)]
''',
        "test_code": r'''
import itertools
import random


def _oracle(jobs):
    """Independent exponential-time reference: try every subset."""
    usable = [j for j in jobs if j[1] > j[0]]
    best = 0
    for r in range(1, len(usable) + 1):
        for combo in itertools.combinations(usable, r):
            clash = False
            for a, b in itertools.combinations(combo, 2):
                if a[0] < b[1] and b[0] < a[1]:
                    clash = True
                    break
            if clash:
                continue
            total = 0
            for job in combo:
                total += job[2]
            if total > best:
                best = total
    return best


def _build_cases():
    cases = [
        ([], 0),
        ([(1, 1, 5), (3, 2, 9), (0, 0, 7)], 0),
        ([(1, 3, 5)], 5),
        ([(1, 3, 5), (3, 5, 7)], 12),
        ([(1, 4, 5), (3, 5, 7)], 7),
        ([(1, 4, 5), (3, 5, 4)], 5),
        ([(1, 2, -3)], 0),
        ([(1, 2, -3), (5, 6, 4)], 4),
        ([(0, 10, 10), (1, 2, 3), (3, 4, 3), (5, 6, 3), (7, 8, 3)], 12),
        ([(0, 10, 12), (1, 2, 3), (3, 4, 3), (5, 6, 3), (7, 8, 3)], 12),
        ([(1, 3, 4), (2, 4, 4), (3, 5, 4), (4, 6, 4)], 8),
        ([(1, 2, 5), (2, 3, -1), (3, 4, 5)], 10),
        ([(-5, -1, 6), (-2, 3, 7), (2, 9, 1)], 7),
        ([(5, 6, 3), (1, 2, 4), (2, 5, 1), (0, 1, 2)], 10),
        ([(2, 4, 6), (2, 4, 6), (4, 6, 1)], 7),
        ([(-3, -3, 9), (-4, -2, 2), (-2, 0, 3)], 5),
    ]
    rng = random.Random(778899121)
    for _ in range(45):
        n = rng.randint(1, 7)
        jobs = []
        for _ in range(n):
            s = rng.randint(-6, 8)
            width = rng.randint(0, 4)
            jobs.append((s, s + width, rng.randint(-3, 10)))
        cases.append((jobs, _oracle(jobs)))
    # A large instance that only an O(n log n) solution finishes in time.
    big = []
    for i in range(40000):
        big.append((3 * i, 3 * i + 2, 1))
    cases.append((big, 40000))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('max_schedule_value')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for jobs, expected in cases:
        try:
            got = fn(list(jobs))
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 2
    {
        "env_id": "alg_deadline_job_count",
        "category": "algorithms",
        "entry_point": "max_jobs_done",
        "prompt": """Implement a Python function `max_jobs_done(jobs: list[tuple[int, int]]) -> int`.

Each job is a tuple `(duration, deadline)` of ints with `duration >= 1` and `deadline >= 0`.
A single machine starts at time 0 and runs the jobs you select one after another with no
preemption and no idle gaps. You may run the selected jobs in **any order you choose**.
A selected job is valid only if it *finishes* at a time `<= deadline`.

Return the maximum number of jobs that can be completed on time.

Rules:
- You choose both the subset and its execution order, so pick the order that lets the most jobs finish.
- A job whose `duration > deadline` can never be completed.
- `jobs` may be empty (answer 0) and may contain duplicates.
- Maximise the *count* of completed jobs; total processing time does not matter otherwise.
- Your solution must run in O(n log n) time for n up to 200000 jobs; enumerating subsets is too slow.

Examples:
- `max_jobs_done([]) == 0`
- `max_jobs_done([(3, 4), (2, 2), (1, 3)]) == 2`
- `max_jobs_done([(1, 1), (1, 2), (1, 3)]) == 3`
- `max_jobs_done([(5, 3)]) == 0`
- `max_jobs_done([(2, 5), (2, 5), (2, 5)]) == 2`
""",
        "reference_solution": r'''
import heapq


def max_jobs_done(jobs):
    picked = []
    clock = 0
    for duration, deadline in sorted(jobs, key=lambda job: job[1]):
        heapq.heappush(picked, -duration)
        clock += duration
        if clock > deadline:
            clock += heapq.heappop(picked)
    return len(picked)
''',
        "test_code": r'''
import itertools
import random


def _oracle(jobs):
    """Independent brute force: every subset, scheduled earliest-deadline-first."""
    n = len(jobs)
    best = 0
    for r in range(n, 0, -1):
        if r <= best:
            break
        for combo in itertools.combinations(range(n), r):
            chosen = sorted((jobs[i] for i in combo), key=lambda job: job[1])
            clock = 0
            feasible = True
            for duration, deadline in chosen:
                clock += duration
                if clock > deadline:
                    feasible = False
                    break
            if feasible:
                best = r
                break
    return best


def _build_cases():
    cases = [
        ([], 0),
        ([(3, 4), (2, 2), (1, 3)], 2),
        ([(1, 1), (1, 2), (1, 3)], 3),
        ([(5, 3)], 0),
        ([(2, 5), (2, 5), (2, 5)], 2),
        ([(1, 0)], 0),
        ([(4, 4)], 1),
        ([(1, 9), (1, 9), (1, 9), (1, 9)], 4),
        ([(9, 10), (1, 2), (1, 3), (1, 4)], 3),
        ([(2, 2), (3, 6), (4, 7), (1, 8)], 3),
        ([(6, 6), (1, 1), (1, 2), (1, 3), (1, 4)], 4),
        ([(10, 11), (10, 12), (1, 13)], 2),
        ([(3, 3), (3, 3), (3, 3)], 1),
        ([(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)], 1),
        ([(1, 1), (1, 2), (2, 4), (3, 7)], 4),
        ([(2, 3), (3, 5), (5, 6), (1, 8)], 3),
    ]
    rng = random.Random(44556677)
    for _ in range(40):
        n = rng.randint(1, 8)
        jobs = []
        for _ in range(n):
            duration = rng.randint(1, 6)
            jobs.append((duration, rng.randint(0, 14)))
        cases.append((jobs, _oracle(jobs)))
    # Large instance: 30000 unit jobs with deadlines 1..30000 -> all fit.
    cases.append(([(1, i + 1) for i in range(30000)], 30000))
    # Large instance: deadlines too tight for all, greedy must drop long jobs.
    big = [(5, 100000) for _ in range(30000)]
    cases.append((big, 20000))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('max_jobs_done')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for jobs, expected in cases:
        try:
            got = fn(list(jobs))
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 3
    {
        "env_id": "alg_bounded_trade_profit",
        "category": "algorithms",
        "entry_point": "max_profit",
        "prompt": """Implement a Python function `max_profit(prices: list[int], k: int) -> int`.

`prices[i]` is the price of one share on day `i`. A *trade* means buying on some day `i` and
selling on a later day `j > i`, earning `prices[j] - prices[i]`.

Return the maximum total profit achievable using **at most `k` trades**.

Rules:
- Trades may not overlap in time: if a trade sells on day `j`, the next trade must buy on a day `> j`.
- You hold at most one share at a time.
- Doing nothing is always allowed, so the answer is never negative.
- `k` may be 0, may exceed the number of possible trades, and `prices` may be empty or length 1
  (answer 0 in those cases). Prices are non-negative ints and may repeat.
- Your solution must run in about O(n * min(k, n)) time or better for `len(prices)` up to 20000 and
  `k` up to 100000; enumerating trade combinations is far too slow.

Examples:
- `max_profit([3, 2, 6, 5, 0, 3], 2) == 7`
- `max_profit([1, 2, 3, 4, 5], 1) == 4`
- `max_profit([7, 6, 4, 3, 1], 3) == 0`
- `max_profit([1, 2, 3, 0, 2], 100) == 4`
- `max_profit([5, 11, 3, 50, 60, 90], 2) == 93`
""",
        "reference_solution": r'''
def max_profit(prices, k):
    n = len(prices)
    if n < 2 or k <= 0:
        return 0
    if k >= n // 2:
        gain = 0
        for i in range(1, n):
            step = prices[i] - prices[i - 1]
            if step > 0:
                gain += step
        return gain
    holding = [-10 ** 18] * (k + 1)
    cash = [0] * (k + 1)
    for price in prices:
        for t in range(1, k + 1):
            if cash[t - 1] - price > holding[t]:
                holding[t] = cash[t - 1] - price
            if holding[t] + price > cash[t]:
                cash[t] = holding[t] + price
    return cash[k]
''',
        "test_code": r'''
import itertools
import random


def _oracle_small(prices, k):
    """Exhaustive: every set of non-overlapping (buy, sell) day pairs."""
    n = len(prices)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    best = 0
    limit = min(k, n // 2)
    for r in range(1, limit + 1):
        for combo in itertools.combinations(pairs, r):
            seq = sorted(combo)
            fine = True
            for x in range(len(seq) - 1):
                if seq[x][1] >= seq[x + 1][0]:
                    fine = False
                    break
            if not fine:
                continue
            total = 0
            for i, j in seq:
                total += prices[j] - prices[i]
            if total > best:
                best = total
    return best


def _oracle_single(prices):
    """Independent k == 1 oracle: best single buy/sell pair."""
    best = 0
    if not prices:
        return 0
    low = prices[0]
    for price in prices[1:]:
        if price - low > best:
            best = price - low
        if price < low:
            low = price
    return best


def _oracle_unbounded(prices):
    """Independent k == infinity oracle: sum of positive consecutive deltas."""
    total = 0
    for i in range(1, len(prices)):
        if prices[i] > prices[i - 1]:
            total += prices[i] - prices[i - 1]
    return total


def _build_cases():
    cases = [
        (([], 2), 0),
        (([7], 5), 0),
        (([1, 2], 0), 0),
        (([1, 2], 1), 1),
        (([7, 6, 4, 3, 1], 3), 0),
        (([3, 2, 6, 5, 0, 3], 2), 7),
        (([3, 2, 6, 5, 0, 3], 1), 4),
        (([1, 2, 3, 4, 5], 1), 4),
        (([1, 2, 3, 0, 2], 100), 4),
        (([5, 11, 3, 50, 60, 90], 2), 93),
        (([5, 5, 5, 5], 3), 0),
        (([2, 4, 1], 2), 2),
        (([6, 1, 3, 2, 4, 7], 2), 7),
        (([1, 7, 2, 8, 3, 9], 3), 18),
        (([1, 7, 2, 8, 3, 9], 2), 13),
    ]
    rng = random.Random(1357924680)
    for _ in range(26):
        n = rng.randint(2, 7)
        prices = [rng.randint(0, 9) for _ in range(n)]
        k = rng.randint(1, 3)
        cases.append(((prices, k), _oracle_small(prices, k)))
    for _ in range(14):
        prices = [rng.randint(0, 200) for _ in range(rng.randint(2, 60))]
        cases.append(((prices, 1), _oracle_single(prices)))
    for _ in range(14):
        prices = [rng.randint(0, 200) for _ in range(rng.randint(2, 60))]
        cases.append(((prices, 5000), _oracle_unbounded(prices)))
    # Boundary: k exactly equal to the number of disjoint rises available.
    zigzag = []
    for i in range(50):
        zigzag.append(0 if i % 2 == 0 else 10)
    cases.append(((zigzag, 25), 250))
    cases.append(((zigzag, 24), 240))
    cases.append(((zigzag, 3), 30))
    # Large instance for the efficiency requirement.
    big = [(i * 7919) % 1000 for i in range(8000)]
    cases.append(((big, 1), _oracle_single(big)))
    cases.append(((big, 100000), _oracle_unbounded(big)))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('max_profit')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for (prices, k), expected in cases:
        try:
            got = fn(list(prices), k)
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
]
