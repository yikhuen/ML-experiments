"""Coding RL Environment Suite — 16 diverse, calibrated Python coding RL environments.

Target: RLVR/GRPO training of small open models (e.g. `Qwen/Qwen3.5-9B`) for real
coding-capability gains on HumanEval / MBPP / LiveCodeBench-style benchmarks.

Design principles
-----------------
1. **Original, bespoke specifications.** Every task has a hand-written rule set rather
   than a famous benchmark problem, so the model must *read the spec and reason*
   instead of recalling a memorized solution.
2. **Dense partial credit.** Each verifier runs 12-18 independent graded cases, so a
   GRPO group of k rollouts almost always has non-zero reward variance (advantage
   signal) even when no rollout fully solves the task.
3. **Edge-case-first verifiers.** Empty inputs, singletons, negative numbers, ties,
   duplicate keys, boundary comparisons, exception paths, and off-by-one traps are
   all covered, so off-by-one bugs and trivial stubs score near zero.
4. **Stub-resistant.** Expected outputs almost never equal `None` / `0` / `[]` / `''`,
   and class-based tasks require real object behaviour, so degenerate constant
   functions are rejected.
5. **Token-budget aware.** Reference solutions stay in the ~20-45 line range so a 9B
   model can plausibly emit a complete answer inside a 512-new-token rollout; the
   difficulty comes from specification density, not from output length.
6. **Deterministic.** No clocks, no randomness, no filesystem, no network, no
   dict-iteration-order dependence in expected values.

Each environment is a dict with keys:
  env_id, category, prompt, entry_point, reference_solution, test_code
`test_code` defines `evaluate(ns: dict) -> {"reward": float in [0,1], "passed": bool,
"n_passed": int, "n_total": int}` where `ns` is the candidate's executed globals.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Shared graded-verifier prelude (inlined into every test_code so each verifier
# stays fully self-contained when exec'd in an isolated subprocess).
# ---------------------------------------------------------------------------

_PRELUDE = '''
class Raises:
    """Sentinel marking a case whose expected outcome is an exception type."""

    def __init__(self, exc):
        self.exc = exc


def _check(fn, args, exp):
    try:
        got = fn(*args)
    except Exception as e:
        return isinstance(exp, Raises) and isinstance(e, exp.exc)
    if isinstance(exp, Raises):
        return False
    try:
        return bool(got == exp) and type(got) is type(exp)
    except Exception:
        return False


def _grade(fn, cases):
    n_total = len(cases)
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': n_total}
    n_passed = 0
    for args, exp in cases:
        if _check(fn, args, exp):
            n_passed += 1
    return {
        'reward': n_passed / n_total,
        'passed': n_passed == n_total,
        'n_passed': n_passed,
        'n_total': n_total,
    }


def _grade_scenarios(ctor, scenarios):
    """Grade a class/callable factory against a list of (scenario_fn, expected)."""
    n_total = len(scenarios)
    if not callable(ctor):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': n_total}
    n_passed = 0
    for fn, exp in scenarios:
        try:
            got = fn(ctor)
        except Exception:
            continue
        try:
            if got == exp and type(got) is type(exp):
                n_passed += 1
        except Exception:
            continue
    return {
        'reward': n_passed / n_total,
        'passed': n_passed == n_total,
        'n_passed': n_passed,
        'n_total': n_total,
    }
'''


def _env(env_id, category, entry_point, prompt, reference_solution, test_body):
    return {
        "env_id": env_id,
        "category": category,
        "entry_point": entry_point,
        "prompt": prompt,
        "reference_solution": reference_solution,
        "test_code": _PRELUDE + "\n" + test_body,
    }


# ===========================================================================
# 1. algorithms — k-th smallest pairwise distance + multiplicity
# ===========================================================================

_P_KTH = """Implement a Python function with this exact signature:

    kth_pair_distance(nums: list[int], k: int) -> tuple[int, int]

Consider every unordered pair of distinct positions (i, j) with i < j in `nums`, and
the value abs(nums[i] - nums[j]). Conceptually sort that multiset of pairwise
distances in non-decreasing order.

Return a 2-tuple `(distance, multiplicity)` where:
  - `distance` is the k-th element of that sorted multiset (k is 1-indexed), and
  - `multiplicity` is how many of the pairs have exactly that distance.

Rules and edge cases:
  - If k < 1, or k exceeds the total number of pairs, return `(-1, 0)`.
  - `nums` may be empty, a singleton, unsorted, negative, and may contain duplicates
    (duplicate values produce distance-0 pairs, which do count).
  - `multiplicity` counts pairs of positions, not pairs of distinct values.

Examples:
    kth_pair_distance([1, 3, 1], 1) == (0, 1)
    kth_pair_distance([1, 3, 1], 2) == (2, 2)
    kth_pair_distance([1, 3, 1], 3) == (2, 2)
    kth_pair_distance([1, 3, 1], 4) == (-1, 0)
    kth_pair_distance([-4, 2, 9], 2) == (7, 1)
    kth_pair_distance([5, 5, 5], 2) == (0, 3)

Reply with only a single ```python``` code block defining `kth_pair_distance`.
"""

_R_KTH = '''def kth_pair_distance(nums, k):
    arr = sorted(nums)
    n = len(arr)
    total = n * (n - 1) // 2
    if k < 1 or k > total:
        return (-1, 0)

    def count_le(limit):
        if limit < 0:
            return 0
        acc = 0
        lo = 0
        for hi in range(n):
            while arr[hi] - arr[lo] > limit:
                lo += 1
            acc += hi - lo
        return acc

    left, right = 0, arr[-1] - arr[0]
    while left < right:
        mid = (left + right) // 2
        if count_le(mid) >= k:
            right = mid
        else:
            left = mid + 1
    return (left, count_le(left) - count_le(left - 1))
'''

_T_KTH = """
def evaluate(ns):
    fn = ns.get('kth_pair_distance')
    cases = [
        (([], 1), (-1, 0)),
        (([7], 1), (-1, 0)),
        (([1, 3, 1], 0), (-1, 0)),
        (([1, 3, 1], -2), (-1, 0)),
        (([1, 3, 1], 4), (-1, 0)),
        (([1, 3, 1], 1), (0, 1)),
        (([1, 3, 1], 2), (2, 2)),
        (([1, 3, 1], 3), (2, 2)),
        (([-4, 2, 9], 1), (6, 1)),
        (([-4, 2, 9], 2), (7, 1)),
        (([-4, 2, 9], 3), (13, 1)),
        (([5, 5, 5], 2), (0, 3)),
        (([5, 5, 5], 3), (0, 3)),
        (([0, 10], 1), (10, 1)),
        (([-7, -7, 0, 8], 4), (8, 1)),
        (([-7, -7, 0, 8], 5), (15, 2)),
        (([-7, -7, 0, 8], 6), (15, 2)),
        (([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 20), (3, 7)),
        (([100, 1, 50, 50, 2, 99], 8), (49, 4)),
        (([3, 3, 3, 3], 6), (0, 6)),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 2. algorithms — spaced labelling DP (no repeat in any window of 3)
# ===========================================================================

_P_SPACED = """Implement a Python function with this exact signature:

    min_spaced_cost(costs: list[list[int]]) -> int

`costs` has one row per slot, in order. `costs[i][L]` is the cost of assigning label
`L` to slot `i`. Every row has the same length `k >= 1` (labels are `0 .. k-1`).

Assign exactly one label to every slot so that **no label repeats inside any window
of three consecutive slots**. Formally, for every valid index i:
    label[i] != label[i-1]  and  label[i] != label[i-2]
(labels two apart must also differ; labels three apart may repeat).

Return the minimum achievable total cost, or `-1` if no valid assignment exists.

Rules and edge cases:
  - `costs == []` -> return 0 (an empty assignment costs nothing).
  - A single slot is always satisfiable; return the cheapest label in that row.
  - Costs may be negative, so you must truly minimise and cannot stop early on 0.
  - Feasibility depends on k: two slots need k >= 2, and three or more slots need
    k >= 3.

Examples:
    min_spaced_cost([]) == 0
    min_spaced_cost([[4, 9, 2]]) == 2
    min_spaced_cost([[1, 5], [5, 1]]) == 2
    min_spaced_cost([[1, 5], [1, 5]]) == 6
    min_spaced_cost([[1, 2, 3], [1, 2, 3], [1, 2, 3]]) == 6
    min_spaced_cost([[1, 2], [3, 4], [5, 6]]) == -1

Reply with only a single ```python``` code block defining `min_spaced_cost`.
"""

_R_SPACED = '''def min_spaced_cost(costs):
    n = len(costs)
    if n == 0:
        return 0
    k = len(costs[0])
    if n == 1:
        return min(costs[0])
    if k < 2 or (n >= 3 and k < 3):
        return -1
    best = {}
    for a in range(k):
        for b in range(k):
            if a != b:
                best[(a, b)] = costs[0][a] + costs[1][b]
    for i in range(2, n):
        nxt = {}
        for (a, b), val in best.items():
            for c in range(k):
                if c == a or c == b:
                    continue
                cand = val + costs[i][c]
                key = (b, c)
                if key not in nxt or cand < nxt[key]:
                    nxt[key] = cand
        best = nxt
        if not best:
            return -1
    return min(best.values())
'''

_T_SPACED = """
def evaluate(ns):
    fn = ns.get('min_spaced_cost')
    cases = [
        (([],), 0),
        (([[4, 9, 2]],), 2),
        (([[7]],), 7),
        (([[-3, 5, 1]],), -3),
        (([[1, 5], [5, 1]],), 2),
        (([[1, 5], [1, 5]],), 6),
        (([[9]],), 9),
        (([[1], [2]],), -1),
        (([[1, 2], [3, 4], [5, 6]],), -1),
        (([[1, 2, 3], [1, 2, 3], [1, 2, 3]],), 6),
        (([[1, 100, 100], [100, 1, 100], [100, 100, 1]],), 3),
        (([[1, 100, 100], [1, 100, 100], [1, 100, 100]],), 201),
        (([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],), 0),
        (([[-5, -1, -1], [-1, -5, -1], [-1, -1, -5], [-5, -1, -1]],), -20),
        (([[2, 8, 6], [7, 1, 9], [4, 5, 3], [1, 6, 8]],), 7),
        (([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]],), 7),
        (([[5, 1, 1], [5, 1, 1], [5, 1, 1], [5, 1, 1], [5, 1, 1]],), 9),
        (([[3, 3, 3], [3, 3, 3]],), 6),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 3. data_structures — capacity + TTL cache with LRU eviction
# ===========================================================================

_P_TTL = """Implement a Python class with this exact interface:

    class TTLCache:
        def __init__(self, capacity: int)                       # capacity >= 1
        def put(self, key, value, now: int, ttl: int) -> None
        def get(self, key, now: int)                            # value, or None
        def size(self, now: int) -> int
        def stats(self) -> tuple[int, int]                       # (hits, misses)

There is no real clock: every call is given a logical timestamp `now` (a
non-decreasing integer).

Semantics:
  - `put(key, value, now, ttl)` stores `value` with expiry time `now + ttl`. An entry
    is EXPIRED at time `t` when `t >= expiry` (expiry is exclusive).
  - If `key` is already present, `put` overwrites its value AND resets its expiry,
    and does NOT evict anything, even if the cache is full.
  - Inserting a NEW key when the cache already holds `capacity` live entries:
    first drop every entry that is expired at `now`; if the cache is still at
    `capacity`, evict the least-recently-used entry.
  - Recency is updated by `put` of that key and by a *successful* `get` of that key.
    A missing/expired `get` updates no recency.
  - `get` returns the stored value, or `None` if the key is absent or expired.
    An expired entry found by `get` is removed from the cache. `get` increments the
    hit counter on success and the miss counter otherwise.
  - `size(now)` returns the number of entries that are not expired at `now`.
    `size` must not affect recency and must not change the hit/miss counters.
  - `stats()` returns `(hits, misses)`. Both start at 0. `put` never changes them.
  - A stored value may legitimately be `None`; `get` returning `None` need not be
    distinguishable from a miss.

Example:
    c = TTLCache(2)
    c.put('a', 1, 0, 10)      # 'a' expires at 10
    c.put('b', 2, 0, 5)       # 'b' expires at 5
    c.get('a', 1)             # -> 1   (hit; 'a' is now most recent)
    c.put('c', 3, 6, 10)      # at t=6 'b' is expired -> dropped, no LRU eviction
    c.get('b', 6)             # -> None (miss)
    c.size(6)                 # -> 2
    c.stats()                 # -> (1, 1)

Reply with only a single ```python``` code block defining `TTLCache`.
"""

_R_TTL = '''class TTLCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = {}
        self.recency = []
        self.hits = 0
        self.misses = 0

    def _touch(self, key):
        if key in self.recency:
            self.recency.remove(key)
        self.recency.append(key)

    def _drop(self, key):
        self.entries.pop(key, None)
        if key in self.recency:
            self.recency.remove(key)

    def _purge(self, now):
        for key in [k for k, v in self.entries.items() if now >= v[1]]:
            self._drop(key)

    def put(self, key, value, now, ttl):
        if key in self.entries:
            self.entries[key] = (value, now + ttl)
            self._touch(key)
            return
        if len(self.entries) >= self.capacity:
            self._purge(now)
        if len(self.entries) >= self.capacity and self.recency:
            self._drop(self.recency[0])
        self.entries[key] = (value, now + ttl)
        self._touch(key)

    def get(self, key, now):
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        if now >= entry[1]:
            self._drop(key)
            self.misses += 1
            return None
        self.hits += 1
        self._touch(key)
        return entry[0]

    def size(self, now):
        return sum(1 for v in self.entries.values() if now < v[1])

    def stats(self):
        return (self.hits, self.misses)
'''

_T_TTL = """
def evaluate(ns):
    C = ns.get('TTLCache')

    def s_basic(C):
        c = C(2)
        c.put('a', 1, 0, 10)
        return c.get('a', 1)

    def s_expiry_exclusive(C):
        c = C(2)
        c.put('a', 1, 0, 5)
        return c.get('a', 4)

    def s_expiry_boundary(C):
        c = C(2)
        c.put('a', 1, 0, 5)
        return (c.get('a', 5), c.stats())

    def s_absent(C):
        c = C(2)
        return (c.get('zz', 0), c.stats())

    def s_lru_evict(C):
        c = C(2)
        c.put('a', 1, 0, 100)
        c.put('b', 2, 0, 100)
        c.get('a', 1)
        c.put('c', 3, 2, 100)
        return (c.get('a', 3), c.get('b', 3), c.get('c', 3))

    def s_overwrite_no_evict(C):
        c = C(2)
        c.put('a', 1, 0, 100)
        c.put('b', 2, 0, 100)
        c.put('a', 9, 1, 100)
        return (c.get('a', 2), c.get('b', 2), c.size(2))

    def s_overwrite_resets_ttl(C):
        c = C(2)
        c.put('a', 1, 0, 5)
        c.put('a', 2, 4, 5)
        return c.get('a', 6)

    def s_expired_preferred_over_lru(C):
        c = C(2)
        c.put('a', 1, 0, 100)
        c.put('b', 2, 0, 5)
        c.put('c', 3, 6, 100)
        return (c.get('a', 7), c.get('b', 7), c.get('c', 7))

    def s_size_counts_live(C):
        c = C(3)
        c.put('a', 1, 0, 3)
        c.put('b', 2, 0, 8)
        c.put('c', 3, 0, 20)
        return (c.size(0), c.size(3), c.size(8), c.size(20))

    def s_size_no_stats(C):
        c = C(2)
        c.put('a', 1, 0, 2)
        c.size(0)
        c.size(99)
        return c.stats()

    def s_stats_counting(C):
        c = C(2)
        c.put('a', 1, 0, 4)
        c.get('a', 1)
        c.get('a', 2)
        c.get('b', 2)
        c.get('a', 4)
        return c.stats()

    def s_miss_no_recency(C):
        c = C(2)
        c.put('a', 1, 0, 100)
        c.put('b', 2, 0, 100)
        c.get('zz', 1)
        c.put('c', 3, 1, 100)
        return (c.get('a', 2), c.get('b', 2))

    def s_capacity_one(C):
        c = C(1)
        c.put('a', 1, 0, 100)
        c.put('b', 2, 1, 100)
        return (c.get('a', 2), c.get('b', 2), c.size(2))

    def s_none_value(C):
        c = C(2)
        c.put('a', None, 0, 10)
        return (c.get('a', 1), c.stats())

    def s_expired_get_removes(C):
        c = C(2)
        c.put('a', 1, 0, 2)
        c.get('a', 5)
        c.put('b', 2, 5, 100)
        c.put('d', 4, 5, 100)
        return (c.size(5), c.get('b', 6), c.get('d', 6))

    def s_repeated_lru_cycle(C):
        c = C(2)
        c.put('a', 1, 0, 100)
        c.put('b', 2, 0, 100)
        c.get('b', 1)
        c.put('c', 3, 1, 100)
        c.get('c', 2)
        c.put('e', 5, 2, 100)
        return (c.get('a', 3), c.get('b', 3), c.get('c', 3), c.get('e', 3))

    def s_zero_ttl(C):
        c = C(2)
        c.put('a', 1, 3, 0)
        return (c.get('a', 3), c.size(3))

    scenarios = [
        (s_basic, 1),
        (s_expiry_exclusive, 1),
        (s_expiry_boundary, (None, (0, 1))),
        (s_absent, (None, (0, 1))),
        (s_lru_evict, (1, None, 3)),
        (s_overwrite_no_evict, (9, 2, 2)),
        (s_overwrite_resets_ttl, 2),
        (s_expired_preferred_over_lru, (1, None, 3)),
        (s_size_counts_live, (3, 2, 1, 0)),
        (s_size_no_stats, (0, 0)),
        (s_stats_counting, (2, 2)),
        (s_miss_no_recency, (None, 2)),
        (s_capacity_one, (None, 2, 1)),
        (s_none_value, (None, (1, 0))),
        (s_expired_get_removes, (2, 2, 4)),
        (s_repeated_lru_cycle, (None, None, 3, 5)),
        (s_zero_ttl, (None, 0)),
    ]
    return _grade_scenarios(C, scenarios)
"""


# ===========================================================================
# 4. data_structures — persistent versioned key/value store
# ===========================================================================

_P_VSTORE = """Implement a Python class with this exact interface:

    class VersionedStore:
        def __init__(self)
        def current(self) -> int
        def set(self, key: str, value) -> int
        def delete(self, key: str) -> int
        def get(self, key: str, version: int | None = None)
        def keys(self, version: int | None = None) -> list[str]
        def revert(self, version: int) -> int

The store is an immutable append-only history of snapshots. Version 0 always exists
and is empty. Every mutating call appends a brand-new version and returns its id.

Semantics:
  - `current()` returns the id of the newest version (0 right after construction).
  - `set(key, value)` appends a new version equal to the newest one plus
    `key -> value`, and returns the new version id.
  - `delete(key)` appends a new version equal to the newest one with `key` removed.
    It appends a version and returns the new id EVEN IF `key` was not present.
  - `get(key, version=None)` returns the value of `key` in that version, or `None` if
    the key is absent there. `version=None` means the newest version.
  - `keys(version=None)` returns the keys present in that version, sorted ascending.
  - `revert(version)` does NOT truncate history: it appends a NEW version whose
    contents are a copy of `version`, and returns the new id.
  - Older versions must never be mutated by later calls.
  - Any `version` argument that is not an `int`, is negative, or exceeds
    `current()` must raise `ValueError`. `bool` is not an acceptable version type
    and must also raise `ValueError`.

Example:
    s = VersionedStore()
    s.current()          # -> 0
    v1 = s.set('a', 1)   # -> 1
    v2 = s.set('b', 2)   # -> 2
    s.delete('a')        # -> 3
    s.keys()             # -> ['b']
    s.keys(v2)           # -> ['a', 'b']
    s.get('a', v1)       # -> 1
    s.get('a')           # -> None
    v4 = s.revert(v2)    # -> 4
    s.keys()             # -> ['a', 'b']

Reply with only a single ```python``` code block defining `VersionedStore`.
"""

_R_VSTORE = '''class VersionedStore:
    def __init__(self):
        self.snapshots = [{}]

    def _resolve(self, version):
        if version is None:
            return len(self.snapshots) - 1
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError('version must be an int')
        if version < 0 or version >= len(self.snapshots):
            raise ValueError('version out of range')
        return version

    def current(self):
        return len(self.snapshots) - 1

    def set(self, key, value):
        snap = dict(self.snapshots[-1])
        snap[key] = value
        self.snapshots.append(snap)
        return len(self.snapshots) - 1

    def delete(self, key):
        snap = dict(self.snapshots[-1])
        snap.pop(key, None)
        self.snapshots.append(snap)
        return len(self.snapshots) - 1

    def get(self, key, version=None):
        idx = self._resolve(version)
        return self.snapshots[idx].get(key)

    def keys(self, version=None):
        idx = self._resolve(version)
        return sorted(self.snapshots[idx])

    def revert(self, version):
        idx = self._resolve(version)
        self.snapshots.append(dict(self.snapshots[idx]))
        return len(self.snapshots) - 1
'''

_T_VSTORE = """
def evaluate(ns):
    C = ns.get('VersionedStore')

    def s_initial(C):
        s = C()
        return (s.current(), s.keys(), s.get('a'))

    def s_set_ids(C):
        s = C()
        return (s.set('a', 1), s.set('b', 2), s.set('a', 3), s.current())

    def s_get_latest(C):
        s = C()
        s.set('a', 1)
        s.set('a', 2)
        return s.get('a')

    def s_get_old(C):
        s = C()
        v1 = s.set('a', 1)
        s.set('a', 2)
        return s.get('a', v1)

    def s_delete_appends(C):
        s = C()
        v1 = s.set('a', 1)
        v2 = s.delete('a')
        return (v1, v2, s.get('a'), s.get('a', v1))

    def s_delete_missing_still_appends(C):
        s = C()
        v1 = s.delete('ghost')
        return (v1, s.current(), s.keys())

    def s_keys_sorted(C):
        s = C()
        s.set('zebra', 1)
        s.set('apple', 2)
        s.set('mango', 3)
        return s.keys()

    def s_keys_at_version(C):
        s = C()
        s.set('a', 1)
        v2 = s.set('b', 2)
        s.delete('a')
        return (s.keys(), s.keys(v2))

    def s_history_immutable(C):
        s = C()
        v1 = s.set('a', 1)
        for i in range(5):
            s.set('k' + str(i), i)
        s.delete('a')
        return (s.keys(v1), s.get('a', v1))

    def s_revert_appends(C):
        s = C()
        s.set('a', 1)
        v2 = s.set('b', 2)
        s.delete('a')
        s.delete('b')
        v5 = s.revert(v2)
        return (v5, s.current(), s.keys())

    def s_revert_zero(C):
        s = C()
        s.set('a', 1)
        s.set('b', 2)
        v3 = s.revert(0)
        return (v3, s.keys(), s.keys(2))

    def s_revert_then_mutate(C):
        s = C()
        v1 = s.set('a', 1)
        s.set('b', 2)
        s.revert(v1)
        s.set('c', 3)
        return (s.keys(), s.current())

    def s_bad_version_negative(C):
        s = C()
        try:
            s.get('a', -1)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_bad_version_too_big(C):
        s = C()
        s.set('a', 1)
        try:
            s.keys(2)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_bad_version_type(C):
        s = C()
        try:
            s.get('a', '0')
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_bad_version_bool(C):
        s = C()
        s.set('a', 1)
        try:
            s.keys(True)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_bad_revert(C):
        s = C()
        try:
            s.revert(7)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_none_value_stored(C):
        s = C()
        s.set('a', None)
        return (s.keys(), s.get('a'))

    scenarios = [
        (s_initial, (0, [], None)),
        (s_set_ids, (1, 2, 3, 3)),
        (s_get_latest, 2),
        (s_get_old, 1),
        (s_delete_appends, (1, 2, None, 1)),
        (s_delete_missing_still_appends, (1, 1, [])),
        (s_keys_sorted, ['apple', 'mango', 'zebra']),
        (s_keys_at_version, (['b'], ['a', 'b'])),
        (s_history_immutable, (['a'], 1)),
        (s_revert_appends, (5, 5, ['a', 'b'])),
        (s_revert_zero, (3, [], ['a', 'b'])),
        (s_revert_then_mutate, (['a', 'c'], 4)),
        (s_bad_version_negative, 'raised'),
        (s_bad_version_too_big, 'raised'),
        (s_bad_version_type, 'raised'),
        (s_bad_version_bool, 'raised'),
        (s_bad_revert, 'raised'),
        (s_none_value_stored, (['a'], None)),
    ]
    return _grade_scenarios(C, scenarios)
"""


# ===========================================================================
# 5. data_structures — streaming sliding-window median
# ===========================================================================

_P_MEDIAN = """Implement a Python class with this exact interface:

    class MedianWindow:
        def __init__(self, size: int)
        def push(self, x: int | float) -> float | None
        def median(self) -> float | None
        def count(self) -> int
        def extent(self) -> tuple | None

It maintains a sliding window over the most recent `size` pushed values.

Semantics:
  - `__init__` raises `ValueError` if `size` is not a positive integer
    (`size <= 0` must raise; `bool` is not acceptable and must raise too).
  - `push(x)` appends `x`; if the window then exceeds `size`, the OLDEST value is
    dropped. `push` returns the median after the update.
  - `median()` returns the median of the values currently in the window as a `float`:
    the middle element when the count is odd, otherwise the arithmetic mean of the two
    middle elements. It returns `None` when the window is empty.
  - Before the window is full, the median is over all values pushed so far.
  - `count()` returns how many values are currently in the window.
  - `extent()` returns `(minimum, maximum)` of the current window as a 2-tuple of
    floats, or `None` when the window is empty.
  - Duplicate values must be handled correctly: dropping the oldest value must remove
    exactly one occurrence, not every equal value.
  - Values may be negative or non-integer.

Example:
    w = MedianWindow(3)
    w.push(5)     # -> 5.0        window = [5]
    w.push(1)     # -> 3.0        window = [5, 1]
    w.push(5)     # -> 5.0        window = [5, 1, 5]
    w.push(2)     # -> 2.0        window = [1, 5, 2]
    w.count()     # -> 3
    w.extent()    # -> (1.0, 5.0)

Reply with only a single ```python``` code block defining `MedianWindow`.
"""

_R_MEDIAN = '''import bisect


class MedianWindow:
    def __init__(self, size):
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError('size must be a positive int')
        self.size = size
        self.window = []
        self.ordered = []

    def push(self, x):
        self.window.append(x)
        bisect.insort(self.ordered, x)
        if len(self.window) > self.size:
            stale = self.window.pop(0)
            self.ordered.pop(bisect.bisect_left(self.ordered, stale))
        return self.median()

    def median(self):
        n = len(self.ordered)
        if n == 0:
            return None
        half = n // 2
        if n % 2 == 1:
            return float(self.ordered[half])
        return (self.ordered[half - 1] + self.ordered[half]) / 2.0

    def count(self):
        return len(self.window)

    def extent(self):
        if not self.ordered:
            return None
        return (float(self.ordered[0]), float(self.ordered[-1]))
'''

_T_MEDIAN = """
def evaluate(ns):
    C = ns.get('MedianWindow')

    def s_empty(C):
        w = C(3)
        return (w.median(), w.count(), w.extent())

    def s_single(C):
        w = C(3)
        return (w.push(5), w.count())

    def s_two_mean(C):
        w = C(3)
        w.push(5)
        return w.push(1)

    def s_fill_odd(C):
        w = C(3)
        w.push(5)
        w.push(1)
        return w.push(5)

    def s_slide(C):
        w = C(3)
        for v in [5, 1, 5, 2]:
            last = w.push(v)
        return (last, w.count(), w.extent())

    def s_duplicates_drop_one(C):
        w = C(2)
        w.push(4)
        w.push(4)
        return (w.push(9), w.extent(), w.count())

    def s_all_equal(C):
        w = C(4)
        for _ in range(6):
            last = w.push(7)
        return (last, w.extent())

    def s_negatives(C):
        w = C(4)
        for v in [-5, -1, -9, -3]:
            last = w.push(v)
        return (last, w.extent())

    def s_floats(C):
        w = C(3)
        w.push(1.5)
        w.push(2.5)
        return w.push(0.5)

    def s_size_one(C):
        w = C(1)
        w.push(3)
        return (w.push(8), w.count(), w.extent())

    def s_long_stream(C):
        w = C(5)
        for v in [10, 2, 38, 3, 9, 21, 7, 1, 100, 4]:
            last = w.push(v)
        return (last, w.count(), w.extent())

    def s_even_window_mean(C):
        w = C(4)
        for v in [1, 2, 3, 4]:
            last = w.push(v)
        return last

    def s_median_idempotent(C):
        w = C(3)
        w.push(2)
        w.push(8)
        return (w.median(), w.median(), w.count())

    def s_bad_size_zero(C):
        try:
            C(0)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_bad_size_negative(C):
        try:
            C(-4)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_bad_size_bool(C):
        try:
            C(True)
        except ValueError:
            return 'raised'
        return 'no-raise'

    def s_window_order_matters(C):
        w = C(3)
        for v in [100, 1, 1, 1]:
            last = w.push(v)
        return (last, w.extent())

    scenarios = [
        (s_empty, (None, 0, None)),
        (s_single, (5.0, 1)),
        (s_two_mean, 3.0),
        (s_fill_odd, 5.0),
        (s_slide, (2.0, 3, (1.0, 5.0))),
        (s_duplicates_drop_one, (6.5, (4.0, 9.0), 2)),
        (s_all_equal, (7.0, (7.0, 7.0))),
        (s_negatives, (-4.0, (-9.0, -1.0))),
        (s_floats, 1.5),
        (s_size_one, (8.0, 1, (8.0, 8.0))),
        (s_long_stream, (7.0, 5, (1.0, 100.0))),
        (s_even_window_mean, 2.5),
        (s_median_idempotent, (5.0, 5.0, 2)),
        (s_bad_size_zero, 'raised'),
        (s_bad_size_negative, 'raised'),
        (s_bad_size_bool, 'raised'),
        (s_window_order_matters, (1.0, (1.0, 1.0))),
    ]
    return _grade_scenarios(C, scenarios)
"""


# ===========================================================================
# 6. debugging — repair a broken free-slot calculator
# ===========================================================================

_P_FREE = """The function below is supposed to compute free time slots, but it is wrong in
several different ways. Rewrite it correctly.

Required signature:

    free_slots(busy_a: list[tuple[int, int]],
               busy_b: list[tuple[int, int]],
               window: tuple[int, int]) -> list[tuple[int, int]]

`busy_a` and `busy_b` are each a list of half-open busy intervals `(start, end)` for
one person. `window = (window_start, window_end)` is the half-open period we care
about. Return the half-open intervals inside `window` during which BOTH people are
free, as a list of `(start, end)` tuples sorted ascending, with no empty and no
adjacent/overlapping intervals in the output.

Rules and edge cases:
  - Input intervals are NOT sorted and may overlap each other, touch exactly, nest,
    repeat, be empty (`end <= start`), or fall entirely outside `window`.
  - Clip every busy interval to `window` before using it; drop anything that becomes
    empty after clipping.
  - Two busy intervals that merely touch (e.g. `(1, 4)` and `(4, 7)`) form one
    contiguous busy block, so no zero-length free slot may appear between them.
  - If `window_end <= window_start`, return `[]`.
  - If neither person is ever busy inside the window, return `[(window_start, window_end)]`.
  - Times may be negative.

Here is the buggy implementation (fix the logic; do not merely reformat it):

    def free_slots(busy_a, busy_b, window):
        lo, hi = window
        acc = []
        for pair in busy_a + busy_b:
            x = max(pair[0], lo)
            y = min(pair[1], hi)
            if y >= x:
                acc.append((x, y))
        res = []
        mark = lo
        for x, y in acc:
            if x > mark:
                res.append((mark, x))
            mark = y
        return res

Examples:
    free_slots([(2, 4)], [(6, 8)], (0, 10)) == [(0, 2), (4, 6), (8, 10)]
    free_slots([], [], (3, 5)) == [(3, 5)]
    free_slots([(0, 10)], [], (0, 10)) == []
    free_slots([(4, 7), (1, 4)], [], (0, 8)) == [(0, 1), (7, 8)]

Reply with only a single ```python``` code block defining `free_slots`.
"""

_R_FREE = '''def free_slots(busy_a, busy_b, window):
    win_start, win_end = window
    if win_end <= win_start:
        return []
    spans = []
    for start, end in list(busy_a) + list(busy_b):
        clipped_start = start if start > win_start else win_start
        clipped_end = end if end < win_end else win_end
        if clipped_end > clipped_start:
            spans.append((clipped_start, clipped_end))
    spans.sort()
    blocks = []
    for start, end in spans:
        if blocks and start <= blocks[-1][1]:
            if end > blocks[-1][1]:
                blocks[-1] = (blocks[-1][0], end)
        else:
            blocks.append((start, end))
    gaps = []
    cursor = win_start
    for start, end in blocks:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = end
    if win_end > cursor:
        gaps.append((cursor, win_end))
    return gaps
'''

_T_FREE = """
def evaluate(ns):
    fn = ns.get('free_slots')
    cases = [
        (([(2, 4)], [(6, 8)], (0, 10)), [(0, 2), (4, 6), (8, 10)]),
        (([], [], (3, 5)), [(3, 5)]),
        (([(0, 10)], [], (0, 10)), []),
        (([(4, 7), (1, 4)], [], (0, 8)), [(0, 1), (7, 8)]),
        (([(1, 4)], [(4, 7)], (0, 8)), [(0, 1), (7, 8)]),
        (([(5, 9), (1, 3)], [(2, 6)], (0, 10)), [(0, 1), (9, 10)]),
        (([(3, 3), (5, 2)], [], (0, 6)), [(0, 6)]),
        (([(-5, -2)], [(-1, 0)], (-6, 1)), [(-6, -5), (-2, -1), (0, 1)]),
        (([(100, 200)], [], (0, 10)), [(0, 10)]),
        (([(-50, -10)], [], (0, 10)), [(0, 10)]),
        (([(-5, 3)], [(8, 20)], (0, 10)), [(3, 8)]),
        (([], [], (5, 5)), []),
        (([], [], (7, 2)), []),
        (([(2, 5), (2, 5), (2, 5)], [(2, 5)], (0, 7)), [(0, 2), (5, 7)]),
        (([(1, 9)], [(3, 5)], (0, 10)), [(0, 1), (9, 10)]),
        (([(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)], [], (0, 10)), []),
        (([(1, 2), (3, 4), (5, 6)], [(2, 3), (4, 5)], (0, 7)), [(0, 1), (6, 7)]),
        (([(0, 1)], [], (0, 1)), []),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 7. debugging — repair a broken fixed-point amount formatter
# ===========================================================================

_P_AMOUNT = """The function below is supposed to render a scaled integer amount as a
human-readable decimal string, but it is wrong in several different ways. Rewrite it
correctly.

Required signature:

    format_amount(units: int, places: int = 2) -> str

`units` is a signed integer holding an amount scaled by `10 ** places` (for example
with `places=2`, `units=-12345` means -123.45). Return the amount as a string:

  - exactly `places` digits after the decimal point, zero-padded on the LEFT of the
    fractional part (so `places=2, units=5` -> `"0.05"`, not `"0.5"`);
  - when `places == 0`, emit no decimal point at all;
  - the integer part grouped into blocks of three digits separated by `","`,
    counting from the decimal point (so `1234567` units at `places=2` is
    `"12,345.67"`);
  - a single leading `"-"` for negative amounts and nothing for non-negative ones.
    The minus sign goes before the whole number, and grouping must be computed from
    the magnitude (so `-1234567` at `places=2` is `"-12,345.67"`);
  - an integer part of zero renders as `"0"` (e.g. `places=2, units=-5` -> `"-0.05"`).

Raise `ValueError` if `places` is negative or greater than 4.

Here is the buggy implementation (fix the logic; do not merely reformat it):

    def format_amount(units, places=2):
        sign = '-' if units < 0 else ''
        head = units // (10 ** places)
        tail = units % (10 ** places)
        buf = str(head)
        chunks = []
        while len(buf) > 3:
            chunks.append(buf[-3:])
            buf = buf[:-4]
        chunks.append(buf)
        body = ','.join(chunks)
        return sign + body + '.' + str(tail)

Examples:
    format_amount(1234567) == '12,345.67'
    format_amount(-1234567) == '-12,345.67'
    format_amount(5) == '0.05'
    format_amount(-5) == '-0.05'
    format_amount(0) == '0.00'
    format_amount(1234567, 0) == '1,234,567'
    format_amount(-1, 4) == '-0.0001'

Reply with only a single ```python``` code block defining `format_amount`.
"""

_R_AMOUNT = '''def format_amount(units, places=2):
    if places < 0 or places > 4:
        raise ValueError('places must be between 0 and 4')
    negative = units < 0
    magnitude = -units if negative else units
    scale = 10 ** places
    whole = magnitude // scale
    frac = magnitude % scale
    digits = str(whole)
    blocks = []
    while len(digits) > 3:
        blocks.append(digits[len(digits) - 3:])
        digits = digits[:len(digits) - 3]
    blocks.append(digits)
    blocks.reverse()
    text = ','.join(blocks)
    if places > 0:
        tail = str(frac)
        while len(tail) < places:
            tail = '0' + tail
        text = text + '.' + tail
    if negative:
        return '-' + text
    return text
'''

_T_AMOUNT = """
def evaluate(ns):
    fn = ns.get('format_amount')
    cases = [
        ((1234567,), '12,345.67'),
        ((-1234567,), '-12,345.67'),
        ((5,), '0.05'),
        ((-5,), '-0.05'),
        ((0,), '0.00'),
        ((99,), '0.99'),
        ((100,), '1.00'),
        ((-100,), '-1.00'),
        ((100000,), '1,000.00'),
        ((99999,), '999.99'),
        ((100000000,), '1,000,000.00'),
        ((-100000000,), '-1,000,000.00'),
        ((1234567, 0), '1,234,567'),
        ((-7, 0), '-7'),
        ((0, 0), '0'),
        ((-1, 4), '-0.0001'),
        ((123456789, 4), '12,345.6789'),
        ((7, 1), '0.7'),
        ((-70, 1), '-7.0'),
        ((1, 5), Raises(ValueError)),
        ((1, -1), Raises(ValueError)),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 8. parsing — quoted delimiter-separated record parser
# ===========================================================================

_P_CSV = r'''Implement a Python function with this exact signature:

    parse_rows(text: str, sep: str = ',', quote: str = '"') -> list[list[str]]

Parse `text` into rows of string fields using this dialect:

  - Rows are separated by the newline character "\n". Fields within a row are
    separated by the single character `sep`.
  - A field is QUOTED when the very first character of the field is `quote`.
    Inside a quoted field: `sep` and "\n" are literal data, and two consecutive
    `quote` characters mean one literal `quote`. A single `quote` ends the quoted
    section; any characters after it, up to the next `sep` or "\n", are appended to
    the same field literally.
  - A `quote` character that is NOT at the start of a field is literal data.
  - If a quoted field is never closed, everything to the end of `text` belongs to it.
  - If `text` ends with exactly one trailing "\n", that newline just terminates the
    final row and does NOT create an extra empty row. (A "\r" immediately before it
    is also removed.)
  - A "\r" immediately preceding a row-terminating "\n" is discarded, but a "\r"
    anywhere else is literal data.
  - `parse_rows('')` returns `[]`. Note that `parse_rows('\n')` returns `[['']]`
    (one row with one empty field) and `parse_rows('\n\n')` returns `[[''], ['']]`.
  - Fields are never stripped of surrounding spaces.

Examples:
    parse_rows('a,b\nc,d') == [['a', 'b'], ['c', 'd']]
    parse_rows('a,"b,c",d') == [['a', 'b,c', 'd']]
    parse_rows('"he said ""hi"""') == [['he said "hi"']]
    parse_rows('"line1\nline2",x') == [['line1\nline2', 'x']]
    parse_rows('a;b', ';') == [['a', 'b']]
    parse_rows('a,b\r\nc,d\r\n') == [['a', 'b'], ['c', 'd']]
    parse_rows('a"b,c') == [['a"b', 'c']]

Reply with only a single ```python``` code block defining `parse_rows`.
'''

_R_CSV = r'''def parse_rows(text, sep=',', quote='"'):
    if text == '':
        return []
    if text.endswith('\n'):
        text = text[:-1]
        if text.endswith('\r'):
            text = text[:-1]
    rows = []
    row = []
    field = []
    quoted = False
    idx = 0
    total = len(text)
    while idx < total:
        ch = text[idx]
        if quoted:
            if ch == quote:
                if idx + 1 < total and text[idx + 1] == quote:
                    field.append(quote)
                    idx += 2
                    continue
                quoted = False
                idx += 1
                continue
            field.append(ch)
            idx += 1
            continue
        if ch == quote and not field:
            quoted = True
            idx += 1
            continue
        if ch == sep:
            row.append(''.join(field))
            field = []
            idx += 1
            continue
        if ch == '\n':
            if field and field[-1] == '\r':
                field.pop()
            row.append(''.join(field))
            rows.append(row)
            row = []
            field = []
            idx += 1
            continue
        field.append(ch)
        idx += 1
    row.append(''.join(field))
    rows.append(row)
    return rows
'''

_T_CSV = r'''
def evaluate(ns):
    fn = ns.get('parse_rows')
    cases = [
        (('',), []),
        (('a',), [['a']]),
        (('a,b\nc,d',), [['a', 'b'], ['c', 'd']]),
        (('a,b\nc,d\n',), [['a', 'b'], ['c', 'd']]),
        (('\n',), [['']]),
        (('\n\n',), [[''], ['']]),
        ((',',), [['', '']]),
        (('a,,b',), [['a', '', 'b']]),
        (('a,"b,c",d',), [['a', 'b,c', 'd']]),
        (('"he said ""hi"""',), [['he said "hi"']]),
        (('"line1\nline2",x',), [['line1\nline2', 'x']]),
        (('a;b', ';'), [['a', 'b']]),
        (('a,b\r\nc,d\r\n',), [['a', 'b'], ['c', 'd']]),
        (('a\rb,c',), [['a\rb', 'c']]),
        (('a"b,c',), [['a"b', 'c']]),
        (('"unterminated,still here\nmore',), [['unterminated,still here\nmore']]),
        (('"ab"cd,e',), [['abcd', 'e']]),
        (('  x  ,  y  ',), [['  x  ', '  y  ']]),
        (('"",a',), [['', 'a']]),
        (('"a""""b"',), [['a""b']]),
        (('p,q\n\nr,s',), [['p', 'q'], [''], ['r', 's']]),
        (('x|"y|z"', '|'), [['x', 'y|z']]),
    ]
    return _grade(fn, cases)
'''


# ===========================================================================
# 9. parsing — integer expression evaluator with C-style division
# ===========================================================================

_P_EXPR = """Implement a Python function with this exact signature:

    evaluate_expr(expr: str) -> int

Evaluate an integer arithmetic expression and return its integer value.

Grammar and semantics:
  - Non-negative decimal integer literals (one or more digits, leading zeros allowed).
  - Binary operators `+`, `-`, `*`, `/`, `%`, all left-associative.
    `*`, `/`, `%` bind tighter than `+`, `-`.
  - Unary `-` (which may be repeated, e.g. `--5`) binds tighter than `*`.
  - Parentheses `(` `)`.
  - All whitespace is insignificant and may appear anywhere.
  - `/` and `%` use C/truncation semantics, NOT Python's floor semantics:
    `/` truncates toward zero, and the sign of `%` follows the LEFT operand.
    So `-7 / 2 == -3` (not -4) and `-7 % 2 == -1` (not 1), while `7 % -2 == 1`.
  - Raise `ZeroDivisionError` if the right operand of `/` or `%` is zero.
  - Raise `ValueError` for any malformed expression: an empty or whitespace-only
    string, unbalanced parentheses, an empty pair of parentheses, a missing operand,
    a dangling or doubled binary operator, or any character that is not a digit, an
    operator, a parenthesis, or whitespace. Leftover unconsumed input is also malformed.

Examples:
    evaluate_expr('1 + 2 * 3') == 7
    evaluate_expr('(1 + 2) * 3') == 9
    evaluate_expr('-7 / 2') == -3
    evaluate_expr('-7 % 2') == -1
    evaluate_expr('7 % -2') == 1
    evaluate_expr('--5') == 5
    evaluate_expr('2 * -3 + 10') == 4
    evaluate_expr('8 / 3') == 2

Reply with only a single ```python``` code block defining `evaluate_expr`.
"""

_R_EXPR = '''def evaluate_expr(expr):
    text = ''.join(expr.split())
    if text == '':
        raise ValueError('empty expression')
    for ch in text:
        if not (ch.isdigit() or ch in '+-*/%()'):
            raise ValueError('bad character')
    at = [0]

    def peek():
        return text[at[0]] if at[0] < len(text) else ''

    def atom():
        ch = peek()
        if ch == '(':
            at[0] += 1
            val = sum_level()
            if peek() != ')':
                raise ValueError('expected close paren')
            at[0] += 1
            return val
        if not ch.isdigit():
            raise ValueError('expected operand')
        begin = at[0]
        while peek().isdigit():
            at[0] += 1
        return int(text[begin:at[0]])

    def unary():
        if peek() == '-':
            at[0] += 1
            return -unary()
        return atom()

    def prod_level():
        val = unary()
        while peek() in ('*', '/', '%'):
            op = peek()
            at[0] += 1
            rhs = unary()
            if op == '*':
                val = val * rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError('division by zero')
                mag = abs(val) // abs(rhs) if op == '/' else abs(val) % abs(rhs)
                val = mag if (val >= 0) == (op != '/' or rhs >= 0) else -mag
        return val

    def sum_level():
        val = prod_level()
        while peek() in ('+', '-'):
            op = peek()
            at[0] += 1
            rhs = prod_level()
            val = val + rhs if op == '+' else val - rhs
        return val

    result = sum_level()
    if at[0] != len(text):
        raise ValueError('unexpected trailing input')
    return result
'''

_T_EXPR = """
def evaluate(ns):
    fn = ns.get('evaluate_expr')
    cases = [
        (('1 + 2 * 3',), 7),
        (('(1 + 2) * 3',), 9),
        (('42',), 42),
        (('007',), 7),
        (('  12  ',), 12),
        (('1+2+3+4+5',), 15),
        (('100 - 20 - 5',), 75),
        (('2 * 3 * 4',), 24),
        (('-7 / 2',), -3),
        (('7 / -2',), -3),
        (('-7 / -2',), 3),
        (('-7 % 2',), -1),
        (('7 % -2',), 1),
        (('-7 % -2',), -1),
        (('8 / 3',), 2),
        (('--5',), 5),
        (('---5',), -5),
        (('2 * -3 + 10',), 4),
        (('-(3 + 4) * 2',), -14),
        (('((((7))))',), 7),
        (('10 / 3 * 3',), 9),
        (('20 % 7 % 3',), 0),
        (('1 / 0',), Raises(ZeroDivisionError)),
        (('5 % 0',), Raises(ZeroDivisionError)),
        (('',), Raises(ValueError)),
        (('   ',), Raises(ValueError)),
        (('1 +',), Raises(ValueError)),
        (('(1 + 2',), Raises(ValueError)),
        (('1 + 2)',), Raises(ValueError)),
        (('()',), Raises(ValueError)),
        (('1 + + 2',), Raises(ValueError)),
        (('3 & 4',), Raises(ValueError)),
        (('*5',), Raises(ValueError)),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 10. parsing — layered config with inheritance and interpolation
# ===========================================================================

_P_CONF = r"""Implement a Python function with this exact signature:

    resolve_config(text: str) -> dict

Parse a small layered configuration format and return
`{section_name: {key: value}}` with every value fully resolved. All section names and
keys are lowercased; values keep their original case.

Line rules (process lines in order; strip leading/trailing whitespace from each line
first):
  - A blank line is ignored.
  - A line whose first character is "#" or ";" is a comment and ignored.
  - `[name]` opens the section `name` (lowercased, stripped). Re-opening an existing
    section continues it rather than clearing it.
  - `[child : parent]` opens section `child` pre-populated with a COPY of `parent`'s
    keys as they stand at that moment. If `parent` has not been opened yet, raise
    `ValueError`. Later changes to `parent` must NOT affect `child`.
  - Any other line must be `key = value`. Split on the FIRST "=" only; the key is
    stripped and lowercased, the value is stripped (a value may therefore contain
    "=", "#" and ";" characters). Assigning an existing key overwrites it.
  - A `key = value` line appearing before any section header raises `ValueError`.
  - A non-empty, non-comment line that is neither a header nor contains "="
    raises `ValueError`.

Interpolation (applied after the whole text is parsed, independently per section):
  - A value may contain references of the form `${key}`. The referenced key is
    stripped and lowercased and must exist IN THE SAME SECTION, otherwise raise
    `ValueError`.
  - A referenced value may itself contain references, so resolution is recursive and
    a chain of references of any length must resolve fully.
  - A reference cycle, whether direct (`a = ${a}`) or indirect
    (`a = ${b}`, `b = ${a}`), must raise `ValueError`.
  - A `${...}` reference inside a value is the ONLY interpolation syntax; a bare `$`
    or an unmatched `{` is ordinary text.

Examples:
    resolve_config('[a]\nx = 1\ny = ${x}0') == {'a': {'x': '1', 'y': '10'}}
    resolve_config('[base]\nhost = h\n[dev : base]\nport = 1') ==
        {'base': {'host': 'h'}, 'dev': {'host': 'h', 'port': '1'}}
    resolve_config('[s]\na = ${b}\nb = ${a}')  -> raises ValueError
    resolve_config('[s]\nurl = http://x?q=1#frag') == {'s': {'url': 'http://x?q=1#frag'}}

Reply with only a single ```python``` code block defining `resolve_config`.
"""

_R_CONF = r'''import re


def resolve_config(text):
    sections = {}
    active = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in '#;':
            continue
        if line.startswith('[') and line.endswith(']'):
            inner = line[1:-1]
            if ':' in inner:
                child, parent = inner.split(':', 1)
                child = child.strip().lower()
                parent = parent.strip().lower()
                if parent not in sections:
                    raise ValueError('unknown parent section')
                sections[child] = dict(sections[parent])
                active = child
            else:
                active = inner.strip().lower()
                if active not in sections:
                    sections[active] = {}
            continue
        if active is None:
            raise ValueError('assignment outside of any section')
        if '=' not in line:
            raise ValueError('malformed line')
        key, value = line.split('=', 1)
        sections[active][key.strip().lower()] = value.strip()
    pattern = re.compile(r'\$\{([^{}]*)\}')
    out = {}
    for name, table in sections.items():
        cache = {}

        def expand(key, trail):
            if key in cache:
                return cache[key]
            if key in trail:
                raise ValueError('reference cycle')
            if key not in table:
                raise ValueError('unknown reference')
            deeper = trail | {key}

            def swap(match, _t=deeper):
                return expand(match.group(1).strip().lower(), _t)

            value = pattern.sub(swap, table[key])
            cache[key] = value
            return value

        out[name] = dict((key, expand(key, frozenset())) for key in table)
    return out
'''

_T_CONF = r"""
def evaluate(ns):
    fn = ns.get('resolve_config')
    cases = [
        (('',), {}),
        (('[a]',), {'a': {}}),
        (('[a]\nx = 1',), {'a': {'x': '1'}}),
        (('[A]\n X  =  1 ',), {'a': {'x': '1'}}),
        (('# note\n; note\n\n[a]\nx = 1',), {'a': {'x': '1'}}),
        (('[a]\nx = 1\ny = ${x}0',), {'a': {'x': '1', 'y': '10'}}),
        (('[a]\ny = ${ X }!\nx = hi',), {'a': {'y': 'hi!', 'x': 'hi'}}),
        (('[a]\na = 1\nb = ${a}2\nc = ${b}3',), {'a': {'a': '1', 'b': '12', 'c': '123'}}),
        (('[base]\nhost = h\n[dev : base]\nport = 1',),
         {'base': {'host': 'h'}, 'dev': {'host': 'h', 'port': '1'}}),
        (('[base]\nhost = h\n[dev:base]\nhost = j',),
         {'base': {'host': 'h'}, 'dev': {'host': 'j'}}),
        (('[base]\nh = 1\n[dev : base]\nx = 2\n[base]\nh = 9',),
         {'base': {'h': '9'}, 'dev': {'h': '1', 'x': '2'}}),
        (('[a]\nx = 1\n[a]\ny = 2',), {'a': {'x': '1', 'y': '2'}}),
        (('[a]\nx = 1\nx = 2',), {'a': {'x': '2'}}),
        (('[s]\nurl = http://x?q=1#frag',), {'s': {'url': 'http://x?q=1#frag'}}),
        (('[s]\nk = a=b=c',), {'s': {'k': 'a=b=c'}}),
        (('[s]\nk =',), {'s': {'k': ''}}),
        (('[s]\nk = ${a}-${b}\na = 1\nb = 2',), {'s': {'k': '1-2', 'a': '1', 'b': '2'}}),
        (('[s]\na = ${b}\nb = ${a}',), Raises(ValueError)),
        (('[s]\na = ${a}',), Raises(ValueError)),
        (('[s]\na = ${nope}',), Raises(ValueError)),
        (('[dev : ghost]\nx = 1',), Raises(ValueError)),
        (('x = 1',), Raises(ValueError)),
        (('[s]\njust-a-word',), Raises(ValueError)),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 11. graph_dp — weighted grid shortest path with teleport pads
# ===========================================================================

_P_PORTAL = """Implement a Python function with this exact signature:

    min_travel_cost(grid: list[str], portal_cost: int) -> int

`grid` is a rectangular list of equal-length strings. Characters:
  - `'.'`  open cell
  - `'#'`  wall (never enterable)
  - `'S'`  the unique start cell
  - `'E'`  the unique goal cell
  - `'0'`-`'9'`  a teleport pad, enterable like `'.'`, labelled by that digit

Moves from the cell you are standing on:
  - Step to one of the 4 orthogonally adjacent cells (up/down/left/right) that is
    inside the grid and is not a wall. Each step costs 1.
  - If you are standing ON a teleport pad with digit `d`, you may jump to ANY other
    pad cell whose digit is also `d`, at a cost of `portal_cost`. Teleporting is
    optional and may be used any number of times. There may be one, two, or many
    pads sharing a digit, and different digits are unrelated.

Return the minimum total cost of a path from `S` to `E` (starting cost 0), or `-1` if
the goal is unreachable.

Rules and edge cases:
  - Diagonal moves are not allowed, and you may not leave the grid.
  - `portal_cost` is a non-negative integer and may be 0, or large enough that
    walking is cheaper than teleporting; you must take the cheaper option.
  - A digit that appears only once provides no teleport destination.
  - If `S` and `E` are the same cell, the answer is 0.
  - `grid` is never empty.

Examples:
    min_travel_cost(['S.E'], 5) == 2
    min_travel_cost(['S#E'], 5) == -1
    min_travel_cost(['S1#', '###', '#1E'], 3) == 5
    min_travel_cost(['S1#', '###', '#1E'], 100) == -1
    min_travel_cost(['S..', '...', '..E'], 1) == 4

Reply with only a single ```python``` code block defining `min_travel_cost`.
"""

_R_PORTAL = '''import heapq


def min_travel_cost(grid, portal_cost):
    rows = len(grid)
    cols = len(grid[0])
    pads = {}
    start = None
    goal = None
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if ch == 'S':
                start = (r, c)
            elif ch == 'E':
                goal = (r, c)
            elif ch.isdigit():
                pads.setdefault(ch, []).append((r, c))
    if start is None or goal is None:
        return -1
    huge = float('inf')
    dist = {start: 0}
    queue = [(dist[start], start)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost > dist.get(node, huge):
            continue
        if node == goal:
            return cost
        r, c = node
        moves = []
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != '#':
                moves.append((1, (nr, nc)))
        label = grid[r][c]
        if label.isdigit():
            for spot in pads.get(label, []):
                if spot != node:
                    moves.append((portal_cost, spot))
        for weight, nxt in moves:
            alt = cost + weight
            if alt < dist.get(nxt, huge):
                dist[nxt] = alt
                heapq.heappush(queue, (alt, nxt))
    return -1
'''

_T_PORTAL = """
def evaluate(ns):
    fn = ns.get('min_travel_cost')
    cases = [
        ((['SE'], 5), 1),
        ((['S.E'], 5), 2),
        ((['S#E'], 5), -1),
        ((['S'], 5), -1),
        ((['S..', '...', '..E'], 1), 4),
        ((['S1#', '###', '#1E'], 3), 5),
        ((['S1#', '###', '#1E'], 100), 102),
        ((['S1#', '###', '#1E'], 0), 2),
        ((['S1.', '.#.', '.1E'], 10), 4),
        ((['S1.', '.#.', '.1E'], 1), 3),
        ((['S2#', '###', '#1E'], 1), -1),
        ((['S1.........', '##########.', '1.........E'], 2), 12),
        ((['S1.......', '#########', '1.......E'], 2), 11),
        ((['S1.......', '#########', '1.......E'], 50), 59),
        ((['S........E'], 7), 9),
        ((['S#', '.#', '..', '#E'], 3), 4),
        ((['3S3', '###', '3E3'], 4), 6),
        ((['S', '.', '.', 'E'], 9), 3),
        ((['.E', '.#', 'S.'], 9), 3),
        ((['#.E', '#.#', 'S..'], 9), 4),
        ((['S1#1#1E'], 1), 3),
        ((['S1', '#1'], 3), -1),
        ((['##', '#S'], 1), -1),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 12. graph_dp — longest weighted DAG path with lexicographic tie-break
# ===========================================================================

_P_DAG = """Implement a Python function with this exact signature:

    longest_path(n: int, edges: list[tuple[int, int, int]]) -> tuple[int, list[int]]

The graph has nodes `0 .. n-1` and directed edges `(u, v, w)` with integer weight
`w >= 1`. Find a path of maximum total weight; the path may start and end anywhere,
and a single node with no edges counts as a valid path of weight 0.

Return `(total_weight, nodes)` where `nodes` is the list of node ids along the path
in order.

Tie-breaking: among all paths of maximum total weight, return the one whose node list
is lexicographically smallest (compare the node lists element by element; a proper
prefix is smaller than a longer list that starts with it).

Rules and edge cases:
  - If `n <= 0`, return `(0, [])`.
  - If the graph contains a directed cycle, raise `ValueError`. (Self-loops count as
    cycles.)
  - Parallel edges between the same pair of nodes are allowed; use the best one.
  - Unreachable / isolated nodes are fine and may be the answer when all weights
    would make a longer path worse — but since every weight is at least 1, a longer
    path is never worse.

Examples:
    longest_path(0, []) == (0, [])
    longest_path(1, []) == (0, [0])
    longest_path(3, []) == (0, [0])
    longest_path(2, [(0, 1, 5)]) == (5, [0, 1])
    longest_path(3, [(0, 1, 1), (0, 2, 1)]) == (1, [0, 1])
    longest_path(2, [(0, 1, 2), (1, 0, 2)])  -> raises ValueError

Reply with only a single ```python``` code block defining `longest_path`.
"""

_R_DAG = '''from collections import deque


def longest_path(n, edges):
    if n <= 0:
        return (0, [])
    adj = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v, w in edges:
        adj[u].append((v, w))
        indegree[v] += 1
    ready = deque(i for i in range(n) if indegree[i] == 0)
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v, w in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                ready.append(v)
    if len(order) != n:
        raise ValueError('graph contains a cycle')
    best = [None] * n
    for u in reversed(order):
        top = (0, [u])
        for v, w in adj[u]:
            weight = w + best[v][0]
            chain = [u] + best[v][1]
            if weight > top[0] or (weight == top[0] and chain < top[1]):
                top = (weight, chain)
        best[u] = top
    answer = None
    for u in range(n):
        cand = best[u]
        if answer is None or cand[0] > answer[0] or (cand[0] == answer[0] and cand[1] < answer[1]):
            answer = cand
    return (answer[0], answer[1])
'''

_T_DAG = """
def evaluate(ns):
    fn = ns.get('longest_path')
    cases = [
        ((0, []), (0, [])),
        ((-3, []), (0, [])),
        ((1, []), (0, [0])),
        ((3, []), (0, [0])),
        ((2, [(0, 1, 5)]), (5, [0, 1])),
        ((2, [(1, 0, 5)]), (5, [1, 0])),
        ((3, [(0, 1, 1), (0, 2, 1)]), (1, [0, 1])),
        ((3, [(0, 2, 1), (0, 1, 1)]), (1, [0, 1])),
        ((3, [(0, 1, 1), (1, 2, 1)]), (2, [0, 1, 2])),
        ((4, [(0, 1, 3), (1, 3, 3), (0, 2, 3), (2, 3, 3)]), (6, [0, 1, 3])),
        ((4, [(0, 1, 1), (1, 3, 9), (0, 2, 5), (2, 3, 1)]), (10, [0, 1, 3])),
        ((3, [(0, 1, 2), (0, 1, 7)]), (7, [0, 1])),
        ((5, [(4, 3, 1), (3, 2, 1), (2, 1, 1), (1, 0, 1)]), (4, [4, 3, 2, 1, 0])),
        ((4, [(2, 0, 10), (3, 1, 10)]), (10, [2, 0])),
        ((6, [(0, 1, 1), (1, 2, 1), (3, 4, 2), (4, 5, 2)]), (4, [3, 4, 5])),
        ((2, [(0, 1, 2), (1, 0, 2)]), Raises(ValueError)),
        ((1, [(0, 0, 1)]), Raises(ValueError)),
        ((3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)]), Raises(ValueError)),
        ((4, [(0, 1, 1), (2, 3, 1), (3, 2, 1)]), Raises(ValueError)),
        ((5, [(0, 1, 4), (1, 2, 4), (0, 3, 8), (3, 4, 4)]), (12, [0, 3, 4])),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 13. systems_sim — tiny stack virtual machine
# ===========================================================================

_P_VM = """Implement a Python function with this exact signature:

    run_program(program: list[str]) -> dict

Each element of `program` is one instruction line of a tiny stack machine. Split each
line on whitespace; the first token is the opcode and is CASE-INSENSITIVE. A line that
is empty or whitespace-only is a no-op that still counts as an executed instruction.

Instructions (the instruction pointer starts at 0 and normally advances by 1):
  - `PUSH n`  push the integer `n` (may be negative)
  - `POP`     discard the top value
  - `DUP`     push a copy of the top value
  - `ADD` / `SUB` / `MUL` / `DIV`
              pop `b`, then pop `a`, then push `a op b`.
              `DIV` truncates toward zero (so `-7 DIV 2` is `-3`).
  - `PRINT`   pop the top value and append it to the output list
  - `JMP k`   set the instruction pointer to `k`
  - `JZ k`    pop a value; if it equals 0, set the instruction pointer to `k`,
              otherwise just advance
  - `HALT`    stop normally

Return `{'output': list, 'stack': list, 'steps': int, 'error': None or str}` where
`stack` is bottom-to-top and `steps` is the number of instructions whose execution was
attempted, including one that failed.

Termination:
  - Normal stop: `HALT`, or the instruction pointer moving past the last instruction
    (or before index 0). Then `error` is `None`.
  - Error stop, with `error` set to one of these exact strings:
      `'stack_underflow'`  an instruction needs more values than the stack holds
      `'div_zero'`         `DIV` with a zero divisor
      `'bad_jump'`         a `JMP`/`JZ` target is not a valid instruction index
      `'bad_instruction'`  unknown opcode, a missing operand for `PUSH`/`JMP`/`JZ`,
                           or an operand that is not a valid integer
      `'step_limit'`       the program is still running after 1000 instructions have
                           executed (then `steps` is exactly 1000)
  - A failing instruction has NO effect: `stack` and `output` must be exactly as they
    were before it started (so `DIV` by zero leaves both operands on the stack, and a
    `JZ` with a bad target does not pop).
  - `run_program([])` returns `{'output': [], 'stack': [], 'steps': 0, 'error': None}`.
  - For `JZ`, validate the jump target before popping.

Example:
    run_program(['PUSH 2', 'PUSH 3', 'ADD', 'PRINT']) ==
        {'output': [5], 'stack': [], 'steps': 4, 'error': None}

Reply with only a single ```python``` code block defining `run_program`.
"""

_R_VM = '''def run_program(program):
    stack = []
    output = []
    pointer = 0
    steps = 0
    error = None
    size = len(program)
    while 0 <= pointer < size:
        if steps >= 1000:
            error = 'step_limit'
            break
        parts = program[pointer].split()
        steps += 1
        if not parts:
            pointer += 1
            continue
        op = parts[0].upper()
        arg = None
        if len(parts) > 1:
            try:
                arg = int(parts[1])
            except ValueError:
                error = 'bad_instruction'
                break
        if op in ('PUSH', 'JMP', 'JZ') and arg is None:
            error = 'bad_instruction'
            break
        if op in ('JMP', 'JZ') and not 0 <= arg < size:
            error = 'bad_jump'
            break
        if op in ('POP', 'DUP', 'PRINT', 'JZ') and not stack:
            error = 'stack_underflow'
            break
        if op in ('ADD', 'SUB', 'MUL', 'DIV') and len(stack) < 2:
            error = 'stack_underflow'
            break
        if op == 'PUSH':
            stack.append(arg)
        elif op == 'POP':
            stack.pop()
        elif op == 'DUP':
            stack.append(stack[-1])
        elif op == 'PRINT':
            output.append(stack.pop())
        elif op == 'JMP':
            pointer = arg
            continue
        elif op == 'JZ':
            if stack[-1] == 0:
                stack.pop()
                pointer = arg
                continue
            stack.pop()
        elif op == 'HALT':
            break
        elif op in ('ADD', 'SUB', 'MUL', 'DIV'):
            left = stack[-2]
            right = stack[-1]
            if op == 'DIV' and right == 0:
                error = 'div_zero'
                break
            if op == 'ADD':
                value = left + right
            elif op == 'SUB':
                value = left - right
            elif op == 'MUL':
                value = left * right
            else:
                mag = abs(left) // abs(right)
                value = mag if (left >= 0) == (right >= 0) else -mag
            stack.pop()
            stack.pop()
            stack.append(value)
        else:
            error = 'bad_instruction'
            break
        pointer += 1
    return {'output': output, 'stack': stack, 'steps': steps, 'error': error}
'''

_T_VM = """
def evaluate(ns):
    fn = ns.get('run_program')

    def R(output, stack, steps, error):
        return {'output': output, 'stack': stack, 'steps': steps, 'error': error}

    cases = [
        (([],), R([], [], 0, None)),
        ((['PUSH 2', 'PUSH 3', 'ADD', 'PRINT'],), R([5], [], 4, None)),
        ((['push 2', 'Push 3', 'mUl', 'print'],), R([6], [], 4, None)),
        ((['PUSH 5'],), R([], [5], 1, None)),
        ((['PUSH -4', 'PRINT'],), R([-4], [], 2, None)),
        ((['PUSH 7', 'DUP', 'ADD', 'PRINT'],), R([14], [], 4, None)),
        ((['PUSH 9', 'POP'],), R([], [], 2, None)),
        ((['PUSH 10', 'PUSH 3', 'SUB', 'PRINT'],), R([7], [], 4, None)),
        ((['PUSH -7', 'PUSH 2', 'DIV', 'PRINT'],), R([-3], [], 4, None)),
        ((['PUSH 7', 'PUSH -2', 'DIV', 'PRINT'],), R([-3], [], 4, None)),
        ((['PUSH -7', 'PUSH -2', 'DIV', 'PRINT'],), R([3], [], 4, None)),
        ((['', '   ', 'PUSH 1'],), R([], [1], 3, None)),
        ((['PUSH 1', 'HALT', 'PUSH 2'],), R([], [1], 2, None)),
        ((['PUSH 0', 'JZ 3', 'PUSH 99', 'PUSH 7', 'PRINT'],), R([7], [], 4, None)),
        ((['PUSH 1', 'JZ 3', 'PUSH 99', 'HALT'],), R([], [99], 4, None)),
        ((['JMP 2', 'PUSH 1', 'PUSH 2'],), R([], [2], 2, None)),
        ((['PUSH 4', 'PUSH 0', 'DIV'],), R([], [4, 0], 3, 'div_zero')),
        ((['ADD'],), R([], [], 1, 'stack_underflow')),
        ((['PUSH 1', 'ADD'],), R([], [1], 2, 'stack_underflow')),
        ((['POP'],), R([], [], 1, 'stack_underflow')),
        ((['DUP'],), R([], [], 1, 'stack_underflow')),
        ((['PRINT'],), R([], [], 1, 'stack_underflow')),
        ((['JZ 0'],), R([], [], 1, 'stack_underflow')),
        ((['JMP 5'],), R([], [], 1, 'bad_jump')),
        ((['PUSH 0', 'JZ -1'],), R([], [0], 2, 'bad_jump')),
        ((['FOO'],), R([], [], 1, 'bad_instruction')),
        ((['PUSH'],), R([], [], 1, 'bad_instruction')),
        ((['PUSH x'],), R([], [], 1, 'bad_instruction')),
        ((['JMP'],), R([], [], 1, 'bad_instruction')),
        ((['JMP 0'],), R([], [], 1000, 'step_limit')),
        ((['PUSH 3', 'PUSH 4', 'MUL', 'PUSH 2', 'DIV', 'PRINT'],), R([6], [], 6, None)),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 14. systems_sim — round-robin scheduler simulation
# ===========================================================================

_P_RR = """Implement a Python function with this exact signature:

    schedule(jobs: list[tuple[str, int, int]], quantum: int) -> list[tuple[str, int]]

Simulate a single-CPU round-robin scheduler. Each job is `(name, arrival, duration)`
with `arrival >= 0` and `duration >= 1`. Return `[(name, completion_time), ...]`.

Simulation rules (time starts at 0):
  - A job becomes READY at time `arrival` and is appended to the back of a FIFO ready
    queue. Jobs arriving at the same time are appended in the order they appear in
    `jobs`.
  - The CPU always runs the job at the front of the ready queue for
    `min(quantum, remaining)` time units.
  - At the end of a slice, FIRST append every job whose arrival time is <= the new
    current time and that has not been enqueued yet, THEN, if the running job still
    has work left, append it to the back of the queue. (So a job arriving exactly when
    a slice ends is queued ahead of the job that was just preempted.)
  - If the ready queue is empty and jobs remain, the CPU idles: jump the clock forward
    to the earliest arrival time among the remaining jobs.
  - A job's completion time is the clock value at the moment its last slice ends.
  - Raise `ValueError` if `quantum < 1`.
  - `jobs == []` returns `[]`.

Output ordering: sort the result by completion time ascending, breaking ties by name
ascending.

Examples:
    schedule([('a', 0, 5)], 2) == [('a', 5)]
    schedule([('a', 0, 3), ('b', 0, 3)], 2) == [('a', 5), ('b', 6)]
    schedule([('a', 0, 2), ('b', 7, 2)], 4) == [('a', 2), ('b', 9)]
    schedule([('a', 0, 4), ('b', 2, 2)], 2) == [('b', 4), ('a', 6)]

Reply with only a single ```python``` code block defining `schedule`.
"""

_R_RR = '''def schedule(jobs, quantum):
    if quantum < 1:
        raise ValueError('quantum must be at least 1')
    arriving = sorted(range(len(jobs)), key=lambda i: (jobs[i][1], i))
    remaining = [job[2] for job in jobs]
    queue = []
    finished = []
    clock = 0
    cursor = 0
    while cursor < len(arriving) or queue:
        if not queue:
            nxt = arriving[cursor]
            if jobs[nxt][1] > clock:
                clock = jobs[nxt][1]
        while cursor < len(arriving) and jobs[arriving[cursor]][1] <= clock:
            queue.append(arriving[cursor])
            cursor += 1
        if not queue:
            continue
        running = queue.pop(0)
        chunk = quantum if quantum < remaining[running] else remaining[running]
        clock += chunk
        remaining[running] -= chunk
        while cursor < len(arriving) and jobs[arriving[cursor]][1] <= clock:
            queue.append(arriving[cursor])
            cursor += 1
        if remaining[running] > 0:
            queue.append(running)
        else:
            finished.append((jobs[running][0], clock))
    finished.sort(key=lambda item: (item[1], item[0]))
    return finished
'''

_T_RR = """
def evaluate(ns):
    fn = ns.get('schedule')
    cases = [
        (([], 2), []),
        (([('a', 0, 5)], 2), [('a', 5)]),
        (([('a', 0, 5)], 99), [('a', 5)]),
        (([('a', 3, 2)], 2), [('a', 5)]),
        (([('a', 0, 3), ('b', 0, 3)], 2), [('a', 5), ('b', 6)]),
        (([('a', 0, 3), ('b', 0, 3)], 3), [('a', 3), ('b', 6)]),
        (([('a', 0, 2), ('b', 7, 2)], 4), [('a', 2), ('b', 9)]),
        (([('a', 0, 4), ('b', 2, 2)], 2), [('b', 4), ('a', 6)]),
        (([('a', 0, 1), ('b', 0, 1), ('c', 0, 1)], 1), [('a', 1), ('b', 2), ('c', 3)]),
        (([('c', 0, 1), ('b', 0, 1), ('a', 0, 1)], 1), [('c', 1), ('b', 2), ('a', 3)]),
        (([('a', 5, 1), ('b', 10, 1)], 3), [('a', 6), ('b', 11)]),
        (([('a', 0, 6), ('b', 1, 2), ('c', 2, 2)], 2), [('b', 4), ('c', 6), ('a', 10)]),
        (([('a', 0, 4), ('b', 2, 4)], 2), [('a', 6), ('b', 8)]),
        (([('x', 0, 1), ('y', 1, 1)], 1), [('x', 1), ('y', 2)]),
        (([('a', 0, 10), ('b', 0, 1)], 5), [('b', 6), ('a', 11)]),
        (([('a', 2, 3), ('b', 0, 3)], 1), [('b', 4), ('a', 6)]),
        (([('a', 0, 2), ('b', 2, 2), ('c', 4, 2)], 2), [('a', 2), ('b', 4), ('c', 6)]),
        (([('a', 0, 3), ('b', 100, 1)], 2), [('a', 3), ('b', 101)]),
        (([('a', 0, 1)], 0), Raises(ValueError)),
        (([('a', 0, 1)], -2), Raises(ValueError)),
        (([('a', 0, 7), ('b', 3, 3), ('c', 3, 1)], 3), [('b', 6), ('c', 7), ('a', 11)]),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 15. math_code — positive and negative base conversion
# ===========================================================================

_P_BASE = """Implement a Python function with this exact signature:

    convert_base(value: int, base: int) -> str

Render the integer `value` in the given `base` as a string of decimal digits
(`'0'`-`'9'`), with no leading zeros.

  - For a POSITIVE base `2 <= base <= 10`: use the ordinary representation, prefixed
    with a single `'-'` when `value` is negative.
  - For a NEGATIVE base `-10 <= base <= -2`: use the negative-base representation.
    Every integer, positive or negative, has a unique such representation using
    digits `0 .. abs(base)-1` and NO sign character. For example in base -2, the
    string `'110'` means `1*4 + 1*(-2) + 0*1 = 2`, and `-3` is `'1101'`
    (`-8 + 4 + -2 + 1`).
  - `value == 0` returns `'0'` for every valid base.
  - Raise `ValueError` if `base` is outside `[-10, -2] | [2, 10]` (so 0, 1, -1, 11,
    -11 and beyond are all invalid).

Examples:
    convert_base(0, 2) == '0'
    convert_base(10, 2) == '1010'
    convert_base(-10, 2) == '-1010'
    convert_base(255, 10) == '255'
    convert_base(2, -2) == '110'
    convert_base(-3, -2) == '1101'
    convert_base(-1, -2) == '11'
    convert_base(14, -10) == '194'

Reply with only a single ```python``` code block defining `convert_base`.
"""

_R_BASE = '''def convert_base(value, base):
    if base > 10 or base < -10 or -1 <= base <= 1:
        raise ValueError('unsupported base')
    if value == 0:
        return '0'
    digits = []
    if base > 1:
        negative = value < 0
        rest = -value if negative else value
        while rest != 0:
            digits.append(str(rest % base))
            rest = rest // base
        digits.reverse()
        text = ''.join(digits)
        if negative:
            return '-' + text
        return text
    rest = value
    while rest != 0:
        rest, digit = divmod(rest, base)
        if digit < 0:
            digit = digit - base
            rest = rest + 1
        digits.append(str(digit))
    digits.reverse()
    return ''.join(digits)
'''

_T_BASE = """
def evaluate(ns):
    fn = ns.get('convert_base')
    cases = [
        ((0, 2), '0'),
        ((0, -2), '0'),
        ((0, 10), '0'),
        ((1, 2), '1'),
        ((10, 2), '1010'),
        ((-10, 2), '-1010'),
        ((255, 10), '255'),
        ((-255, 10), '-255'),
        ((8, 8), '10'),
        ((63, 8), '77'),
        ((-7, 3), '-21'),
        ((100, 7), '202'),
        ((1, -2), '1'),
        ((2, -2), '110'),
        ((3, -2), '111'),
        ((4, -2), '100'),
        ((-1, -2), '11'),
        ((-2, -2), '10'),
        ((-3, -2), '1101'),
        ((-5, -2), '1111'),
        ((6, -10), '6'),
        ((14, -10), '194'),
        ((-6, -10), '14'),
        ((727, -10), '887'),
        ((10, -3), '101'),
        ((-10, -3), '1212'),
        ((1, 1), Raises(ValueError)),
        ((1, 0), Raises(ValueError)),
        ((1, -1), Raises(ValueError)),
        ((1, 11), Raises(ValueError)),
        ((1, -11), Raises(ValueError)),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# 16. math_code — exact integer polynomial division
# ===========================================================================

_P_POLY = """Implement a Python function with this exact signature:

    poly_divmod(num: list[int], den: list[int]) -> tuple[list[int], list[int]]

A polynomial is a list of integer coefficients in LITTLE-ENDIAN order, so index `i`
holds the coefficient of `x**i`; for example `[1, 0, 2]` means `2*x**2 + 1`.

Divide `num` by `den` and return `(quotient, remainder)` such that
`num == quotient * den + remainder` with `degree(remainder) < degree(den)`.

Rules and edge cases:
  - NORMALISE every polynomial you return by removing trailing zero coefficients; the
    zero polynomial is the empty list `[]`. Inputs may arrive with trailing zeros and
    must be normalised before use.
  - The division must be EXACT over the integers: if any quotient coefficient would
    not be a whole number, raise `ValueError`. (Do not use floats and do not round.)
  - If `den` normalises to `[]` (empty or all zeros), raise `ZeroDivisionError`.
  - If `degree(num) < degree(den)` (after normalising), the quotient is `[]` and the
    remainder is the normalised `num`.
  - Coefficients may be negative, and the leading coefficient of `den` may be negative.

Examples:
    poly_divmod([1, 0, 2], [1]) == ([1, 0, 2], [])
    poly_divmod([-1, 0, 1], [-1, 1]) == ([1, 1], [])
    poly_divmod([2, 3, 1], [1, 1]) == ([2, 1], [])
    poly_divmod([1, 1], [0, 0, 1]) == ([], [1, 1])
    poly_divmod([5], [2])  -> raises ValueError
    poly_divmod([1, 2], [0, 0]) -> raises ZeroDivisionError

Reply with only a single ```python``` code block defining `poly_divmod`.
"""

_R_POLY = '''def poly_divmod(num, den):
    def trim(poly):
        out = list(poly)
        while out and out[-1] == 0:
            out.pop()
        return out

    top = trim(num)
    bottom = trim(den)
    if not bottom:
        raise ZeroDivisionError('division by the zero polynomial')
    if len(top) < len(bottom):
        return ([], top)
    rest = list(top)
    lead = bottom[-1]
    pieces = []
    for shift in range(len(top) - len(bottom), -1, -1):
        head = rest[shift + len(bottom) - 1]
        if head % lead != 0:
            raise ValueError('non-integer quotient coefficient')
        factor = head // lead
        pieces.append(factor)
        if factor != 0:
            for j in range(len(bottom)):
                rest[shift + j] -= factor * bottom[j]
    pieces.reverse()
    return (trim(pieces), trim(rest))
'''

_T_POLY = """
def evaluate(ns):
    fn = ns.get('poly_divmod')
    cases = [
        (([1, 0, 2], [1]), ([1, 0, 2], [])),
        (([-1, 0, 1], [-1, 1]), ([1, 1], [])),
        (([2, 3, 1], [1, 1]), ([2, 1], [])),
        (([1, 1], [0, 0, 1]), ([], [1, 1])),
        (([], [1]), ([], [])),
        (([0, 0, 0], [1]), ([], [])),
        (([1, 2, 0, 0], [1, 2]), ([1], [])),
        (([3, 0, 0, 1], [1, 1]), ([1, -1, 1], [2])),
        (([6, 11, 6, 1], [2, 1]), ([3, 4, 1], [])),
        (([6, 11, 6, 1], [1, 1, 0]), ([6, 5, 1], [])),
        (([-6, 11, -6, 1], [-1, 1]), ([6, -5, 1], [])),
        (([4, 0, -1], [2, 1]), ([2, -1], [])),
        (([1, 0, 0, 0, -1], [-1, 1]), ([-1, -1, -1, -1], [])),
        (([2, 4, 6], [2]), ([1, 2, 3], [])),
        (([2, 4, 6], [-2]), ([-1, -2, -3], [])),
        (([5], [2]), Raises(ValueError)),
        (([1, 1, 1], [2, 2]), Raises(ValueError)),
        (([1, 2], [0, 0]), Raises(ZeroDivisionError)),
        (([1, 2], []), Raises(ZeroDivisionError)),
        (([0], [0]), Raises(ZeroDivisionError)),
        (([9, 9], [3, 3]), ([3], [])),
        (([1, 0, 0, 1], [1, 0, 1]), ([0, 1], [1, -1])),
    ]
    return _grade(fn, cases)
"""


# ===========================================================================
# Suite assembly
# ===========================================================================


def build_environments() -> list[dict]:
    """Return the 16-environment coding RL suite (7 categories)."""
    return [
        _env("alg_kth_pair_distance", "algorithms", "kth_pair_distance", _P_KTH, _R_KTH, _T_KTH),
        _env("alg_spaced_label_cost", "algorithms", "min_spaced_cost", _P_SPACED, _R_SPACED, _T_SPACED),
        _env("ds_ttl_lru_cache", "data_structures", "TTLCache", _P_TTL, _R_TTL, _T_TTL),
        _env("ds_versioned_store", "data_structures", "VersionedStore", _P_VSTORE, _R_VSTORE, _T_VSTORE),
        _env("ds_sliding_median_window", "data_structures", "MedianWindow", _P_MEDIAN, _R_MEDIAN, _T_MEDIAN),
        _env("dbg_free_slot_repair", "debugging", "free_slots", _P_FREE, _R_FREE, _T_FREE),
        _env("dbg_amount_formatter_repair", "debugging", "format_amount", _P_AMOUNT, _R_AMOUNT, _T_AMOUNT),
        _env("parse_quoted_records", "parsing", "parse_rows", _P_CSV, _R_CSV, _T_CSV),
        _env("parse_int_expression", "parsing", "evaluate_expr", _P_EXPR, _R_EXPR, _T_EXPR),
        _env("parse_layered_config", "parsing", "resolve_config", _P_CONF, _R_CONF, _T_CONF),
        _env("gdp_portal_grid_cost", "graph_dp", "min_travel_cost", _P_PORTAL, _R_PORTAL, _T_PORTAL),
        _env("gdp_dag_lex_longest_path", "graph_dp", "longest_path", _P_DAG, _R_DAG, _T_DAG),
        _env("sim_stack_vm", "systems_sim", "run_program", _P_VM, _R_VM, _T_VM),
        _env("sim_round_robin_scheduler", "systems_sim", "schedule", _P_RR, _R_RR, _T_RR),
        _env("math_mixed_base_convert", "math_code", "convert_base", _P_BASE, _R_BASE, _T_BASE),
        _env("math_exact_poly_divmod", "math_code", "poly_divmod", _P_POLY, _R_POLY, _T_POLY),
    ]


if __name__ == "__main__":
    suite = build_environments()
    print(f"{len(suite)} environments, {len(set(e['category'] for e in suite))} categories")
    for e in suite:
        print(f"  {e['env_id']:32s} {e['category']:16s} entry={e['entry_point']}")
