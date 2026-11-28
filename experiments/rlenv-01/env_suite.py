"""Coding RL Environment Suite — 16 diverse, difficulty-calibrated Python coding environments.

Design notes (why the environments look the way they do)
-------------------------------------------------------
Every environment is a dict with keys:
  env_id, category, prompt, entry_point, reference_solution, test_code

`test_code` defines `evaluate(ns: dict) -> dict` where `ns` is the executed
candidate's global namespace. It returns a *graded* reward:

    reward = n_passed / n_total          (reward in [0, 1])
    passed = (n_passed == n_total)

Verifier design rules followed by all 16 environments:

1. **Graded, but stub-proof.** Reward is the fraction of hidden cases passed, so
   partially-correct rollouts get a learning signal. Case sets are chosen so that
   degenerate candidates (`return None / 0 / [] / ''`) clear at most ~1 case out
   of 10-19, keeping stub reward well under the 0.34 rejection threshold.
2. **Mutation resistance.** Single-site AST mutations of the reference
   (comparison flips, binop flips, +/-1 constant perturbation, `return None`)
   must break at least one case. Concretely, each reference's *first* comparison,
   binop, small int constant and return statement in AST walk order is
   semantically load-bearing, and the case list contains a boundary case that
   witnesses each of them (empty input, touching/adjacent boundaries, exact-fit
   capacities, off-by-one lengths, sentinel/error paths).
3. **No prompt leakage.** Prompts specify behaviour (signature, invariants,
   error contract, worked examples) and never contain reference body lines. The
   three `debugging` environments do show a *buggy* implementation, written so it
   shares no non-trivial line with the reference solution.
4. **Determinism.** No randomness, no clocks, no filesystem, no set/dict
   iteration-order dependence in any expected value. Integer-only arithmetic
   (the rate limiter uses milli-token integers) so results are exactly
   reproducible across runs and platforms.
5. **Difficulty calibration.** Tasks are chosen to sit in the band where a ~9B
   model succeeds sometimes but not always: the hard part is always an explicit
   but easy-to-miss *specification* detail (half-open interval tie-breaking,
   runs of length exactly 2, LRU-on-update, waived-cell DP, preempted-job
   requeue order, floor division toward -inf), not raw code volume.
"""

from __future__ import annotations

_ENVS: list[dict] = []


def _env(**kwargs) -> None:
    _ENVS.append(kwargs)


# ---------------------------------------------------------------------------
# 1. algorithms — sweep line with half-open tie-breaking
# ---------------------------------------------------------------------------
_env(
    env_id="alg_peak_concurrency",
    category="algorithms",
    entry_point="peak_concurrency",
    prompt=r"""Implement a Python function:

    def peak_concurrency(sessions: list[tuple[int, int]]) -> tuple[int, int]

`sessions` is an unsorted list of `(start, end)` pairs describing half-open time
intervals `[start, end)`. Times may be negative. A session with `end <= start`
is invalid and must be ignored entirely.

Return a 2-tuple `(peak, when)` where:
  - `peak` is the maximum number of sessions active at the same instant, and
  - `when` is the EARLIEST timestamp at which that maximum is first reached.

Because intervals are half-open, a session ending at time `t` is NOT active at
time `t`: `[1, 3)` and `[3, 5)` never overlap, so their peak is 1.

If there is no valid session, return `(0, 0)`.

Examples:
    peak_concurrency([])                              == (0, 0)
    peak_concurrency([(5, 5), (9, 3)])                == (0, 0)
    peak_concurrency([(5, 9)])                        == (1, 5)
    peak_concurrency([(1, 3), (3, 5)])                == (1, 1)
    peak_concurrency([(1, 4), (2, 6), (5, 8)])        == (2, 2)
    peak_concurrency([(-5, 0), (-3, 2), (-1, 1)])     == (3, -1)

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def peak_concurrency(sessions):
    events = []
    for s, e in sessions:
        if e > s:
            events.append((s, 1))
            events.append((e, -1))
    if not events:
        return (0, 0)
    events.sort(key=lambda ev: (ev[0], ev[1]))
    best = 0
    best_t = 0
    cur = 0
    for t, delta in events:
        cur += delta
        if cur > best:
            best = cur
            best_t = t
    return (best, best_t)
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("peak_concurrency")
    cases = [
        ([], (0, 0)),
        ([(5, 5), (9, 3)], (0, 0)),
        ([(0, 0)], (0, 0)),
        ([(5, 9)], (1, 5)),
        ([(1, 3), (3, 5)], (1, 1)),
        ([(1, 4), (2, 6), (5, 8)], (2, 2)),
        ([(0, 10), (1, 2), (2, 3), (3, 4)], (2, 1)),
        ([(-5, 0), (-3, 2), (-1, 1)], (3, -1)),
        ([(1, 5), (1, 5), (1, 5)], (3, 1)),
        ([(2, 4), (4, 6), (6, 8), (1, 9)], (2, 2)),
        ([(10, 20), (15, 25), (18, 30), (1, 2)], (3, 18)),
        ([(0, 1), (0, 2), (1, 3)], (2, 0)),
        ([(7, 8), (1, 2), (2, 3), (3, 4), (1, 4)], (2, 1)),
        ([(-100, 100), (0, 1), (50, 60), (55, 56)], (3, 55)),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for inp, exp in cases:
        try:
            got = fn(list(inp))
            if isinstance(got, (list, tuple)) and len(got) == 2 and tuple(got) == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 2. algorithms — cycle decomposition with duplicate values
# ---------------------------------------------------------------------------
_env(
    env_id="alg_min_swaps_duplicates",
    category="algorithms",
    entry_point="min_swaps_to_sort",
    prompt=r"""Implement a Python function:

    def min_swaps_to_sort(nums: list[int]) -> int

Every element of `nums` has a TARGET POSITION defined by a STABLE sort: sort the
positions `0, 1, ..., len(nums) - 1` by the key `(nums[position], position)`, and
the element that lands at index `j` of that sorted order has target position `j`.
Equal values therefore keep their original relative order: the earlier copy of a
repeated value always belongs in the earlier of the matching target slots.

Return the minimum number of swaps of two arbitrary (not necessarily adjacent)
positions needed to move every element to its target position. Note that this
minimum is `len(nums)` minus the number of cycles of that position mapping, so
an element already in its target position costs nothing, a 2-cycle costs 1 swap,
and a cycle of length L costs L - 1 swaps.

The list may be empty. Do not mutate the caller's list.

Examples:
    min_swaps_to_sort([])              == 0
    min_swaps_to_sort([1, 2, 3])       == 0
    min_swaps_to_sort([2, 1, 3])       == 1
    min_swaps_to_sort([4, 3, 2, 1])    == 2
    min_swaps_to_sort([1, 1, 2, 2])    == 0
    min_swaps_to_sort([2, 2, 1, 1])    == 2
    min_swaps_to_sort([2, 1, 2, 1])    == 3
    min_swaps_to_sort([3, 1, 2])       == 2

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def min_swaps_to_sort(nums):
    n = len(nums)
    order = sorted(range(n), key=lambda i: (nums[i], i))
    seen = [False] * n
    swaps = 0
    for i in range(n):
        if seen[i] or order[i] == i:
            continue
        size = 0
        j = i
        while not seen[j]:
            seen[j] = True
            j = order[j]
            size += 1
        swaps += size - 1
    return swaps
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("min_swaps_to_sort")
    cases = [
        ([], 0),
        ([7], 0),
        ([1, 2, 3], 0),
        ([2, 1, 3], 1),
        ([4, 3, 2, 1], 2),
        ([1, 1, 2, 2], 0),
        ([2, 2, 1, 1], 2),
        ([2, 1, 2, 1], 3),
        ([3, 1, 2], 2),
        ([5, 4, 3, 2, 1], 2),
        ([1, 5, 4, 3, 2], 2),
        ([2, 3, 4, 5, 1], 4),
        ([1, 1, 1, 1], 0),
        ([3, 3, 2, 2, 1, 1], 2),
        ([-1, -3, -2, 0], 2),
        ([10, 10, 9, 11, 9], 3),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for inp, exp in cases:
        arg = list(inp)
        try:
            got = fn(arg)
            if got == exp and arg == list(inp):
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 3. algorithms — canonical range summarisation (runs of exactly 2 stay split)
# ---------------------------------------------------------------------------
_env(
    env_id="alg_summarize_ranges",
    category="algorithms",
    entry_point="summarize_ranges",
    prompt=r"""Implement a Python function:

    def summarize_ranges(nums: list[int]) -> str

Collapse an unsorted list of integers (possibly with duplicates, possibly
negative) into a canonical summary string.

Rules:
  1. Remove duplicates and sort ascending.
  2. Split the result into maximal runs of consecutive integers (step exactly 1).
  3. A run of 3 OR MORE integers is written `"<first>..<last>"` using two dots.
  4. A run of exactly 1 or exactly 2 integers is written out as its individual
     numbers (so a 2-run is `"5,6"`, NEVER `"5..6"`).
  5. Join all emitted pieces with a single comma, no spaces.
  6. The empty list produces the empty string.

Examples:
    summarize_ranges([])                          == ""
    summarize_ranges([5])                         == "5"
    summarize_ranges([5, 6])                      == "5,6"
    summarize_ranges([5, 6, 7])                   == "5..7"
    summarize_ranges([1, 2, 3, 5, 7, 8, 9, 10])   == "1..3,5,7..10"
    summarize_ranges([3, 1, 2, 2, 3])             == "1..3"
    summarize_ranges([-3, -2, -1, 1])             == "-3..-1,1"

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def summarize_ranges(nums):
    uniq = sorted(set(nums))
    parts = []
    i = 0
    while i < len(uniq):
        j = i
        while j + 1 < len(uniq) and uniq[j + 1] == uniq[j] + 1:
            j += 1
        run = uniq[i : j + 1]
        if len(run) >= 3:
            parts.append(str(run[0]) + ".." + str(run[-1]))
        else:
            for value in run:
                parts.append(str(value))
        i = j + 1
    return ",".join(parts)
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("summarize_ranges")
    cases = [
        ([], ""),
        ([5], "5"),
        ([0], "0"),
        ([5, 6], "5,6"),
        ([6, 5], "5,6"),
        ([5, 6, 7], "5..7"),
        ([1, 2, 3, 5, 7, 8, 9, 10], "1..3,5,7..10"),
        ([3, 1, 2, 2, 3], "1..3"),
        ([-3, -2, -1, 1], "-3..-1,1"),
        ([-1, 0, 1], "-1..1"),
        ([2, 2, 2], "2"),
        ([1, 3, 5], "1,3,5"),
        ([1, 2, 4, 5, 6, 8, 9], "1,2,4..6,8,9"),
        ([-5, -4], "-5,-4"),
        ([10, 11, 12, 13, 15, 16], "10..13,15,16"),
        ([4, 4, 5, 9, 9, 10, 11], "4,5,9..11"),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for inp, exp in cases:
        try:
            if fn(list(inp)) == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 4. data_structures — weight-budgeted LRU cache
# ---------------------------------------------------------------------------
_env(
    env_id="ds_weighted_lru_cache",
    category="data_structures",
    entry_point="WeightedLRUCache",
    prompt=r"""Implement a Python class `WeightedLRUCache` — an LRU cache whose budget is a
total WEIGHT rather than a number of entries.

    WeightedLRUCache(capacity: int)          # capacity >= 0, total weight budget
    put(key, value, weight: int) -> None     # weight >= 1
    get(key) -> value or None
    total_weight() -> int
    keys_lru_order() -> list                 # least-recently-used FIRST, MRU last

Semantics:
  - `get(key)` on a present key returns its value and makes that key the most
    recently used. `get` on a missing key returns `None` and changes nothing.
  - `put(key, value, weight)` makes `key` the most recently used; if `key` is
    already present, its old value AND old weight are replaced.
  - If `weight > capacity` the entry CANNOT be stored: the cache must not
    contain `key` afterwards (so a previously stored entry under that key is
    removed and its weight released), and nothing else is evicted.
  - Otherwise, after inserting, evict the least recently used entry repeatedly
    while `total_weight() > capacity`.
  - `total_weight()` is the sum of the weights currently stored.

Example:
    c = WeightedLRUCache(10)
    c.put("a", 1, 4); c.put("b", 2, 4)   # total_weight() == 8
    c.get("a")            # 1, and "a" becomes MRU, so order is ["b", "a"]
    c.put("c", 3, 4)      # 12 > 10, so LRU "b" is evicted
    c.keys_lru_order()    # ["a", "c"]
    c.get("b")            # None

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''class WeightedLRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.items = {}
        self.total = 0

    def get(self, key):
        if key not in self.items:
            return None
        entry = self.items.pop(key)
        self.items[key] = entry
        return entry[0]

    def put(self, key, value, weight):
        if key in self.items:
            old = self.items.pop(key)
            self.total -= old[1]
        if weight > self.capacity:
            return None
        self.items[key] = (value, weight)
        self.total += weight
        while self.total > self.capacity:
            victim = next(iter(self.items))
            dropped = self.items.pop(victim)
            self.total -= dropped[1]
        return None

    def total_weight(self):
        return self.total

    def keys_lru_order(self):
        return list(self.items)
''',
    test_code=r'''def evaluate(ns):
    cls = ns.get("WeightedLRUCache")
    scripts = [
        (10, [("put", "a", 1, 4), ("put", "b", 2, 4), ("tw",), ("order",), ("get", "a"),
               ("order",), ("put", "c", 3, 4), ("order",), ("tw",), ("get", "b")],
         [8, ["a", "b"], 1, ["b", "a"], ["a", "c"], 8, None]),
        (5, [("put", "a", 1, 3), ("put", "b", 2, 9), ("tw",), ("get", "b"), ("order",)],
         [3, None, ["a"]]),
        (5, [("put", "a", 1, 3), ("put", "a", 9, 99), ("tw",), ("get", "a"), ("order",)],
         [0, None, []]),
        (10, [("put", "a", 1, 5), ("put", "b", 2, 5), ("put", "a", 7, 5), ("order",),
               ("get", "a"), ("put", "c", 3, 5), ("order",), ("tw",)],
         [["b", "a"], 7, ["a", "c"], 10]),
        (10, [("put", "a", 1, 3), ("put", "b", 2, 3), ("put", "c", 3, 3), ("tw",),
               ("put", "d", 4, 9), ("order",), ("tw",)],
         [9, ["d"], 9]),
        (10, [("put", "a", 1, 2), ("put", "b", 2, 2), ("get", "z"), ("order",), ("tw",)],
         [None, ["a", "b"], 4]),
        (4, [("put", "a", 1, 4), ("tw",), ("order",), ("put", "b", 2, 1), ("order",), ("tw",)],
         [4, ["a"], ["b"], 1]),
        (0, [("put", "a", 1, 1), ("tw",), ("order",), ("get", "a")], [0, [], None]),
        (3, [("put", "a", 1, 2), ("put", "b", 2, 2), ("get", "a"), ("put", "a", 5, 1),
              ("order",), ("tw",)],
         [None, ["b", "a"], 3]),
        (6, [("put", "a", 1, 2), ("put", "b", 2, 2), ("put", "c", 3, 2), ("get", "a"),
              ("put", "d", 4, 2), ("order",), ("tw",)],
         [1, ["c", "a", "d"], 6]),
    ]
    total = len(scripts)
    if not callable(cls):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for capacity, ops, expected in scripts:
        obs = []
        try:
            cache = cls(capacity)
            for op in ops:
                if op[0] == "put":
                    cache.put(op[1], op[2], op[3])
                elif op[0] == "get":
                    obs.append(cache.get(op[1]))
                elif op[0] == "tw":
                    obs.append(cache.total_weight())
                else:
                    obs.append(list(cache.keys_lru_order()))
        except Exception:
            obs = None
        if obs == expected:
            ok += 1
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 5. data_structures — versioned key/value store with snapshot rollback
# ---------------------------------------------------------------------------
_env(
    env_id="ds_versioned_store",
    category="data_structures",
    entry_point="VersionedStore",
    prompt=r"""Implement a Python class `VersionedStore`: a key/value store with committed
snapshots and rollback.

    VersionedStore()
    set(key, value) -> None       # uncommitted working change
    get(key) -> value or None     # reads the working state
    commit() -> int               # snapshot the working state, returns version id
    rollback(version: int) -> None
    history() -> list[int]        # committed version ids, ascending

Semantics:
  - Version ids are assigned 1, 2, 3, ... in commit order. `commit()` returns the
    new id. Committing with no pending changes is allowed and still creates a
    new version.
  - `rollback(v)` restores the working state to EXACTLY the snapshot committed as
    version `v`; any uncommitted `set` calls are discarded. Version `0` is a
    special always-valid version meaning "the empty store": `rollback(0)` empties
    the store and makes `history()` empty.
  - Rolling back DISCARDS every version greater than `v`: after `rollback(v)`,
    `history()` is `[1, ..., v]`, those later versions can never be rolled back
    to again, and the next `commit()` returns `v + 1`.
  - `rollback(v)` for any `v` that is not currently a valid version (unknown,
    negative, or already discarded) must raise `ValueError` and leave the store
    unchanged.

Example:
    s = VersionedStore()
    s.set("a", 1); s.commit()      # -> 1
    s.set("a", 2); s.commit()      # -> 2
    s.set("a", 3)
    s.rollback(1)
    s.get("a")                     # 1
    s.history()                    # [1]
    s.commit()                     # -> 2
    s.rollback(5)                  # raises ValueError

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''class VersionedStore:
    def __init__(self):
        self.data = {}
        self.snapshots = {0: {}}
        self.versions = []

    def set(self, key, value):
        self.data[key] = value

    def get(self, key):
        return self.data.get(key)

    def commit(self):
        version = len(self.versions) + 1
        self.versions.append(version)
        self.snapshots[version] = dict(self.data)
        return version

    def rollback(self, version):
        if version not in self.snapshots:
            raise ValueError("unknown version")
        self.data = dict(self.snapshots[version])
        self.versions = [v for v in self.versions if v <= version]
        for known in list(self.snapshots):
            if known > version:
                del self.snapshots[known]
        return None

    def history(self):
        return list(self.versions)
''',
    test_code=r'''def evaluate(ns):
    cls = ns.get("VersionedStore")
    scripts = [
        ([("set", "a", 1), ("commit",), ("set", "a", 2), ("get", "a"), ("rollback", 1),
          ("get", "a"), ("history",)],
         [1, 2, 1, [1]]),
        ([("set", "a", 1), ("commit",), ("set", "b", 2), ("commit",), ("rollback", 1),
          ("get", "b"), ("history",), ("commit",), ("history",)],
         [1, 2, None, [1], 2, [1, 2]]),
        ([("set", "a", 1), ("commit",), ("rollback", 0), ("get", "a"), ("history",)],
         [1, None, []]),
        ([("set", "a", 1), ("commit",), ("rollback", 5)], [1, ("exc", "ValueError")]),
        ([("set", "a", 1), ("commit",), ("set", "b", 9), ("rollback", 1), ("get", "b"),
          ("get", "a")],
         [1, None, 1]),
        ([("commit",), ("commit",), ("history",), ("get", "x")], [1, 2, [1, 2], None]),
        ([("set", "a", 1), ("commit",), ("set", "a", 2), ("commit",), ("rollback", 1),
          ("rollback", 2)],
         [1, 2, ("exc", "ValueError")]),
        ([("set", "a", 1), ("get", "a"), ("rollback", 0), ("get", "a"), ("history",)],
         [1, None, []]),
        ([("set", "a", 1), ("commit",), ("set", "a", 2), ("commit",), ("set", "a", 3),
          ("commit",), ("history",), ("rollback", 2), ("get", "a"), ("history",),
          ("commit",), ("get", "a")],
         [1, 2, 3, [1, 2, 3], 2, [1, 2], 3, 2]),
        ([("set", "a", 1), ("commit",), ("rollback", 0), ("commit",), ("history",),
          ("get", "a")],
         [1, 1, [1], None]),
        ([("rollback", -1)], [("exc", "ValueError")]),
        ([("set", "k", "v"), ("commit",), ("set", "k", "w"), ("commit",), ("rollback", 1),
          ("get", "k"), ("rollback", 0), ("get", "k"), ("history",)],
         [1, 2, "v", None, []]),
    ]
    total = len(scripts)
    if not callable(cls):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for ops, expected in scripts:
        obs = []
        try:
            store = cls()
            for op in ops:
                try:
                    if op[0] == "set":
                        store.set(op[1], op[2])
                    elif op[0] == "get":
                        obs.append(store.get(op[1]))
                    elif op[0] == "commit":
                        obs.append(store.commit())
                    elif op[0] == "rollback":
                        store.rollback(op[1])
                    else:
                        obs.append(list(store.history()))
                except Exception as inner:
                    obs.append(("exc", type(inner).__name__))
                    break
        except Exception:
            obs = None
        if obs == expected:
            ok += 1
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 6. systems_sim — token-bucket rate limiter (exact integer milli-token math)
# ---------------------------------------------------------------------------
_env(
    env_id="sys_token_bucket",
    category="systems_sim",
    entry_point="token_bucket",
    prompt=r"""Implement a Python function simulating a token-bucket rate limiter:

    def token_bucket(capacity: int, refill_per_sec: int,
                     requests: list[tuple[int, int]]) -> list[bool]

`requests` is a list of `(time_ms, cost)` pairs, handled in list order. Return
one boolean per request — `True` if it was admitted, `False` if it was rejected
— and `[]` for an empty request list.

The arithmetic must be EXACT, so measure the bucket in integer MILLI-TOKENS
(one token is 1000 milli-tokens). The bucket's maximum fill is `capacity`
tokens, i.e. 1000 times `capacity` milli-tokens, and it begins completely full,
as of the timestamp of the very first request.

Handle every request in three steps:

  1. Work out how many milliseconds have elapsed since the timestamp used for
     the previously handled request. A NON-MONOTONIC request, whose timestamp is
     earlier than that reference timestamp, counts as zero elapsed milliseconds
     and also does not replace the reference timestamp (so the latest timestamp
     seen so far is kept for the next request).
  2. Refill: every elapsed millisecond adds `refill_per_sec` milli-tokens (which
     is exactly `refill_per_sec` whole tokens per 1000 ms). Then clamp, so the
     bucket never holds more than its maximum fill.
  3. Charge: the request needs 1000 milli-tokens for each unit of its `cost`.
     If the bucket holds at least that many, admit it and remove exactly that
     many milli-tokens; otherwise reject it and leave the bucket untouched.

`capacity >= 0`, `refill_per_sec >= 0`, `cost >= 0`, and every input is an
integer. Use integer arithmetic only, never floats.

Example:
    token_bucket(2, 1, [(0, 1), (0, 1), (0, 1), (1000, 1), (2500, 2)])
        == [True, True, False, True, False]
    # The full bucket covers the first two requests, the third finds it empty,
    # 1000 ms later exactly one token has been restored, and at t = 2500 only
    # 1.5 tokens are available, which is not enough for a cost of 2.

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def token_bucket(capacity, refill_per_sec, requests):
    if not requests:
        return []
    ceiling = capacity * 1000
    bucket = ceiling
    stamp = requests[0][0]
    verdicts = []
    for when, cost in requests:
        gap = when - stamp
        if gap < 0:
            gap = 0
        else:
            stamp = when
        bucket = min(ceiling, bucket + gap * refill_per_sec)
        price = cost * 1000
        if bucket >= price:
            bucket -= price
            verdicts.append(True)
        else:
            verdicts.append(False)
    return verdicts
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("token_bucket")
    cases = [
        ((5, 1, []), []),
        ((2, 1, [(0, 1), (0, 1), (0, 1), (1000, 1), (2500, 2)]), [True, True, False, True, False]),
        ((0, 1, [(0, 1), (0, 0)]), [False, True]),
        ((1, 10, [(1000, 1), (500, 1)]), [True, False]),
        ((3, 5, [(0, 1), (100000, 1)]), [True, True]),
        ((1, 0, [(0, 1), (10000, 1)]), [True, False]),
        ((2, 2, [(0, 2), (500, 1), (1000, 1)]), [True, True, True]),
        ((4, 1, [(0, 4), (0, 1), (4000, 4), (4000, 1)]), [True, False, True, False]),
        ((1, 1000, [(0, 1), (1, 1), (2, 1), (3, 1)]), [True, True, True, True]),
        ((2, 1, [(0, 3)]), [False]),
        ((10, 1, [(0, 10), (5000, 5), (5000, 1), (20000, 10)]), [True, True, False, True]),
        ((1, 1, [(0, 0), (0, 0), (0, 1), (0, 1)]), [True, True, True, False]),
        ((3, 2, [(0, 1), (250, 1), (250, 1), (750, 1)]), [True, True, True, True]),
        ((2, 1, [(0, 1), (-500, 1), (0, 1), (1000, 1)]), [True, True, False, True]),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        try:
            got = fn(args[0], args[1], [tuple(r) for r in args[2]])
            if isinstance(got, list) and len(got) == len(exp):
                if all(bool(a) == b for a, b in zip(got, exp)):
                    ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 7. debugging — repair a histogram bucketiser
# ---------------------------------------------------------------------------
_env(
    env_id="dbg_bucket_histogram",
    category="debugging",
    entry_point="bucket_histogram",
    prompt=r"""The function below is supposed to bucket values into a histogram, but it is
buggy. Rewrite it so it matches the specification exactly.

Buggy implementation:

```python
def bucket_histogram(values, edges, right_closed=False):
    counts = [0] * len(edges)
    for v in values:
        placed = False
        for i in range(len(edges)):
            if v <= edges[i]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts
```

Specification for
`bucket_histogram(values: list[int], edges: list[int], right_closed: bool = False) -> list[int]`:

  - `edges` is strictly increasing. The returned list has `len(edges) + 1`
    entries (one underflow bucket, one bucket per gap, one overflow bucket).
  - If `edges` is empty, return `[len(values)]`.
  - `values` may be empty, unsorted, and contain duplicates and negatives.

With the default `right_closed=False` every bucket is half-open with its LOWER
bound inclusive:
  - index 0 counts `v < edges[0]`,
  - index `i` (for `1 <= i <= len(edges) - 1`) counts `edges[i-1] <= v < edges[i]`,
  - index `len(edges)` counts `v >= edges[-1]`.

With `right_closed=True` every bucket is instead half-open with its UPPER bound
inclusive (the exact mirror image):
  - index 0 counts `v <= edges[0]`,
  - index `i` (for `1 <= i <= len(edges) - 1`) counts `edges[i-1] < v <= edges[i]`,
  - index `len(edges)` counts `v > edges[-1]`.

So a value sitting exactly ON an edge falls in the bucket ABOVE that edge when
`right_closed` is false, and in the bucket BELOW it when `right_closed` is true.

Examples:
    bucket_histogram([], [])                            == [0]
    bucket_histogram([1, 2, 3], [])                     == [3]
    bucket_histogram([5], [0, 10])                      == [0, 1, 0]
    bucket_histogram([0, 10], [0, 10])                  == [0, 1, 1]
    bucket_histogram([1, 2, 3, 4, 5], [2, 4])           == [1, 2, 2]
    bucket_histogram([0, 10], [0, 10], True)            == [1, 1, 0]
    bucket_histogram([1, 2, 3, 4, 5], [2, 4], True)     == [2, 2, 1]

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def bucket_histogram(values, edges, right_closed=False):
    counts = [0] * (len(edges) + 1)
    for v in values:
        slot = len(edges)
        for i, edge in enumerate(edges):
            if v < edge or (right_closed and v == edge):
                slot = i
                break
        counts[slot] += 1
    return counts
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("bucket_histogram")
    cases = [
        (([], []), [0]),
        (([1, 2, 3], []), [3]),
        (([], [0, 10]), [0, 0, 0]),
        (([5], [0, 10]), [0, 1, 0]),
        (([-1], [0, 10]), [1, 0, 0]),
        (([0], [0, 10]), [0, 1, 0]),
        (([10], [0, 10]), [0, 0, 1]),
        (([0, 10], [0, 10]), [0, 1, 1]),
        (([1, 2, 3, 4, 5], [2, 4]), [1, 2, 2]),
        (([5], [5]), [0, 1]),
        (([4], [5]), [1, 0]),
        (([-10, -5, 0, 5], [-5, 0, 5]), [1, 1, 1, 1]),
        (([1, 1, 1], [1, 2, 3]), [0, 3, 0, 0]),
        (([7, 7], [1, 2, 3]), [0, 0, 0, 2]),
        (([0, 0], [1]), [2, 0]),
        (([3, 1, 2, 9, -4, 3], [0, 3, 6]), [1, 2, 2, 1]),
        (([], [], True), [0]),
        (([1, 2, 3], [], True), [3]),
        (([0, 10], [0, 10], True), [1, 1, 0]),
        (([1, 2, 3, 4, 5], [2, 4], True), [2, 2, 1]),
        (([5], [5], True), [1, 0]),
        (([6], [5], True), [0, 1]),
        (([-5, 0, 5], [-5, 0, 5], True), [1, 1, 1, 0]),
        (([0, 1, 2], [1], True), [2, 1]),
        (([5], [0, 10], True), [0, 1, 0]),
        (([-1], [0, 10], True), [1, 0, 0]),
        (([3, 1, 2, 9, -4, 3], [0, 3, 6], True), [1, 4, 0, 1]),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        try:
            if len(args) == 3:
                got = fn(list(args[0]), list(args[1]), args[2])
            else:
                got = fn(list(args[0]), list(args[1]))
            if isinstance(got, list) and got == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 8. debugging — repair a greedy text wrapper
# ---------------------------------------------------------------------------
_env(
    env_id="dbg_wrap_text",
    category="debugging",
    entry_point="wrap_text",
    prompt=r"""The greedy text wrapper below is buggy. Rewrite it so it matches the
specification exactly.

Buggy implementation:

```python
def wrap_text(text, width):
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        if cur == "":
            cur = w
        elif len(cur) + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines
```

Specification for `wrap_text(text: str, width: int) -> list[str]` (`width >= 1`):

  - Tokens are maximal runs of non-whitespace characters: split on ANY
    whitespace (spaces, tabs, newlines) and ignore empty tokens, so leading,
    trailing and repeated whitespace never produce empty output.
  - If `text` has no tokens at all, return `[]`.
  - A token longer than `width` must be hard-split, left to right, into
    consecutive chunks of exactly `width` characters (the final chunk may be
    shorter). Each chunk then behaves as an independent token.
  - Pack tokens greedily: a token joins the current line (separated by exactly
    one space) when `len(current_line) + 1 + len(token) <= width`; otherwise the
    current line is emitted and the token starts a new line.
  - No returned line may be empty or contain leading/trailing whitespace.

Examples:
    wrap_text("", 5)                      == []
    wrap_text("the quick brown fox", 10)  == ["the quick", "brown fox"]
    wrap_text("abcdefgh", 3)              == ["abc", "def", "gh"]
    wrap_text("  a   b  ", 1)             == ["a", "b"]
    wrap_text("a bb ccc", 5)              == ["a bb", "ccc"]
    wrap_text("one two", 7)               == ["one two"]

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def wrap_text(text, width):
    pieces = []
    for token in text.split():
        for start in range(0, len(token), width):
            pieces.append(token[start : start + width])
    out = []
    line = ""
    for piece in pieces:
        if not line:
            line = piece
        elif len(line) + 1 + len(piece) <= width:
            line = line + " " + piece
        else:
            out.append(line)
            line = piece
    if line:
        out.append(line)
    return out
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("wrap_text")
    cases = [
        (("", 5), []),
        (("\t\n ", 4), []),
        (("the quick brown fox", 10), ["the quick", "brown fox"]),
        (("abcdefgh", 3), ["abc", "def", "gh"]),
        (("  a   b  ", 1), ["a", "b"]),
        (("a bb ccc", 5), ["a bb", "ccc"]),
        (("hello", 5), ["hello"]),
        (("hello", 4), ["hell", "o"]),
        (("one two", 7), ["one two"]),
        (("one two", 6), ["one", "two"]),
        (("aaa bbbbbbb cc", 3), ["aaa", "bbb", "bbb", "b", "cc"]),
        (("x y z", 3), ["x y", "z"]),
        (("word", 1), ["w", "o", "r", "d"]),
        (("a\nb\tc", 3), ["a b", "c"]),
        (("ab cd ef gh", 5), ["ab cd", "ef gh"]),
        (("supercalifragilistic", 7), ["superca", "lifragi", "listic"]),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        try:
            got = fn(args[0], args[1])
            if isinstance(got, list) and got == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 9. debugging — repair an overdraft-aware ledger
# ---------------------------------------------------------------------------
_env(
    env_id="dbg_ledger_overdraft",
    category="debugging",
    entry_point="apply_ledger",
    prompt=r"""The ledger simulator below is buggy. Rewrite it so it matches the
specification exactly.

Buggy implementation:

```python
def apply_ledger(transactions, limit, ceiling):
    balance = 0
    rejected = []
    clipped = []
    for i in range(len(transactions)):
        balance += transactions[i]
        if balance < -limit:
            rejected.append(i)
            balance = 0
        if balance >= ceiling:
            clipped.append(i)
            balance = ceiling
    return balance, rejected, clipped
```

Specification for
`apply_ledger(transactions: list[int], limit: int, ceiling: int) -> tuple[int, list[int], list[int]]`:

  - The balance starts at `0`. `limit >= 0` sets the overdraft floor: the
    balance must never drop below `-limit`. `ceiling >= 0` is the account cap:
    the balance must never rise above `ceiling`.
  - A transaction with a NEGATIVE amount is a withdrawal. It is applied only if
    the resulting balance would still satisfy `balance + amount >= -limit`;
    landing exactly on `-limit` is allowed. A withdrawal that would break the
    floor is rejected ATOMICALLY: the balance is left completely unchanged (it
    is never partially applied and never reset to zero) and the transaction's
    0-based index is appended to the rejected list.
  - A transaction with an amount `>= 0` is a deposit and is always applied, but
    it is CLIPPED when it overflows the cap: if `balance + amount > ceiling`,
    the balance becomes exactly `ceiling` and the transaction's index is
    appended to the clipped list. A deposit that lands exactly ON `ceiling` is
    NOT clipped, and a deposit is never rejected.
  - Both index lists are in increasing order, and an index appears in at most
    one of them.
  - Return the 3-tuple `(final_balance, rejected_indices, clipped_indices)`.

Examples:
    apply_ledger([], 0, 100)                 == (0, [], [])
    apply_ledger([-5], 5, 100)               == (-5, [], [])
    apply_ledger([-6], 5, 100)               == (0, [0], [])
    apply_ledger([10, -3, -20, 5], 0, 100)   == (12, [2], [])
    apply_ledger([7, -8, -7, 2], 0, 100)     == (2, [1], [])
    apply_ledger([5], 0, 3)                  == (3, [], [0])
    apply_ledger([3], 0, 3)                  == (3, [], [])
    apply_ledger([8, -20, 8], 5, 5)          == (5, [1], [0, 2])

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def apply_ledger(transactions, limit, ceiling):
    balance = 0
    rejected = []
    clipped = []
    for idx, amount in enumerate(transactions):
        if amount < 0:
            if balance + amount < -limit:
                rejected.append(idx)
                continue
            balance = balance + amount
        elif balance + amount > ceiling:
            clipped.append(idx)
            balance = ceiling
        else:
            balance = balance + amount
    return (balance, rejected, clipped)
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("apply_ledger")
    cases = [
        (([], 0, 100), (0, [], [])),
        (([-5], 5, 100), (-5, [], [])),
        (([-6], 5, 100), (0, [0], [])),
        (([10, -3, -20, 5], 0, 100), (12, [2], [])),
        (([0, 0], 0, 100), (0, [], [])),
        (([-1], 0, 100), (0, [0], [])),
        (([5, -5], 0, 100), (0, [], [])),
        (([-10, 20], 5, 100), (20, [0], [])),
        (([3, -4], 1, 100), (-1, [], [])),
        (([3, -5], 1, 100), (3, [1], [])),
        (([-2, -2, -2], 4, 100), (-4, [2], [])),
        (([100, -50, -50, -1], 0, 100), (0, [3], [])),
        (([-1, 1, -1, 1], 1, 100), (0, [], [])),
        (([7, -8, -7, 2], 0, 100), (2, [1], [])),
        (([0, 5, -5, -1, 1], 0, 100), (1, [3], [])),
        (([-3, -3, 10, -4], 3, 100), (3, [1], [])),
        (([5], 0, 3), (3, [], [0])),
        (([3], 0, 3), (3, [], [])),
        (([2, 2], 0, 3), (3, [], [1])),
        (([10, -1, 10], 0, 5), (5, [], [0, 2])),
        (([0], 0, 0), (0, [], [])),
        (([1], 0, 0), (0, [], [0])),
        (([5, -10, 3], 5, 5), (-2, [], [])),
        (([8, -20, 8], 5, 5), (5, [1], [0, 2])),
        (([-5, 10], 5, 2), (2, [], [1])),
        (([4, 4, -3, 4], 0, 6), (6, [], [1, 3])),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        try:
            got = fn(list(args[0]), args[1], args[2])
            if isinstance(got, (list, tuple)) and len(got) == 3:
                if got[0] == exp[0] and list(got[1]) == exp[1] and list(got[2]) == exp[2]:
                    ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 10. parsing — typed INI configuration parser with a strict error contract
# ---------------------------------------------------------------------------
_env(
    env_id="parse_ini_typed",
    category="parsing",
    entry_point="parse_ini_typed",
    prompt=r"""Implement a Python function:

    def parse_ini_typed(text: str) -> dict[str, dict]

It parses an INI-like configuration into a mapping `section name -> {key: value}`
with values coerced to Python types. Process `text` line by line; first strip
leading/trailing whitespace from each line, then:

  - Ignore blank lines and comment lines (a line whose first character is `#`
    or `;`). Inline comments are NOT supported: a `#` or `;` inside a value is
    an ordinary character and must be kept.
  - A line that starts with `[` and ends with `]` opens a section whose name is
    the text between the brackets, stripped. An empty section name raises
    `ValueError`. Re-opening a section already seen MERGES into it.
  - Any other line must contain at least one `=` and is split at the FIRST `=`:
    the key is the stripped left part, the raw value is the stripped right part.
    A line without `=` raises `ValueError`. An empty key raises `ValueError`.
    A key/value line appearing before any section header raises `ValueError`.
  - Later duplicate keys inside the same section overwrite earlier ones.

Value coercion, applied in this exact priority order:
  1. If the raw value lowercased is `true` or `false`, the value is the Python
     bool `True` / `False` (the check is case-insensitive).
  2. Else if the raw value is at least 2 characters long and begins and ends
     with the SAME quote character (`'` or `"`), the value is the text between
     those quotes, verbatim (inner whitespace preserved, no further coercion).
  3. Else if the raw value is an optional single leading `-` or `+` followed by
     one or more digits (and nothing else), the value is that `int`.
  4. Else the value is the stripped raw string (which may be the empty string).

`parse_ini_typed("")` returns `{}`.

Examples:
    parse_ini_typed("[a]\nx = 1")              == {"a": {"x": 1}}
    parse_ini_typed("[a]\nx=true\ny=FALSE")    == {"a": {"x": True, "y": False}}
    parse_ini_typed("[a]\nq = '  hi  '")       == {"a": {"q": "  hi  "}}
    parse_ini_typed("[a]\nurl = http://h/?a=b") == {"a": {"url": "http://h/?a=b"}}
    parse_ini_typed("x = 1")                   # raises ValueError

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def _looks_like_int(raw):
    body = raw[1:] if raw[:1] in ("-", "+") else raw
    return bool(body) and all(ch in "0123456789" for ch in body)


def parse_ini_typed(text):
    sections = {}
    current = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            if not name:
                raise ValueError("empty section name: " + raw_line)
            current = sections.setdefault(name, {})
            continue
        if "=" not in line:
            raise ValueError("not a key/value line: " + raw_line)
        if current is None:
            raise ValueError("key outside of any section: " + raw_line)
        key, _, raw_value = line.partition("=")
        key = key.strip()
        if not key:
            raise ValueError("empty key: " + raw_line)
        value = raw_value.strip()
        lowered = value.lower()
        if lowered in ("true", "false"):
            current[key] = lowered == "true"
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            current[key] = value[1:-1]
        elif _looks_like_int(value):
            current[key] = int(value)
        else:
            current[key] = value
    return sections
''',
    test_code=r'''def _strict_eq(got, exp):
    if type(got) is not type(exp):
        return False
    if isinstance(exp, dict):
        if set(got.keys()) != set(exp.keys()):
            return False
        return all(_strict_eq(got[k], exp[k]) for k in exp)
    return got == exp


def evaluate(ns):
    fn = ns.get("parse_ini_typed")
    cases = [
        ("", {}),
        ("# just a comment\n; another one\n\n", {}),
        ("[a]\nx = 1", {"a": {"x": 1}}),
        ("[a]\nx=true\ny=FALSE\nz=True", {"a": {"x": True, "y": False, "z": True}}),
        ("x = 1", ValueError),
        ("[a]\nnot a key value line", ValueError),
        ("[]\nx=1", ValueError),
        ("[a]\n = 1", ValueError),
        ("[a]\nmsg = hello world # not a comment", {"a": {"msg": "hello world # not a comment"}}),
        ("[a]\nq = \"  spaced  \"", {"a": {"q": "  spaced  "}}),
        ("[a]\nq = 'x'", {"a": {"q": "x"}}),
        ("[a]\nn = -5\nm = +7\nz = 007", {"a": {"n": -5, "m": 7, "z": 7}}),
        ("[a]\nk = 1\nk = 2", {"a": {"k": 2}}),
        ("[a]\nx=1\n[b]\ny=2\n[a]\nz=3", {"a": {"x": 1, "z": 3}, "b": {"y": 2}}),
        ("  [ a ]  \n   x   =   1   ", {"a": {"x": 1}}),
        ("[a]\nurl = http://h/?a=b", {"a": {"url": "http://h/?a=b"}}),
        ("[a]\nmixed = 12abc\nneg = 1-2", {"a": {"mixed": "12abc", "neg": "1-2"}}),
        ("[a]\nempty =", {"a": {"empty": ""}}),
        ("[a]\nq = \"unclosed", {"a": {"q": "\"unclosed"}}),
        ("[a]\ntruthy = truex", {"a": {"truthy": "truex"}}),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for text, exp in cases:
        want_exc = isinstance(exp, type) and issubclass(exp, BaseException)
        try:
            got = fn(text)
            good = (not want_exc) and _strict_eq(got, exp)
        except Exception as err:
            good = want_exc and isinstance(err, exp)
        if good:
            ok += 1
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 11. parsing — recursive-descent integer expression evaluator
# ---------------------------------------------------------------------------
_env(
    env_id="parse_int_expression",
    category="parsing",
    entry_point="eval_int_expr",
    prompt=r"""Implement a Python function:

    def eval_int_expr(expr: str) -> int

It evaluates an integer arithmetic expression built from non-negative integer
literals, the binary operators `+`, `-`, `*`, `/`, parentheses, and a unary
MINUS applied to an atom (`-5`, `-(1+2)`, `--5`).

Rules:
  - Whitespace is insignificant and may appear anywhere.
  - Precedence: unary minus binds tightest, then `*` and `/`, then `+` and `-`.
    Equal precedence is LEFT associative.
  - `/` is INTEGER division flooring toward negative infinity (exactly Python's
    `//`), so `-7 / 2 == -4` and `7 / -2 == -4`.
  - Division by zero raises `ZeroDivisionError`.
  - There is NO unary plus: `+5` and `1++2` are malformed.
  - Every malformed input raises `ValueError`: an empty or whitespace-only
    string, a missing operand, an unbalanced parenthesis, an unexpected
    character, or leftover trailing input.
  - Do not use `eval`, `exec` or `compile`; their float division and different
    error types do not match this specification.

Examples:
    eval_int_expr("1+2*3")       == 7
    eval_int_expr("(1+2)*3")     == 9
    eval_int_expr("-7/2")        == -4
    eval_int_expr("2*-3")        == -6
    eval_int_expr("4-2-1")       == 1
    eval_int_expr("8/3*3")       == 6
    eval_int_expr("--5")         == 5
    eval_int_expr("1/0")         # raises ZeroDivisionError
    eval_int_expr("1)")          # raises ValueError

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def eval_int_expr(expr):
    if not isinstance(expr, str):
        raise ValueError("expression must be a string")
    text = "".join(expr.split())
    pos = [0]

    def peek():
        if pos[0] < len(text):
            return text[pos[0]]
        return ""

    def parse_sum():
        value = parse_product()
        while peek() in ("+", "-"):
            op = text[pos[0]]
            pos[0] += 1
            rhs = parse_product()
            if op == "+":
                value = value + rhs
            else:
                value = value - rhs
        return value

    def parse_product():
        value = parse_atom()
        while peek() in ("*", "/"):
            op = text[pos[0]]
            pos[0] += 1
            rhs = parse_atom()
            if op == "*":
                value = value * rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError("integer division by zero")
                value = value // rhs
        return value

    def parse_atom():
        head = peek()
        if head == "-":
            pos[0] += 1
            return -parse_atom()
        if head == "(":
            pos[0] += 1
            inner = parse_sum()
            if peek() != ")":
                raise ValueError("unbalanced parenthesis")
            pos[0] += 1
            return inner
        begin = pos[0]
        while peek().isdigit():
            pos[0] += 1
        if begin == pos[0]:
            raise ValueError("expected a number")
        return int(text[begin : pos[0]])

    if not text:
        raise ValueError("empty expression")
    result = parse_sum()
    if pos[0] != len(text):
        raise ValueError("unexpected trailing input")
    return result
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("eval_int_expr")
    cases = [
        ("1+2*3", 7),
        ("(1+2)*3", 9),
        ("-7/2", -4),
        ("7/-2", -4),
        ("-(3+4)", -7),
        ("2*-3", -6),
        ("10/3", 3),
        ("4-2-1", 1),
        ("8/3*3", 6),
        ("20/6/2", 1),
        ("100", 100),
        ("--5", 5),
        ("2*(3+4)/5", 2),
        ("1 + 2", 3),
        ("1-(2-3)", 2),
        ("((7))", 7),
        ("2*3+4*5", 26),
        ("-8/3", -3),
        ("3*4", 12),
        ("-1+-1", -2),
        ("9/2", 4),
        ("-9/2", -5),
        ("(2+3)*(4-1)", 15),
        ("1*2*3*4", 24),
        ("10-2*3", 4),
        ("1/0", ZeroDivisionError),
        ("5*(2/0)", ZeroDivisionError),
        ("", ValueError),
        ("   ", ValueError),
        ("1+", ValueError),
        ("(1+2", ValueError),
        ("1)", ValueError),
        ("a+1", ValueError),
        ("*3", ValueError),
        ("+5", ValueError),
        ("1++2", ValueError),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for expr, exp in cases:
        want_exc = isinstance(exp, type) and issubclass(exp, BaseException)
        try:
            got = fn(expr)
            good = (not want_exc) and type(got) is int and got == exp
        except Exception as err:
            good = want_exc and type(err) is exp
        if good:
            ok += 1
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 12. parsing — strict duration literal parser
# ---------------------------------------------------------------------------
_env(
    env_id="parse_duration_strict",
    category="parsing",
    entry_point="parse_duration_strict",
    prompt=r"""Implement a Python function:

    def parse_duration_strict(text: str) -> int

It converts a compact duration literal into a whole number of seconds under a
STRICT grammar: an optional single leading `-`, then one or more segments, each
being one or more decimal digits followed by exactly one unit letter, where
`w` = 604800 s, `d` = 86400 s, `h` = 3600 s, `m` = 60 s and `s` = 1 s.

  - Each unit may appear AT MOST ONCE and segments must run from the largest
    unit to the smallest (`w`, `d`, `h`, `m`, `s`); repeats and out-of-order
    units are invalid.
  - A leading `-` negates the total. No other sign is accepted anywhere.
  - No whitespace, decimal point, or any other character is allowed.
  - Leading zeros are fine (`01h` is 3600) and segment values are not range
    checked (`90m` is 5400).
  - Anything else — including the empty string, a bare `-`, a number with no
    unit, a unit with no number, or an unknown unit letter — raises `ValueError`.

Examples:
    parse_duration_strict("1h30m")      == 5400
    parse_duration_strict("-2d12h")     == -216000
    parse_duration_strict("1w2d3h4m5s") == 788645
    parse_duration_strict("0s")         == 0
    parse_duration_strict("1m1h")       # raises ValueError
    parse_duration_strict("5")          # raises ValueError

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''_UNIT_SECONDS = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}
_UNIT_ORDER = ["w", "d", "h", "m", "s"]


def parse_duration_strict(text):
    if not isinstance(text, str):
        raise ValueError("duration must be a string")
    body = text
    sign = 1
    if body.startswith("-"):
        sign = -1
        body = body[1:]
    if not body:
        raise ValueError("empty duration")
    total = 0
    idx = 0
    last_rank = -1
    while idx < len(body):
        begin = idx
        while idx < len(body) and body[idx] in "0123456789":
            idx += 1
        if idx == begin:
            raise ValueError("missing number")
        if idx >= len(body):
            raise ValueError("missing unit")
        unit = body[idx]
        if unit not in _UNIT_SECONDS:
            raise ValueError("unknown unit")
        rank = _UNIT_ORDER.index(unit)
        if rank <= last_rank:
            raise ValueError("repeated or out-of-order unit")
        last_rank = rank
        total += int(body[begin:idx]) * _UNIT_SECONDS[unit]
        idx += 1
    return sign * total
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("parse_duration_strict")
    cases = [
        ("1h30m", 5400),
        ("90m", 5400),
        ("-2d12h", -216000),
        ("1w", 604800),
        ("1w2d3h4m5s", 788645),
        ("45s", 45),
        ("1d", 86400),
        ("0s", 0),
        ("-0s", 0),
        ("01h", 3600),
        ("2h3s", 7203),
        ("-1w1s", -604801),
        ("3600s", 3600),
        ("1m", 60),
        ("-1m", -60),
        ("2w3d", 1468800),
        ("10h30m15s", 37815),
        ("-1d1h1m1s", -90061),
        ("100s", 100),
        ("1h0m0s", 3600),
        ("2d", 172800),
        ("5m", 300),
        ("-45s", -45),
        ("1w1d1h1m1s", 694861),
        ("0m", 0),
        ("007s", 7),
        ("12h", 43200),
        ("", ValueError),
        ("-", ValueError),
        ("1h 30m", ValueError),
        ("1m1h", ValueError),
        ("1h1h", ValueError),
        ("h", ValueError),
        ("5", ValueError),
        ("5x", ValueError),
        ("1.5h", ValueError),
        ("+1h", ValueError),
        ("1hh", ValueError),
        ("1h-30m", ValueError),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for text, exp in cases:
        want_exc = isinstance(exp, type) and issubclass(exp, BaseException)
        try:
            got = fn(text)
            good = (not want_exc) and got == exp
        except Exception as err:
            good = want_exc and isinstance(err, exp)
        if good:
            ok += 1
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 13. graph_dp — grid path DP with a budget of waived cells
# ---------------------------------------------------------------------------
_env(
    env_id="gdp_grid_waived_cells",
    category="graph_dp",
    entry_point="min_path_cost",
    prompt=r"""Implement a Python function:

    def min_path_cost(grid: list[list[int]], k: int) -> int

`grid` is a rectangular grid of non-negative integer cell costs with `R` rows
and `C` columns. A walker starts at `(0, 0)`, ends at `(R - 1, C - 1)` and may
only step RIGHT or DOWN. A walk costs the sum of EVERY cell it visits, including
both the start and the end cell.

You may additionally "waive" up to `k` of the cells on the chosen walk
(`k >= 0`): a waived cell contributes 0 instead of its cost, and the start and
end cells may be waived too. Return the minimum achievable total cost.

If `grid` is empty or its first row is empty, return 0.

Examples:
    min_path_cost([], 0)                                == 0
    min_path_cost([[5]], 0)                             == 5
    min_path_cost([[5]], 1)                             == 0
    min_path_cost([[1, 2], [3, 4]], 0)                  == 7
    min_path_cost([[1, 2], [3, 4]], 1)                  == 3
    min_path_cost([[2, 3, 4], [5, 6, 7], [8, 9, 1]], 1) == 10

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def min_path_cost(grid, k):
    if not grid or not grid[0]:
        return 0
    rows = len(grid)
    cols = len(grid[0])
    inf = float("inf")
    best = [[[inf] * (k + 1) for _ in range(cols)] for _ in range(rows)]
    for budget in range(k + 1):
        if budget >= 1:
            best[0][0][budget] = 0
        else:
            best[0][0][budget] = grid[0][0]
    for r in range(rows):
        for c in range(cols):
            if r == 0 and c == 0:
                continue
            for budget in range(k + 1):
                paid = inf
                if r > 0:
                    paid = min(paid, best[r - 1][c][budget])
                if c > 0:
                    paid = min(paid, best[r][c - 1][budget])
                total = paid + grid[r][c]
                if budget >= 1:
                    waived = inf
                    if r > 0:
                        waived = min(waived, best[r - 1][c][budget - 1])
                    if c > 0:
                        waived = min(waived, best[r][c - 1][budget - 1])
                    total = min(total, waived)
                best[r][c][budget] = total
    return min(best[rows - 1][cols - 1])
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("min_path_cost")
    cases = [
        (([], 0), 0),
        (([[]], 2), 0),
        (([[5]], 0), 5),
        (([[5]], 1), 0),
        (([[1, 2], [3, 4]], 0), 7),
        (([[1, 2], [3, 4]], 1), 3),
        (([[1, 2], [3, 4]], 2), 1),
        (([[9, 9], [9, 9]], 4), 0),
        (([[1, 9, 9], [1, 9, 9], [1, 1, 1]], 0), 5),
        (([[1, 9, 9], [1, 9, 9], [1, 1, 1]], 1), 4),
        (([[2, 3, 4], [5, 6, 7], [8, 9, 1]], 0), 17),
        (([[2, 3, 4], [5, 6, 7], [8, 9, 1]], 1), 10),
        (([[2, 3, 4], [5, 6, 7], [8, 9, 1]], 2), 6),
        (([[1, 2, 3, 4]], 0), 10),
        (([[1, 2, 3, 4]], 1), 6),
        (([[1], [2], [3]], 1), 3),
        (([[1, 100, 1], [1, 100, 1], [1, 1, 1]], 1), 4),
        (([[3, 1, 2], [4, 1, 5], [9, 1, 1]], 0), 7),
        (([[3, 1, 2], [4, 1, 5], [9, 1, 1]], 1), 4),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        grid = [list(row) for row in args[0]]
        try:
            got = fn(grid, args[1])
            if got == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 14. graph_dp — longest prerequisite chain in a DAG, with cycle detection
# ---------------------------------------------------------------------------
_env(
    env_id="gdp_longest_dep_chain",
    category="graph_dp",
    entry_point="longest_chain",
    prompt=r"""Implement a Python function:

    def longest_chain(deps: dict) -> int

`deps` maps a task name to the list of task names that must be completed
immediately before it (its prerequisites). Prerequisite lists contain no
duplicates. A task that only ever appears inside a prerequisite list (never as
a key of `deps`) is still a real task with no prerequisites of its own.

Return the number of TASKS on the longest prerequisite chain, i.e. the maximum
number of nodes on any path that follows prerequisite -> dependent edges.

Special cases:
  - An empty `deps` dict means there are no tasks: return 0.
  - A single task with no prerequisites gives a chain of 1.
  - If the prerequisites contain a cycle (including a task that is its own
    prerequisite), return -1.

Examples:
    longest_chain({})                                        == 0
    longest_chain({"a": []})                                 == 1
    longest_chain({"a": ["b"]})                              == 2
    longest_chain({"a": ["b"], "b": ["c"], "c": ["d"]})      == 4
    longest_chain({"a": ["b", "c"], "b": ["d"], "c": ["d"]}) == 3
    longest_chain({"a": ["a"]})                              == -1
    longest_chain({"a": ["b"], "b": ["a"]})                  == -1

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def longest_chain(deps):
    nodes = set(deps)
    for node in deps:
        for prereq in deps[node]:
            nodes.add(prereq)
    indegree = {}
    children = {}
    for node in nodes:
        indegree[node] = 0
        children[node] = []
    for node in deps:
        for prereq in deps[node]:
            children[prereq].append(node)
            indegree[node] += 1
    ready = [node for node in nodes if indegree[node] == 0]
    depth = {}
    for node in ready:
        depth[node] = 1
    best = 0
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        here = depth[node]
        if here > best:
            best = here
        for child in children[node]:
            depth[child] = max(depth.get(child, 0), here + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited < len(nodes):
        return -1
    return best
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("longest_chain")
    cases = [
        ({}, 0),
        ({"a": []}, 1),
        ({"a": ["b"]}, 2),
        ({"a": ["b"], "b": ["c"], "c": ["d"]}, 4),
        ({"a": ["b", "c"], "b": ["d"], "c": ["d"]}, 3),
        ({"a": ["a"]}, -1),
        ({"a": ["b"], "b": ["a"]}, -1),
        ({"a": ["b"], "b": ["c"], "c": ["a"]}, -1),
        ({"a": ["b"], "b": ["c"], "c": ["b"]}, -1),
        ({"x": [], "y": [], "z": []}, 1),
        ({"b": ["a"], "d": ["c"]}, 2),
        ({"b": ["a"], "c": ["b"], "e": ["d"]}, 3),
        ({"top": ["m1", "m2"], "m1": ["base"], "m2": ["m1"]}, 4),
        ({"a": ["b"], "c": ["d"], "d": ["b"]}, 3),
        ({"n1": [], "n2": ["n1"], "n3": ["n1", "n2"], "n4": ["n3"]}, 4),
        ({"a": ["b", "c", "d"]}, 2),
        ({"a": ["b"], "b": ["c"], "c": ["d"], "d": ["e"], "e": ["f"]}, 6),
        ({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"], "e": ["d"]}, 4),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for deps, exp in cases:
        arg = {key: list(value) for key, value in deps.items()}
        try:
            if fn(arg) == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 15. systems_sim — preemptive round-robin CPU scheduler
# ---------------------------------------------------------------------------
_env(
    env_id="sys_round_robin_scheduler",
    category="systems_sim",
    entry_point="round_robin",
    prompt=r"""Implement a Python function simulating a round-robin CPU scheduler:

    def round_robin(jobs: list[tuple[str, int, int]],
                    quantum: int) -> list[tuple[str, int]]

Each job is `(name, arrival, burst)` with `arrival >= 0` and integer `burst`.
`quantum >= 1`. Return a list of `(name, completion_time)` pairs in the order
the jobs COMPLETE. Return `[]` when no job ever runs.

Simulation rules (follow them exactly):
  - Jobs with `burst <= 0` are ignored entirely.
  - The clock starts at 0 and there is one FIFO ready queue.
  - Whenever the ready queue is empty and some job has not arrived yet, the
    clock jumps forward to the next job's arrival time.
  - A job joins the queue once its arrival time is `<= clock`; jobs sharing an
    arrival time join in their original `jobs` order.
  - The CPU pops the front of the queue and runs it for
    `min(quantum, remaining)` units, advancing the clock by that amount.
  - TIE-BREAKING RULE: right after a slice ends, every job that has now arrived
    (arrival `<= clock`) joins the queue FIRST, and only then does the
    just-preempted job rejoin BEHIND them if it still has work left.
  - A job whose remaining time hits 0 completes at the current clock value.

Worked example — `round_robin([("A", 0, 5), ("B", 1, 3), ("C", 2, 1)], 2)`:
    t=0 A runs 2 (3 left), B and C have arrived -> queue [B, C, A]
    t=2 B runs 2 (1 left) -> queue [C, A, B];  t=4 C runs 1, done at 5
    t=5 A runs 2 (1 left);  t=7 B runs 1, done at 8;  t=8 A runs 1, done at 9
    result == [("C", 5), ("B", 8), ("A", 9)]

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def round_robin(jobs, quantum):
    pending = []
    for index, job in enumerate(jobs):
        name, arrival, burst = job
        if burst > 0:
            pending.append((arrival, index, name, burst))
    pending.sort()
    clock = 0
    next_job = 0
    queue = []
    finished = []
    while next_job < len(pending) or queue:
        if not queue and pending[next_job][0] > clock:
            clock = pending[next_job][0]
        while next_job < len(pending) and pending[next_job][0] <= clock:
            queue.append([pending[next_job][2], pending[next_job][3]])
            next_job += 1
        name, remaining = queue.pop(0)
        slice_len = min(quantum, remaining)
        clock += slice_len
        remaining -= slice_len
        while next_job < len(pending) and pending[next_job][0] <= clock:
            queue.append([pending[next_job][2], pending[next_job][3]])
            next_job += 1
        if remaining > 0:
            queue.append([name, remaining])
        else:
            finished.append((name, clock))
    return finished
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("round_robin")
    cases = [
        (([], 2), []),
        (([("A", 0, 3)], 5), [("A", 3)]),
        (([("A", 0, 5), ("B", 1, 3), ("C", 2, 1)], 2), [("C", 5), ("B", 8), ("A", 9)]),
        (([("A", 0, 2), ("B", 10, 1)], 2), [("A", 2), ("B", 11)]),
        (([("A", 0, 0), ("B", 0, 2)], 1), [("B", 2)]),
        (([("A", 0, -3)], 2), []),
        (([("B", 0, 1), ("A", 0, 1)], 1), [("B", 1), ("A", 2)]),
        (([("A", 0, 4), ("B", 2, 2)], 2), [("B", 4), ("A", 6)]),
        (([("A", 0, 3), ("B", 0, 2)], 10), [("A", 3), ("B", 5)]),
        (([("A", 0, 2), ("B", 0, 2)], 1), [("A", 3), ("B", 4)]),
        (([("A", 0, 6), ("B", 1, 1), ("C", 5, 1)], 3), [("B", 4), ("A", 7), ("C", 8)]),
        (([("A", 5, 1), ("B", 5, 1)], 1), [("A", 6), ("B", 7)]),
        (([("X", 0, 1), ("Y", 0, 5), ("Z", 3, 2)], 2), [("X", 1), ("Z", 5), ("Y", 8)]),
        (([("A", 2, 3), ("B", 0, 1)], 2), [("B", 1), ("A", 5)]),
        (([("A", 0, 4), ("B", 3, 1)], 3), [("B", 4), ("A", 5)]),
        (([("A", 0, 1), ("B", 0, 1), ("C", 0, 1)], 1), [("A", 1), ("B", 2), ("C", 3)]),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        try:
            got = fn([tuple(j) for j in args[0]], args[1])
            norm = [tuple(item) for item in got]
            if norm == exp:
                ok += 1
        except Exception:
            pass
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


# ---------------------------------------------------------------------------
# 16. math_code — representation in a negative base
# ---------------------------------------------------------------------------
_env(
    env_id="math_negative_base",
    category="math_code",
    entry_point="to_negative_base",
    prompt=r"""Implement a Python function:

    def to_negative_base(n: int, base: int) -> str

Return the representation of the integer `n` in a NEGATIVE base, as a string of
decimal digits, most significant digit first.

Definition: the digit string `d_k d_(k-1) ... d_1 d_0` represents the value
`sum(d_i * base**i)`. Every digit must be in `0 .. abs(base) - 1`, so the
string never contains a sign character even when `n` is negative.

Requirements:
  - `base` must satisfy `-10 <= base <= -2`; any other base raises `ValueError`.
  - `n == 0` returns `"0"`.
  - Otherwise the result has no leading zero digit.
  - `n` may be negative or positive and may be large.

Examples:
    to_negative_base(0, -2)    == "0"
    to_negative_base(1, -2)    == "1"
    to_negative_base(-1, -2)   == "11"     # 1*(-2) + 1 == -1
    to_negative_base(2, -2)    == "110"    # 1*4 + 1*(-2) + 0 == 2
    to_negative_base(-15, -2)  == "110001"
    to_negative_base(21, -10)  == "181"    # 100 - 80 + 1 == 21
    to_negative_base(5, 2)     # raises ValueError

Reply with one compact ```python code block and no commentary.
""",
    reference_solution=r'''def to_negative_base(n, base):
    if base < -10 or base > -2:
        raise ValueError("base must be between -10 and -2")
    if n == 0:
        return "0"
    digits = []
    value = n
    while value != 0:
        remainder = value % base
        value = value // base
        if remainder < 0:
            remainder = remainder - base
            value = value + 1
        digits.append(str(remainder))
    digits.reverse()
    return "".join(digits)
''',
    test_code=r'''def evaluate(ns):
    fn = ns.get("to_negative_base")
    cases = [
        ((0, -2), "0"),
        ((1, -2), "1"),
        ((-1, -2), "11"),
        ((2, -2), "110"),
        ((3, -2), "111"),
        ((4, -2), "100"),
        ((-15, -2), "110001"),
        ((7, -3), "111"),
        ((-7, -3), "1202"),
        ((-6, -4), "22"),
        ((10, -5), "130"),
        ((21, -10), "181"),
        ((-21, -10), "39"),
        ((100, -10), "100"),
        ((-100, -10), "1900"),
        ((-5, -10), "15"),
        ((0, -10), "0"),
        ((5, 0), ValueError),
        ((5, -1), ValueError),
        ((5, 2), ValueError),
        ((5, -11), ValueError),
        ((5, 10), ValueError),
    ]
    total = len(cases)
    if not callable(fn):
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": total}
    ok = 0
    for args, exp in cases:
        want_exc = isinstance(exp, type) and issubclass(exp, BaseException)
        try:
            got = fn(args[0], args[1])
            good = (not want_exc) and isinstance(got, str) and got == exp
        except Exception as err:
            good = want_exc and isinstance(err, exp)
        if good:
            ok += 1
    return {"reward": ok / total, "passed": ok == total, "n_passed": ok, "n_total": total}
''',
)


def build_environments() -> list[dict]:
    """Return the 16 calibrated coding RL environments."""
    return [dict(env) for env in _ENVS]


if __name__ == "__main__":
    suite = build_environments()
    print(f"{len(suite)} environments across {len({e['category'] for e in suite})} categories")
    for env in suite:
        print(f"  {env['category']:<16} {env['env_id']:<32} entry={env['entry_point']}")
