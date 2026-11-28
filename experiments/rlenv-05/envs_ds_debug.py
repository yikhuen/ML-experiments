"""Data-structure (3) and debugging (2) coding RL environments.

The stateful data-structure verifiers replay deterministic *and* seeded random
operation sequences against an independently written model implementation, so a
candidate must match the full observable behaviour, not just a few spot values.
"""

from __future__ import annotations

ENVS: list[dict] = [
    # ------------------------------------------------------------------ 4
    {
        "env_id": "ds_ttl_lru_cache",
        "category": "data_structures",
        "entry_point": "TTLCache",
        "prompt": """Implement a Python class `TTLCache` that is an LRU cache with logical-time expiry.

```python
class TTLCache:
    def __init__(self, capacity: int, ttl: int) -> None: ...
    def put(self, key: str, value, now: int) -> None: ...
    def get(self, key: str, now: int): ...
    def size(self, now: int) -> int: ...
```

There is no real clock: every method receives the current logical time `now` as an int argument.
Across all calls on one instance, `now` never decreases. `capacity >= 1` and `ttl >= 1`.

Semantics:
- An entry whose stored timestamp is `t0` is **expired** as soon as `now - t0 >= ttl`
  (so with `ttl == 5` an entry stored at time 0 is still alive at `now == 4` and expired at `now == 5`).
- Every call must first drop all entries that are expired at the given `now`. Expired entries must
  behave exactly as if they had never been stored.
- `get(key, now)` returns the stored value, or `None` if the key is absent or expired.
  A successful `get` makes that entry the most-recently-used one but does **not** refresh its
  timestamp (no TTL extension). A failed `get` changes nothing.
- `put(key, value, now)` returns `None`. If the key is already present and alive, its value is
  overwritten, its timestamp is reset to `now`, and it becomes most-recently-used. Otherwise it is
  inserted as a new entry with timestamp `now` as the most-recently-used entry; if the cache already
  holds `capacity` alive entries, the least-recently-used alive entry is evicted first.
- `size(now)` returns the number of alive entries and does not change recency.
- Values are arbitrary non-`None` objects.

Example:
```python
c = TTLCache(2, 5)
c.put('a', 1, 0)
c.put('b', 2, 1)
c.get('a', 2)      # -> 1      ('a' becomes most-recently-used)
c.put('c', 3, 3)   # cache is full -> evicts least-recently-used 'b'
c.get('b', 3)      # -> None
c.size(3)          # -> 2
c.get('a', 5)      # -> None   (stored at 0, and 5 - 0 >= 5)
c.size(5)          # -> 1      (only 'c', stored at time 3)
```
""",
        "reference_solution": r'''
class TTLCache:
    def __init__(self, capacity, ttl):
        self.capacity = capacity
        self.ttl = ttl
        self.store = {}
        self.order = []

    def _expire(self, now):
        doomed = [k for k, rec in self.store.items() if now - rec[1] >= self.ttl]
        for key in doomed:
            del self.store[key]
            self.order.remove(key)

    def _bump(self, key):
        self.order.remove(key)
        self.order.append(key)

    def put(self, key, value, now):
        self._expire(now)
        if key in self.store:
            self.store[key] = (value, now)
            self._bump(key)
            return
        if len(self.store) >= self.capacity:
            victim = self.order.pop(0)
            del self.store[victim]
        self.store[key] = (value, now)
        self.order.append(key)
        return

    def get(self, key, now):
        self._expire(now)
        if key in self.store:
            self._bump(key)
        record = self.store.get(key)
        return record[0] if record is not None else None

    def size(self, now):
        self._expire(now)
        return len(self.store)
''',
        "test_code": r'''
import random


class _Model:
    """Independent model implementation used as the oracle."""

    def __init__(self, capacity, ttl):
        self.capacity = capacity
        self.ttl = ttl
        self.value = {}
        self.stamp = {}
        self.used = {}
        self.tick = 0

    def _sweep(self, now):
        for key in [k for k in self.value if now - self.stamp[k] >= self.ttl]:
            self.value.pop(key)
            self.stamp.pop(key)
            self.used.pop(key)

    def _mark(self, key):
        self.tick += 1
        self.used[key] = self.tick

    def put(self, key, value, now):
        self._sweep(now)
        if key not in self.value and len(self.value) >= self.capacity:
            victim = min(self.value, key=lambda k: self.used[k])
            self.value.pop(victim)
            self.stamp.pop(victim)
            self.used.pop(victim)
        self.value[key] = value
        self.stamp[key] = now
        self._mark(key)
        return None

    def get(self, key, now):
        self._sweep(now)
        if key not in self.value:
            return None
        self._mark(key)
        return self.value[key]

    def size(self, now):
        self._sweep(now)
        return len(self.value)


def _scripted():
    seqs = []
    seqs.append((2, 5, [
        ('put', 'a', 1, 0), ('put', 'b', 2, 1), ('get', 'a', 2), ('put', 'c', 3, 3),
        ('get', 'b', 3), ('size', 3), ('get', 'a', 5), ('size', 5), ('get', 'c', 7),
        ('size', 8), ('get', 'c', 8),
    ]))
    seqs.append((1, 1, [
        ('put', 'x', 9, 0), ('get', 'x', 0), ('get', 'x', 1), ('size', 1),
        ('put', 'y', 8, 1), ('get', 'y', 1), ('put', 'z', 7, 1), ('get', 'y', 1),
        ('get', 'z', 1), ('size', 2),
    ]))
    seqs.append((3, 4, [
        ('put', 'a', 1, 0), ('put', 'b', 2, 0), ('put', 'c', 3, 0), ('get', 'a', 1),
        ('put', 'd', 4, 1), ('get', 'b', 1), ('get', 'a', 1), ('get', 'c', 1),
        ('get', 'd', 1), ('size', 1), ('size', 4), ('put', 'e', 5, 4), ('size', 4),
        ('get', 'd', 4), ('get', 'e', 4),
    ]))
    seqs.append((2, 10, [
        ('put', 'k', 1, 0), ('put', 'k', 2, 3), ('get', 'k', 9), ('get', 'k', 12),
        ('get', 'k', 13), ('size', 13),
    ]))
    seqs.append((2, 3, [
        ('size', 0), ('get', 'nope', 0), ('put', 'a', 1, 0), ('put', 'b', 2, 1),
        ('put', 'c', 3, 3), ('size', 3), ('get', 'b', 3), ('get', 'c', 3),
        ('put', 'd', 4, 3), ('get', 'b', 3), ('size', 3),
    ]))
    seqs.append((4, 2, [
        ('put', 'a', 1, 0), ('get', 'a', 1), ('get', 'a', 2), ('put', 'a', 1, 2),
        ('get', 'a', 3), ('size', 3), ('size', 4),
    ]))
    rng = random.Random(90210777)
    keys = ['a', 'b', 'c', 'd', 'e']
    for _ in range(18):
        capacity = rng.randint(1, 4)
        ttl = rng.randint(1, 6)
        now = 0
        ops = []
        for _ in range(rng.randint(12, 26)):
            now += rng.choice([0, 0, 1, 1, 2, 3])
            pick = rng.random()
            key = rng.choice(keys)
            if pick < 0.45:
                ops.append(('put', key, rng.randint(1, 99), now))
            elif pick < 0.85:
                ops.append(('get', key, now))
            else:
                ops.append(('size', now))
        seqs.append((capacity, ttl, ops))
    return seqs


def _run(factory, capacity, ttl, ops):
    obj = factory(capacity, ttl)
    seen = []
    for op in ops:
        if op[0] == 'put':
            seen.append(obj.put(op[1], op[2], op[3]))
        elif op[0] == 'get':
            seen.append(obj.get(op[1], op[2]))
        else:
            seen.append(obj.size(op[1]))
    return seen


def evaluate(ns):
    seqs = _scripted()
    total = len(seqs)
    cls = ns.get('TTLCache')
    if cls is None:
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for capacity, ttl, ops in seqs:
        try:
            want = _run(_Model, capacity, ttl, ops)
            got = _run(cls, capacity, ttl, ops)
        except Exception:
            continue
        if got == want and all(type(a) is type(b) for a, b in zip(got, want)):
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 5
    {
        "env_id": "ds_versioned_kv_store",
        "category": "data_structures",
        "entry_point": "VersionedStore",
        "prompt": """Implement a Python class `VersionedStore`: a key/value store that keeps every historical
version so past states remain queryable.

```python
class VersionedStore:
    def __init__(self) -> None: ...
    def put(self, key: str, value) -> int: ...
    def delete(self, key: str) -> int: ...
    def get(self, key: str, version: int | None = None): ...
    def keys(self, version: int | None = None) -> list[str]: ...
```

Semantics:
- The instance owns one global version counter that starts at 0. Each `put` and each `delete`
  increments it by 1 and returns the new counter value, so the first operation returns 1.
- `delete(key)` records a tombstone for `key`. Deleting a key that is absent or already deleted is
  allowed: it still increments the counter and returns the new version.
- `get(key, version)` returns the value written by the newest record for `key` whose version is
  `<= version`. If that newest record is a tombstone, or `key` has no record at or before `version`,
  return `None`.
- `keys(version)` returns the sorted (ascending, plain `str` sort) list of keys that are alive at
  `version` — i.e. keys whose newest record at or before `version` is a `put`.
- For both readers, `version=None` means "as of the current counter". A `version` larger than the
  current counter is clamped to the current counter. A `version <= 0` means "before anything
  existed", so `get` returns `None` and `keys` returns `[]`.
- Stored values are never `None`. Keys are plain strings.
- Reads must not be slower than O(log m) in the number of records for the key (plus output size),
  so do not re-scan the whole history linearly per query.

Example:
```python
s = VersionedStore()
v1 = s.put('a', 10)    # 1
v2 = s.put('b', 20)    # 2
v3 = s.put('a', 11)    # 3
v4 = s.delete('b')     # 4
s.get('a')             # -> 11
s.get('a', v1)         # -> 10
s.get('b', v2)         # -> 20
s.get('b')             # -> None
s.keys()               # -> ['a']
s.keys(v2)             # -> ['a', 'b']
s.get('a', 0)          # -> None
s.keys(10 ** 9)        # -> ['a']
```
""",
        "reference_solution": r'''
import bisect


class VersionedStore:
    _GONE = object()

    def __init__(self):
        self.clock = 0
        self.history = {}

    def _record(self, key, payload):
        self.clock += 1
        self.history.setdefault(key, ([], []))
        stamps, payloads = self.history[key]
        stamps.append(self.clock)
        payloads.append(payload)
        return self.clock

    def put(self, key, value):
        return self._record(key, value)

    def delete(self, key):
        return self._record(key, VersionedStore._GONE)

    def _resolve(self, version):
        if version is None or version > self.clock:
            return self.clock
        return version

    def _lookup(self, key, version):
        entry = self.history.get(key)
        if entry is None:
            return VersionedStore._GONE
        stamps, payloads = entry
        pos = bisect.bisect_right(stamps, version)
        if pos == 0:
            return VersionedStore._GONE
        return payloads[pos - 1]

    def get(self, key, version=None):
        version = self._resolve(version)
        if version <= 0:
            return None
        found = self._lookup(key, version)
        if found is VersionedStore._GONE:
            return None
        return found

    def keys(self, version=None):
        version = self._resolve(version)
        if version <= 0:
            return []
        alive = []
        for key in self.history:
            if self._lookup(key, version) is not VersionedStore._GONE:
                alive.append(key)
        alive.sort()
        return alive
''',
        "test_code": r'''
import random


class _Model:
    """Independent oracle: replay the whole append-only log for every query."""

    def __init__(self):
        self.log = []

    def put(self, key, value):
        self.log.append((key, True, value))
        return len(self.log)

    def delete(self, key):
        self.log.append((key, False, None))
        return len(self.log)

    def _state(self, version):
        if version is None or version > len(self.log):
            version = len(self.log)
        live = {}
        if version <= 0:
            return live
        for key, alive, value in self.log[:version]:
            if alive:
                live[key] = value
            else:
                live.pop(key, None)
        return live

    def get(self, key, version=None):
        return self._state(version).get(key)

    def keys(self, version=None):
        return sorted(self._state(version).keys())


def _scripted():
    seqs = []
    seqs.append([
        ('put', 'a', 10), ('put', 'b', 20), ('put', 'a', 11), ('delete', 'b'),
        ('get', 'a', None), ('get', 'a', 1), ('get', 'b', 2), ('get', 'b', None),
        ('keys', None), ('keys', 2), ('get', 'a', 0), ('keys', 10 ** 9),
        ('get', 'zz', None), ('keys', 0), ('keys', -5), ('get', 'a', -1),
    ])
    seqs.append([
        ('delete', 'ghost'), ('keys', None), ('get', 'ghost', None), ('get', 'ghost', 1),
        ('put', 'ghost', 5), ('get', 'ghost', 1), ('get', 'ghost', 2), ('keys', 2),
        ('delete', 'ghost'), ('delete', 'ghost'), ('keys', None), ('get', 'ghost', 2),
        ('get', 'ghost', 3), ('get', 'ghost', 4),
    ])
    seqs.append([
        ('put', 'k', 1), ('put', 'k', 2), ('put', 'k', 3), ('put', 'k', 4),
        ('get', 'k', 1), ('get', 'k', 2), ('get', 'k', 3), ('get', 'k', 4),
        ('get', 'k', 5), ('delete', 'k'), ('get', 'k', 4), ('get', 'k', 5),
        ('keys', 4), ('keys', 5),
    ])
    seqs.append([
        ('put', 'b', 1), ('put', 'a', 2), ('put', 'c', 3), ('keys', None),
        ('delete', 'a'), ('keys', None), ('keys', 3), ('put', 'a', 9),
        ('keys', None), ('get', 'a', 4), ('get', 'a', 5), ('get', 'a', 2),
    ])
    seqs.append([
        ('put', 'x', 'hello'), ('put', 'y', [1, 2]), ('get', 'x', None),
        ('get', 'y', None), ('keys', None), ('delete', 'x'), ('keys', None),
        ('get', 'x', 1), ('get', 'y', 1),
    ])
    rng = random.Random(31415926)
    pool = ['a', 'b', 'c', 'd']
    for _ in range(18):
        ops = []
        writes = 0
        for _ in range(rng.randint(14, 30)):
            pick = rng.random()
            key = rng.choice(pool)
            if pick < 0.4:
                ops.append(('put', key, rng.randint(0, 999)))
                writes += 1
            elif pick < 0.55:
                ops.append(('delete', key))
                writes += 1
            elif pick < 0.8:
                ops.append(('get', key, rng.choice([None, rng.randint(-2, writes + 3)])))
            else:
                ops.append(('keys', rng.choice([None, rng.randint(-2, writes + 3)])))
        seqs.append(ops)
    return seqs


def _run(factory, ops):
    obj = factory()
    seen = []
    for op in ops:
        if op[0] == 'put':
            seen.append(obj.put(op[1], op[2]))
        elif op[0] == 'delete':
            seen.append(obj.delete(op[1]))
        elif op[0] == 'get':
            seen.append(obj.get(op[1], op[2]))
        else:
            seen.append(obj.keys(op[1]))
    return seen


def evaluate(ns):
    seqs = _scripted()
    total = len(seqs)
    cls = ns.get('VersionedStore')
    if cls is None:
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for ops in seqs:
        try:
            want = _run(_Model, ops)
            got = _run(cls, ops)
        except Exception:
            continue
        if got == want and all(type(a) is type(b) for a, b in zip(got, want)):
            ok += 1
    # Default-argument form must also work: keys()/get() with no version.
    try:
        obj = cls()
        obj.put('a', 1)
        obj.put('b', 2)
        obj.delete('a')
        extra_ok = obj.get('b') == 2 and obj.get('a') is None and obj.keys() == ['b']
    except Exception:
        extra_ok = False
    total += 1
    ok += 1 if extra_ok else 0
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 6
    {
        "env_id": "ds_weighted_autocomplete",
        "category": "data_structures",
        "entry_point": "Autocomplete",
        "prompt": """Implement a Python class `Autocomplete` that returns the best completions of a prefix.

```python
class Autocomplete:
    def __init__(self) -> None: ...
    def insert(self, word: str, weight: int) -> None: ...
    def remove(self, word: str) -> bool: ...
    def suggest(self, prefix: str, k: int) -> list[str]: ...
```

Semantics:
- `insert(word, weight)` stores `word` with the given weight. If `word` is already stored its weight
  is **replaced** (never summed). Returns `None`.
- `remove(word)` returns `True` if the word was stored (and removes it), `False` otherwise.
- `suggest(prefix, k)` returns a list of at most `k` stored words that start with `prefix`, ordered by
  weight **descending**; words of equal weight are ordered lexicographically **ascending**
  (plain `str` comparison). Return fewer than `k` words when fewer match, and `[]` when `k <= 0`.
- A word counts as a prefix of itself, and the empty prefix matches every stored word.
- Words are non-empty lowercase ASCII strings; weights are ints and may be negative or zero.

Example:
```python
ac = Autocomplete()
ac.insert('car', 5)
ac.insert('cart', 9)
ac.insert('carbon', 5)
ac.insert('dog', 11)
ac.suggest('car', 2)    # -> ['cart', 'car']      (weight 9 first, then 5 vs 5 broken by 'car' < 'carbon')
ac.suggest('car', 9)    # -> ['cart', 'car', 'carbon']
ac.suggest('', 2)       # -> ['dog', 'cart']
ac.suggest('z', 3)      # -> []
ac.suggest('car', 0)    # -> []
ac.insert('cart', 1)
ac.suggest('car', 3)    # -> ['car', 'carbon', 'cart']
ac.remove('car')        # -> True
ac.remove('car')        # -> False
ac.suggest('car', 3)    # -> ['carbon', 'cart']
```
""",
        "reference_solution": r'''
class _Node:
    __slots__ = ('kids', 'weight', 'here')

    def __init__(self):
        self.kids = {}
        self.weight = None
        self.here = False


class Autocomplete:
    def __init__(self):
        self.root = _Node()

    def _walk(self, word, create):
        node = self.root
        for ch in word:
            nxt = node.kids.get(ch)
            if nxt is None:
                if not create:
                    return None
                nxt = _Node()
                node.kids[ch] = nxt
            node = nxt
        return node

    def insert(self, word, weight):
        node = self._walk(word, True)
        node.here = True
        node.weight = weight
        return None

    def remove(self, word):
        node = self._walk(word, False)
        if node is None or not node.here:
            return False
        node.here = False
        node.weight = None
        return True

    def suggest(self, prefix, k):
        if k <= 0:
            return []
        start = self._walk(prefix, False)
        if start is None:
            return []
        found = []
        stack = [(start, prefix)]
        while stack:
            node, text = stack.pop()
            if node.here:
                found.append((-node.weight, text))
            for ch in sorted(node.kids, reverse=True):
                stack.append((node.kids[ch], text + ch))
        found.sort()
        return [text for _, text in found[:k]]
''',
        "test_code": r'''
import random


class _Model:
    """Independent oracle: flat dict plus explicit sort."""

    def __init__(self):
        self.table = {}

    def insert(self, word, weight):
        self.table[word] = weight
        return None

    def remove(self, word):
        if word in self.table:
            del self.table[word]
            return True
        return False

    def suggest(self, prefix, k):
        if k <= 0:
            return []
        hits = [w for w in self.table if w.startswith(prefix)]
        hits.sort(key=lambda w: (-self.table[w], w))
        return hits[:k]


def _scripted():
    seqs = []
    seqs.append([
        ('insert', 'car', 5), ('insert', 'cart', 9), ('insert', 'carbon', 5),
        ('insert', 'dog', 11), ('suggest', 'car', 2), ('suggest', 'car', 9),
        ('suggest', '', 2), ('suggest', 'z', 3), ('suggest', 'car', 0),
        ('insert', 'cart', 1), ('suggest', 'car', 3), ('remove', 'car'),
        ('remove', 'car'), ('suggest', 'car', 3), ('suggest', '', 99),
    ])
    seqs.append([
        ('suggest', '', 5), ('suggest', 'a', 1), ('remove', 'a'),
        ('insert', 'a', 0), ('suggest', 'a', 1), ('suggest', '', 1),
        ('insert', 'a', -4), ('insert', 'ab', -9), ('insert', 'abc', 0),
        ('suggest', 'a', 5), ('suggest', 'ab', 5), ('suggest', 'abcd', 5),
        ('remove', 'ab'), ('suggest', 'a', 5), ('suggest', 'a', -1),
    ])
    seqs.append([
        ('insert', 'aa', 3), ('insert', 'ab', 3), ('insert', 'ac', 3),
        ('insert', 'ad', 3), ('suggest', 'a', 2), ('suggest', 'a', 3),
        ('insert', 'ad', 4), ('suggest', 'a', 2), ('remove', 'aa'),
        ('suggest', 'a', 4), ('remove', 'zz'), ('suggest', 'a', 10),
    ])
    seqs.append([
        ('insert', 'x', -1), ('insert', 'xx', -2), ('insert', 'xxx', -3),
        ('suggest', 'x', 3), ('suggest', 'xx', 2), ('suggest', 'xxxx', 1),
        ('remove', 'xx'), ('suggest', 'x', 3), ('insert', 'xx', 100),
        ('suggest', 'x', 1), ('suggest', '', 2),
    ])
    rng = random.Random(606170809)
    letters = 'abc'
    for _ in range(16):
        words = []
        for _ in range(12):
            size = rng.randint(1, 4)
            words.append(''.join(rng.choice(letters) for _ in range(size)))
        ops = []
        for _ in range(rng.randint(18, 34)):
            pick = rng.random()
            word = rng.choice(words)
            if pick < 0.5:
                ops.append(('insert', word, rng.randint(-5, 15)))
            elif pick < 0.62:
                ops.append(('remove', word))
            else:
                prefix = word[:rng.randint(0, len(word))]
                ops.append(('suggest', prefix, rng.randint(0, 5)))
        seqs.append(ops)
    return seqs


def _run(factory, ops):
    obj = factory()
    seen = []
    for op in ops:
        if op[0] == 'insert':
            seen.append(obj.insert(op[1], op[2]))
        elif op[0] == 'remove':
            seen.append(obj.remove(op[1]))
        else:
            seen.append(obj.suggest(op[1], op[2]))
    return seen


def evaluate(ns):
    seqs = _scripted()
    total = len(seqs) + 1
    cls = ns.get('Autocomplete')
    if cls is None:
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for ops in seqs:
        try:
            want = _run(_Model, ops)
            got = _run(cls, ops)
        except Exception:
            continue
        if got == want and all(type(a) is type(b) for a, b in zip(got, want)):
            ok += 1
    # Scale check: 2000 words, many prefix queries.
    try:
        rng = random.Random(5150)
        words = {}
        obj = cls()
        model = _Model()
        for _ in range(2000):
            word = ''.join(rng.choice('abcde') for _ in range(rng.randint(1, 6)))
            weight = rng.randint(-50, 50)
            words[word] = weight
            obj.insert(word, weight)
            model.insert(word, weight)
        big_ok = True
        for _ in range(40):
            prefix = ''.join(rng.choice('abcde') for _ in range(rng.randint(0, 3)))
            k = rng.randint(1, 6)
            if obj.suggest(prefix, k) != model.suggest(prefix, k):
                big_ok = False
                break
    except Exception:
        big_ok = False
    ok += 1 if big_ok else 0
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 7
    {
        "env_id": "dbg_postfix_machine",
        "category": "debugging",
        "entry_point": "eval_postfix",
        "prompt": """The function below is supposed to evaluate an integer postfix (reverse-Polish) expression,
but it is buggy. **Find every bug and return a corrected, complete implementation** of
`eval_postfix(tokens: list[str]) -> int`.

```python
def eval_postfix(tokens):
    stack = []
    for t in tokens:
        if t in ('+', '-', '*', '/', '%'):
            a = stack.pop()
            b = stack.pop()
            if t == '+':
                stack.append(a + b)
            elif t == '-':
                stack.append(a - b)
            elif t == '*':
                stack.append(a * b)
            elif t == '/':
                stack.append(a // b)
            else:
                stack.append(a % b)
        else:
            stack.append(int(t))
    return stack[0]
```

Required behaviour:
- `tokens` is a list of strings. A token is either one of the operators `+ - * / %` or a decimal
  integer literal, optionally signed (e.g. `'7'`, `'-12'`, `'+3'`).
- Operators are binary and operate on the two most recent values: for operands pushed in the order
  `x` then `y`, the token `OP` must compute `x OP y` (so `['7', '3', '-']` is `7 - 3 == 4`).
- `/` is integer division **truncated toward zero**: `-7 / 2 == -3` and `7 / -2 == -3`
  (this is *not* Python's `//`).
- `%` is the remainder that matches that truncated division, i.e. it satisfies
  `x == (x / y) * y + (x % y)`, so the remainder takes the sign of the left operand:
  `-7 % 2 == -1` and `7 % -2 == 1` (this is *not* Python's `%`).
- Division or modulo by zero must raise `ZeroDivisionError`.
- A malformed input must raise `ValueError`. Malformed means: an empty token list, an unrecognised
  token (e.g. `'x'`, `'3.5'`, `''`), an operator with fewer than two values available, or more than
  one value left on the stack after all tokens are consumed.
- Return the single remaining int.

Examples:
- `eval_postfix(['7', '3', '-']) == 4`
- `eval_postfix(['2', '3', '4', '*', '+']) == 14`
- `eval_postfix(['-7', '2', '/']) == -3`
- `eval_postfix(['-7', '2', '%']) == -1`
- `eval_postfix(['7', '-2', '%']) == 1`
- `eval_postfix(['5'])` returns `5`; `eval_postfix(['5', '6'])` raises `ValueError`
""",
        "reference_solution": r'''
def _toward_zero(x, y):
    if y == 0:
        raise ZeroDivisionError('integer division by zero')
    magnitude = abs(x) // abs(y)
    if (x < 0) != (y < 0):
        return -magnitude
    return magnitude


def eval_postfix(tokens):
    operators = ('+', '-', '*', '/', '%')
    vals = []
    for item in tokens:
        if not isinstance(item, str):
            raise ValueError('non-string token')
        if item in operators:
            if len(vals) < 2:
                raise ValueError('operator without two operands')
            right = vals.pop()
            left = vals.pop()
            if item == '+':
                vals.append(left + right)
            elif item == '-':
                vals.append(left - right)
            elif item == '*':
                vals.append(left * right)
            elif item == '/':
                vals.append(_toward_zero(left, right))
            else:
                vals.append(left - _toward_zero(left, right) * right)
        else:
            stripped = item[1:] if item[:1] in ('+', '-') else item
            if not stripped.isdigit():
                raise ValueError('unrecognised token')
            vals.append(int(item))
    if len(vals) != 1:
        raise ValueError('expression does not reduce to one value')
    return vals[0]
''',
        "test_code": r'''
VALUE_CASES = [
    (['7', '3', '-'], 4),
    (['3', '7', '-'], -4),
    (['2', '3', '4', '*', '+'], 14),
    (['2', '3', '+', '4', '*'], 20),
    (['-7', '2', '/'], -3),
    (['7', '2', '/'], 3),
    (['7', '-2', '/'], -3),
    (['-7', '-2', '/'], 3),
    (['-7', '2', '%'], -1),
    (['7', '-2', '%'], 1),
    (['7', '2', '%'], 1),
    (['-7', '-2', '%'], -1),
    (['-8', '2', '/'], -4),
    (['-8', '2', '%'], 0),
    (['9', '1', '/'], 9),
    (['9', '1', '%'], 0),
    (['5'], 5),
    (['-5'], -5),
    (['+5'], 5),
    (['0', '0', '+'], 0),
    (['100', '20', '-', '4', '/'], 20),
    (['6', '4', '-', '3', '*', '5', '%'], 1),
    (['1', '2', '3', '4', '+', '+', '+'], 10),
    (['10', '3', '/', '3', '*'], 9),
    (['1000000000000', '3', '*'], 3000000000000),
    (['-1', '-1', '*'], 1),
    (['0', '5', '-'], -5),
    (['2', '10', '/'], 0),
    (['-2', '10', '/'], 0),
    (['-2', '10', '%'], -2),
]

VALUE_ERROR_CASES = [
    [],
    ['+'],
    ['3', '+'],
    ['3', '4', '+', '+'],
    ['5', '6'],
    ['1', '2', '3', '+'],
    ['x'],
    ['3.5'],
    [''],
    ['3', 'y', '+'],
    ['--3'],
    ['3', '4', '^'],
]

ZERO_DIV_CASES = [
    ['1', '0', '/'],
    ['1', '0', '%'],
    ['0', '0', '/'],
    ['-5', '0', '%'],
    ['4', '2', '2', '-', '/'],
]


def evaluate(ns):
    total = len(VALUE_CASES) + len(VALUE_ERROR_CASES) + len(ZERO_DIV_CASES)
    fn = ns.get('eval_postfix')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for tokens, expected in VALUE_CASES:
        try:
            got = fn(list(tokens))
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    for tokens in VALUE_ERROR_CASES:
        try:
            fn(list(tokens))
        except ValueError:
            ok += 1
        except Exception:
            pass
    for tokens in ZERO_DIV_CASES:
        try:
            fn(list(tokens))
        except ZeroDivisionError:
            ok += 1
        except Exception:
            pass
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 8
    {
        "env_id": "dbg_bidirectional_search_range",
        "category": "debugging",
        "entry_point": "search_range",
        "prompt": """The function below is supposed to locate the first and last index of `target` in a sorted
list, but it is buggy (it can loop forever, it mishandles missing targets, and it only considers one
sort direction). **Find every bug and return a corrected, complete implementation** of
`search_range(nums: list[int], target: int) -> tuple[int, int]`.

```python
def search_range(nums, target):
    lo, hi = 0, len(nums)
    first = -1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid
        elif nums[mid] > target:
            hi = mid
        else:
            first = mid
            hi = mid
    last = first
    while last + 1 < len(nums) and nums[last + 1] == target:
        last += 1
    return (first, last)
```

Required behaviour:
- `nums` is sorted, but it may be sorted either **non-decreasing** (ascending, e.g. `[1, 2, 2, 5]`)
  **or non-increasing** (descending, e.g. `[5, 2, 2, 1]`). Your implementation must handle both.
  A list where every element is equal, or a list of length 0 or 1, counts as ascending.
- Return the tuple `(first_index, last_index)` of the lowest and highest list index holding `target`.
  The two indices are plain list positions, so `first_index <= last_index` always.
- Return `(-1, -1)` if `target` does not occur, including for an empty list.
- Duplicates are common; the answer must span the whole run of equal values.
- Return a `tuple`, not a list.
- Each call must use binary search: O(log n) time per call, not a linear scan.

Examples:
- `search_range([5, 7, 7, 8, 8, 10], 8) == (3, 4)`
- `search_range([10, 8, 8, 7, 7, 5], 8) == (1, 2)`
- `search_range([5, 7, 7, 8, 8, 10], 6) == (-1, -1)`
- `search_range([], 1) == (-1, -1)`
- `search_range([2, 2, 2], 2) == (0, 2)`
- `search_range([9], 9) == (0, 0)`
""",
        "reference_solution": r'''
import bisect


def search_range(nums, target):
    size = len(nums)
    if size == 0:
        return (-1, -1)
    if nums[0] > nums[size - 1]:
        low, high = 0, size
        while low < high:
            middle = (low + high) // 2
            if nums[middle] > target:
                low = middle + 1
            else:
                high = middle
        begin = low
        low, high = begin, size
        while low < high:
            middle = (low + high) // 2
            if nums[middle] >= target:
                low = middle + 1
            else:
                high = middle
        stop = low
    else:
        begin = bisect.bisect_left(nums, target)
        stop = bisect.bisect_right(nums, target)
    if begin >= stop:
        return (-1, -1)
    return (begin, stop - 1)
''',
        "test_code": r'''
import random


def _oracle(nums, target):
    """Direction-agnostic linear oracle."""
    spots = [i for i, v in enumerate(nums) if v == target]
    if not spots:
        return (-1, -1)
    return (spots[0], spots[-1])


def _build_cases():
    fixed = [
        ([], 1),
        ([9], 9),
        ([9], 8),
        ([2, 2, 2], 2),
        ([2, 2, 2], 3),
        ([5, 7, 7, 8, 8, 10], 8),
        ([5, 7, 7, 8, 8, 10], 5),
        ([5, 7, 7, 8, 8, 10], 10),
        ([5, 7, 7, 8, 8, 10], 6),
        ([5, 7, 7, 8, 8, 10], 4),
        ([5, 7, 7, 8, 8, 10], 11),
        ([10, 8, 8, 7, 7, 5], 8),
        ([10, 8, 8, 7, 7, 5], 10),
        ([10, 8, 8, 7, 7, 5], 5),
        ([10, 8, 8, 7, 7, 5], 9),
        ([10, 8, 8, 7, 7, 5], 11),
        ([10, 8, 8, 7, 7, 5], 4),
        ([1, 2], 1),
        ([1, 2], 2),
        ([2, 1], 1),
        ([2, 1], 2),
        ([3, 3, 3, 1], 3),
        ([3, 3, 3, 1], 1),
        ([1, 3, 3, 3], 3),
        ([-5, -5, 0, 0, 0, 4], 0),
        ([4, 0, 0, 0, -5, -5], 0),
        ([0] * 7, 0),
    ]
    cases = [((list(nums), target), _oracle(nums, target)) for nums, target in fixed]
    rng = random.Random(24681012)
    for _ in range(50):
        size = rng.randint(0, 12)
        data = sorted(rng.randint(0, 6) for _ in range(size))
        if rng.random() < 0.5:
            data = data[::-1]
        target = rng.randint(-1, 7)
        cases.append(((list(data), target), _oracle(data, target)))
    # Bigger inputs: long runs of duplicates in both directions.
    asc = []
    for value in range(200):
        asc.extend([value] * 200)
    desc = asc[::-1]
    for target in (0, 1, 99, 198, 199, 200, -1):
        cases.append(((asc, target), _oracle(asc, target)))
        cases.append(((desc, target), _oracle(desc, target)))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('search_range')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for (nums, target), expected in cases:
        try:
            got = fn(nums, target)
        except Exception:
            continue
        if type(got) is tuple and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
]
