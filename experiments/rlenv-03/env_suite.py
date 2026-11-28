"""Starter Coding RL Environment Suite — expand to 16 diverse, calibrated Python coding RL environments.

Each environment returned by `build_environments()` must be a dict with keys:
  - env_id: unique string identifier
  - category: task family (e.g. algorithms, data_structures, debugging, parsing, graph_dp, systems_sim, math_code)
  - prompt: clear specification with exact function/class signature, edge cases, and examples
  - entry_point: primary top-level function or class name
  - reference_solution: clean, self-contained reference Python code
  - test_code: self-contained Python code defining `def evaluate(ns: dict) -> dict` returning:
        {"reward": float in [0.0, 1.0], "passed": bool, "n_passed": int, "n_total": int}
"""

from __future__ import annotations


def build_environments() -> list[dict]:
    return [
        {
            "env_id": "starter_interval_union_length",
            "category": "algorithms",
            "entry_point": "union_length",
            "prompt": (
                "Implement a Python function `union_length(intervals: list[tuple[int, int]]) -> int`.\n"
                "Each tuple `(start, end)` represents a half-open integer interval `[start, end)`.\n"
                "Ignore invalid intervals where `end <= start`. Intervals may be unsorted, overlapping, or negative.\n"
                "Return the total integer length covered by the union of all valid intervals.\n"
                "Examples:\n"
                "- `union_length([(1, 5), (3, 8), (10, 12)]) == 9`\n"
                "- `union_length([(-5, -2), (-3, 1), (4, 4)]) == 6`\n"
            ),
            "reference_solution": (
                "def union_length(intervals):\n"
                "    valid = sorted((s, e) for s, e in intervals if e > s)\n"
                "    if not valid:\n"
                "        return 0\n"
                "    total = 0\n"
                "    cur_s, cur_e = valid[0]\n"
                "    for s, e in valid[1:]:\n"
                "        if s <= cur_e:\n"
                "            if e > cur_e:\n"
                "                cur_e = e\n"
                "        else:\n"
                "            total += cur_e - cur_s\n"
                "            cur_s, cur_e = s, e\n"
                "    total += cur_e - cur_s\n"
                "    return total\n"
            ),
            "test_code": (
                "def evaluate(ns):\n"
                "    fn = ns.get('union_length')\n"
                "    if not callable(fn):\n"
                "        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': 6}\n"
                "    cases = [\n"
                "        ([], 0),\n"
                "        ([(5, 2), (3, 3)], 0),\n"
                "        ([(1, 5), (3, 8), (10, 12)], 9),\n"
                "        ([(-5, -2), (-3, 1), (4, 4)], 6),\n"
                "        ([(10, 20), (1, 5), (5, 10), (12, 15)], 19),\n"
                "        ([(-100, 100), (-50, 50), (99, 101), (200, 250)], 251),\n"
                "        ([(0, 1), (2, 3), (4, 5)], 3),\n"
                "        ([(-10, -5), (-6, -1), (-2, 4)], 14),\n"
                "    ]\n"
                "    ok = 0\n"
                "    for inp, exp in cases:\n"
                "        try:\n"
                "            if fn(list(inp)) == exp:\n"
                "                ok += 1\n"
                "        except Exception:\n"
                "            pass\n"
                "    return {'reward': ok / len(cases), 'passed': ok == len(cases), 'n_passed': ok, 'n_total': len(cases)}\n"
            ),
        },
        {
            "env_id": "starter_rle_codec",
            "category": "parsing",
            "entry_point": "decode_rle",
            "prompt": (
                "Implement a Python function `decode_rle(s: str) -> str` that decodes a nested run-length encoded string.\n"
                "Syntax: `<k>[<subexpr>]` repeats `<subexpr>` `k` times (`k >= 1`, multi-digit allowed); plain ASCII letters pass through.\n"
                "Expressions may be nested arbitrarily.\n"
                "Examples:\n"
                "- `decode_rle('3[a2[c]]') == 'accaccacc'`\n"
                "- `decode_rle('2[ab]3[cd]ef') == 'ababcdcdcdef'`\n"
            ),
            "reference_solution": (
                "def decode_rle(s):\n"
                "    stack = []\n"
                "    cur = []\n"
                "    num = 0\n"
                "    for ch in s:\n"
                "        if ch.isdigit():\n"
                "            num = num * 10 + int(ch)\n"
                "        elif ch == '[':\n"
                "            stack.append((''.join(cur), num))\n"
                "            cur = []\n"
                "            num = 0\n"
                "        elif ch == ']':\n"
                "            prev, k = stack.pop()\n"
                "            cur = [prev + ''.join(cur) * k]\n"
                "        else:\n"
                "            cur.append(ch)\n"
                "    return ''.join(cur)\n"
            ),
            "test_code": (
                "def evaluate(ns):\n"
                "    fn = ns.get('decode_rle')\n"
                "    if not callable(fn):\n"
                "        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': 6}\n"
                "    cases = [\n"
                "        ('', ''),\n"
                "        ('abc', 'abc'),\n"
                "        ('3[a2[c]]', 'accaccacc'),\n"
                "        ('2[ab]3[cd]ef', 'ababcdcdcdef'),\n"
                "        ('10[a]2[b1[c]]', 'aaaaaaaaaabcbc'),\n"
                "        ('2[a2[b2[c]]]', 'abccbccabccbcc'),\n"
                "    ]\n"
                "    ok = 0\n"
                "    for inp, exp in cases:\n"
                "        try:\n"
                "            if fn(inp) == exp:\n"
                "                ok += 1\n"
                "        except Exception:\n"
                "            pass\n"
                "    return {'reward': ok / len(cases), 'passed': ok == len(cases), 'n_passed': ok, 'n_total': len(cases)}\n"
            ),
        },
    ]
