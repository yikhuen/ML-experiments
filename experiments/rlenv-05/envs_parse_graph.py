"""Parsing (2) and graph/DP (2) coding RL environments.

The parsing verifiers grade against oracles that are structurally independent of
the parser under test: an expression *tree* evaluator plus a precedence-aware
renderer, and a CSV *writer* used for round-trip checks.
"""

from __future__ import annotations

ENVS: list[dict] = [
    # ------------------------------------------------------------------ 9
    {
        "env_id": "parse_int_expression_eval",
        "category": "parsing",
        "entry_point": "eval_expr",
        "prompt": """Implement a Python function `eval_expr(s: str) -> int` that parses and evaluates an integer
arithmetic expression. Do not use `eval`, `exec`, `ast`, `compile`, or any similar dynamic
evaluation facility — write a real parser.

Grammar and semantics:
- Tokens: non-negative decimal integer literals (`0`, `42`, ...), the binary operators
  `+ - * /`, the unary operators `+` and `-`, and the parentheses `(` and `)`.
- Whitespace separates tokens and is otherwise ignored. It may not appear inside a number, so
  `'1 2'` is two integer tokens in a row and therefore malformed.
- Precedence, from loosest to tightest: binary `+ -`, then binary `* /`, then unary `+ -`,
  then parentheses. Binary operators of equal precedence are **left-associative**, so
  `10 - 2 - 3 == 5` and `8 / 3 / 2 == 1`.
- Unary signs may be stacked, and a unary sign may follow a binary operator:
  `--3 == 3`, `-+-3 == 3`, `1++2 == 3`, `1--3 == 4`, `2*-3 == -6`.
- `/` is integer division **truncated toward zero**, not Python's floor division:
  `7 / 2 == 3`, `-7 / 2 == -3`, `7 / -2 == -3`, `-7 / -2 == 3`, `-2 / 10 == 0`.
- Division by zero must raise `ZeroDivisionError`.
- A malformed expression must raise `ValueError`. Malformed means: an empty or whitespace-only
  string, an unknown character, unbalanced parentheses, an empty pair of parentheses, a missing
  operand (e.g. `'1+'`, `'*2'`, `'1+*2'`), or leftover tokens after one complete expression
  (e.g. `'1 2'`, `'1)'`, `'3 4 +'`).
- The result is an arbitrary-size Python `int`.

Examples:
- `eval_expr('1 + 2*3') == 7`
- `eval_expr('(1+2)*3') == 9`
- `eval_expr('-3 + +4') == 1`
- `eval_expr('2*-3') == -6`
- `eval_expr('-(2+3)*2') == -10`
- `eval_expr('8/3/2') == 1`
- `eval_expr('100/(3-3)')` raises `ZeroDivisionError`
- `eval_expr('(1+2')` raises `ValueError`
""",
        "reference_solution": r'''
def eval_expr(s):
    tokens = []
    index = 0
    while index < len(s):
        ch = s[index]
        if ch.isspace():
            index += 1
        elif '0' <= ch <= '9':
            end = index
            while end < len(s) and '0' <= s[end] <= '9':
                end += 1
            tokens.append(s[index:end])
            index = end
        elif ch in ('+', '-', '*', '/', '(', ')'):
            tokens.append(ch)
            index += 1
        else:
            raise ValueError('unknown character')

    spot = [0]

    def ahead():
        return tokens[spot[0]] if spot[0] < len(tokens) else ''

    def divided(a, b):
        if b == 0:
            raise ZeroDivisionError('division by zero')
        mag = abs(a) // abs(b)
        if (a < 0) != (b < 0):
            return -mag
        return mag

    def atom():
        tok = ahead()
        if tok == '(':
            spot[0] += 1
            inner = summation()
            if ahead() != ')':
                raise ValueError('unbalanced parenthesis')
            spot[0] += 1
            return inner
        if tok == '-' or tok == '+':
            spot[0] += 1
            inner = atom()
            if tok == '-':
                return -inner
            return inner
        if tok != '' and '0' <= tok[0] <= '9':
            spot[0] += 1
            return int(tok)
        raise ValueError('expected an operand')

    def product():
        value = atom()
        while ahead() == '*' or ahead() == '/':
            op = ahead()
            spot[0] += 1
            rhs = atom()
            if op == '*':
                value = value * rhs
            else:
                value = divided(value, rhs)
        return value

    def summation():
        value = product()
        while ahead() == '+' or ahead() == '-':
            op = ahead()
            spot[0] += 1
            rhs = product()
            if op == '+':
                value = value + rhs
            else:
                value = value - rhs
        return value

    total = summation()
    if spot[0] != len(tokens):
        raise ValueError('leftover tokens')
    return total
''',
        "test_code": r'''
import random
from fractions import Fraction

VALUE_CASES = [
    ('0', 0),
    ('42', 42),
    ('  7  ', 7),
    ('1+2', 3),
    ('1 + 2*3', 7),
    ('(1+2)*3', 9),
    ('-3 + +4', 1),
    ('2*-3', -6),
    ('-(2+3)*2', -10),
    ('10 - 2 - 3', 5),
    ('8/3/2', 1),
    ('--3', 3),
    ('-+-3', 3),
    ('1++2', 3),
    ('1--3', 4),
    ('1 - -3', 4),
    ('2*+3', 6),
    ('(-2)*(-3)', 6),
    ('7/2', 3),
    ('-7/2', -3),
    ('7/-2', -3),
    ('-7/-2', 3),
    ('-2/10', 0),
    ('2/10', 0),
    ('((((5))))', 5),
    ('1+2+3+4+5', 15),
    ('2*3*4', 24),
    ('100/3', 33),
    ('-100/3', -33),
    ('1-(2-(3-4))', -2),
    ('0*12345', 0),
    ('(((1+2)*(3+4))-5)/4', 4),
    ('999999999999999999*999999999999999999', 999999999999999998000000000000000001),
    ('-(-(-7))', -7),
    ('3*(-2)', -6),
    ('1+2*3-4/2', 5),
    ('(2+3)*(4-6)', -10),
    ('12/5*5', 10),
    ('7-8/3', 5),
]

VALUE_ERROR_CASES = [
    '',
    '   ',
    '1+',
    '*2',
    '/3',
    '1+*2',
    '(1+2',
    '1+2)',
    '()',
    '(2+())',
    '1 2',
    '3 4 +',
    '1$2',
    'abc',
    '2**3',
    '2//3',
    '(',
    ')',
    '1+2*',
    '[1+2]',
]

ZERO_DIV_CASES = [
    '1/0',
    '100/(3-3)',
    '5/(2*0)',
    '-4/0',
    '1+2/(1-1)',
    '8/(4/5)',
]


def _prec(node):
    kind = node[0]
    if kind == 'num':
        return 4
    if kind == 'neg':
        return 3
    if kind in ('*', '/'):
        return 2
    return 1


def _value(node):
    """Oracle: evaluate the expression tree directly (no parsing involved)."""
    kind = node[0]
    if kind == 'num':
        return node[1]
    if kind == 'neg':
        return -_value(node[1])
    left = _value(node[1])
    right = _value(node[2])
    if kind == '+':
        return left + right
    if kind == '-':
        return left - right
    if kind == '*':
        return left * right
    if right == 0:
        raise ZeroDivisionError('division by zero')
    return int(Fraction(left, right))


def _render(node, rng):
    kind = node[0]
    gap = ' ' if rng.random() < 0.25 else ''
    if kind == 'num':
        return str(node[1])
    if kind == 'neg':
        inner = _render(node[1], rng)
        if _prec(node[1]) <= 3:
            inner = '(' + inner + ')'
        return '-' + gap + inner
    own = _prec(node)
    left = _render(node[1], rng)
    if _prec(node[1]) < own:
        left = '(' + left + ')'
    right = _render(node[2], rng)
    if _prec(node[2]) <= own:
        right = '(' + right + ')'
    return left + gap + kind + gap + right


def _grow(rng, depth):
    if depth <= 0 or rng.random() < 0.34:
        if rng.random() < 0.2:
            return ('neg', ('num', rng.randint(0, 30)))
        return ('num', rng.randint(0, 30))
    op = rng.choice(['+', '-', '*', '/', 'neg'])
    if op == 'neg':
        return ('neg', _grow(rng, depth - 1))
    return (op, _grow(rng, depth - 1), _grow(rng, depth - 1))


def _random_cases():
    rng = random.Random(11223344)
    out = []
    attempts = 0
    while len(out) < 40 and attempts < 4000:
        attempts += 1
        tree = _grow(rng, rng.randint(1, 4))
        try:
            expected = _value(tree)
        except ZeroDivisionError:
            continue
        out.append((_render(tree, rng), expected))
    return out


def evaluate(ns):
    random_cases = _random_cases()
    total = len(VALUE_CASES) + len(VALUE_ERROR_CASES) + len(ZERO_DIV_CASES) + len(random_cases)
    fn = ns.get('eval_expr')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for text, expected in VALUE_CASES + random_cases:
        try:
            got = fn(text)
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    for text in VALUE_ERROR_CASES:
        try:
            fn(text)
        except ValueError:
            ok += 1
        except Exception:
            pass
    for text in ZERO_DIV_CASES:
        try:
            fn(text)
        except ZeroDivisionError:
            ok += 1
        except Exception:
            pass
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 10
    {
        "env_id": "parse_quoted_csv_table",
        "category": "parsing",
        "entry_point": "parse_csv",
        "prompt": '''Implement a Python function `parse_csv(text: str) -> list[list[str]]` that parses CSV text into
a list of records, each record being a list of field strings. Do not use the `csv` module — write
the scanner yourself.

Rules:
- `,` separates fields; `\\n` separates records. A `\\r` directly before a record-separating `\\n`
  is discarded (so `\\r\\n` also ends a record); a `\\r` anywhere else is an ordinary character.
- A field is **quoted** if its very first character is `"`. A quoted field ends at the next `"`
  that is not part of a doubled `""`; inside a quoted field, `""` means one literal `"`, and
  `,`, `\\n` and `\\r` are ordinary characters that belong to the field.
- Immediately after a closing `"` only `,`, a record separator, or the end of the input may follow.
  Anything else (e.g. `'"a"b'`) must raise `ValueError`.
- An unterminated quoted field (e.g. `'"a'`) must raise `ValueError`.
- In an **unquoted** field a `"` is just an ordinary character, so `'a"b'` is the field `a"b`.
- No whitespace is ever stripped: `' a , b '` has fields `' a '` and `' b '`.
- The empty input returns `[]`. A single record separator at the very end of the input does not
  create an extra empty record, but a blank line in the middle produces a record `['']`.

Examples:
- `parse_csv('a,b\\n1,2') == [['a', 'b'], ['1', '2']]`
- `parse_csv('a,"b,c",d') == [['a', 'b,c', 'd']]`
- `parse_csv('"he said ""hi"""') == [['he said "hi"']]`
- `parse_csv('x,\\n,y\\n') == [['x', ''], ['', 'y']]`
- `parse_csv('') == []`
- `parse_csv('\\n') == [['']]`
- `parse_csv('a\\n\\nb') == [['a'], [''], ['b']]`
- `parse_csv('a,"line1\\nline2",c') == [['a', 'line1\\nline2', 'c']]`
- `parse_csv('"a"b')` raises `ValueError`
''',
        "reference_solution": r'''
def parse_csv(text):
    if text == '':
        return []
    rows = []
    row = []
    field = []
    i = 0
    size = len(text)
    while True:
        if i >= size:
            row.append(''.join(field))
            rows.append(row)
            break
        ch = text[i]
        if ch == '"' and not field:
            i += 1
            while True:
                if i >= size:
                    raise ValueError('unterminated quoted field')
                if text[i] == '"':
                    if i + 1 < size and text[i + 1] == '"':
                        field.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                field.append(text[i])
                i += 1
            follower = text[i] if i < size else ''
            if follower == '\r' and i + 1 < size and text[i + 1] == '\n':
                follower = '\n'
                i += 1
            if follower not in ('', ',', '\n'):
                raise ValueError('junk after closing quote')
            if follower == ',':
                row.append(''.join(field))
                field = []
                i += 1
            elif follower == '\n':
                row.append(''.join(field))
                rows.append(row)
                row = []
                field = []
                i += 1
                if i >= size:
                    break
            continue
        if ch == ',':
            row.append(''.join(field))
            field = []
            i += 1
            continue
        if ch == '\n' or (ch == '\r' and i + 1 < size and text[i + 1] == '\n'):
            if ch == '\r':
                i += 1
            row.append(''.join(field))
            rows.append(row)
            row = []
            field = []
            i += 1
            if i >= size:
                break
            continue
        field.append(ch)
        i += 1
    return rows
''',
        "test_code": r'''
import random

VALUE_CASES = [
    ('', []),
    ('a', [['a']]),
    ('\n', [['']]),
    ('\n\n', [[''], ['']]),
    (',', [['', '']]),
    ('a,b\n1,2', [['a', 'b'], ['1', '2']]),
    ('a,b\n1,2\n', [['a', 'b'], ['1', '2']]),
    ('a,"b,c",d', [['a', 'b,c', 'd']]),
    ('"he said ""hi"""', [['he said "hi"']]),
    ('x,\n,y\n', [['x', ''], ['', 'y']]),
    ('a\n\nb', [['a'], [''], ['b']]),
    ('a,"line1\nline2",c', [['a', 'line1\nline2', 'c']]),
    ('a\r\nb', [['a'], ['b']]),
    ('a\r\nb\r\n', [['a'], ['b']]),
    ('a\rb', [['a\rb']]),
    ('a\r', [['a\r']]),
    ('a\rb\r\nc', [['a\rb'], ['c']]),
    ('"a"\r\n', [['a']]),
    ('"a\rb"', [['a\rb']]),
    ('"a"\r\n"b"', [['a'], ['b']]),
    (' a , b ', [[' a ', ' b ']]),
    ('a"b,c', [['a"b', 'c']]),
    ('a"",b', [['a""', 'b']]),
    ('""', [['']]),
    ('"",""', [['', '']]),
    ('"",\n', [['', '']]),
    ('""""', [['"']]),
    ('"a,b"', [['a,b']]),
    ('"a\n"', [['a\n']]),
    ('1,2,3,4,5', [['1', '2', '3', '4', '5']]),
    ('a,,b', [['a', '', 'b']]),
    (',a,', [['', 'a', '']]),
    ('"x",y,"z"', [['x', 'y', 'z']]),
    ('"multi\nline\nfield",after', [['multi\nline\nfield', 'after']]),
    ('end,', [['end', '']]),
    ('\n,', [[''], ['', '']]),
    ('"a""b""c"', [['a"b"c']]),
    ('tail\n\n', [['tail'], ['']]),
]

VALUE_ERROR_CASES = [
    '"a',
    '"a"b',
    '"a"\r',
    '"a"\rx',
    'x,"a"b',
    '"a""',
    '"a,b',
    '"a"x\nb',
    'a,"b"c,d',
    '"unterminated\n',
]


def _writer(rows):
    """Independent CSV writer used for round-trip checks."""
    lines = []
    for row in rows:
        cells = []
        for field in row:
            if (',' in field) or ('"' in field) or ('\n' in field) or ('\r' in field):
                cells.append('"' + field.replace('"', '""') + '"')
            else:
                cells.append(field)
        lines.append(','.join(cells))
    return '\n'.join(lines)


def _roundtrip_cases():
    rng = random.Random(55443322)
    pieces = ['a', 'b', 'z', ',', '"', '\n', ' ', '0', 'qq', '', '""', ',,']
    cases = []
    while len(cases) < 30:
        rows = []
        for _ in range(rng.randint(1, 4)):
            row = []
            for _ in range(rng.randint(1, 4)):
                row.append(''.join(rng.choice(pieces) for _ in range(rng.randint(0, 3))))
            rows.append(row)
        # A final record that is a single empty field is not recoverable from the text.
        if rows[-1] == ['']:
            continue
        cases.append((_writer(rows), rows))
    return cases


def evaluate(ns):
    roundtrip = _roundtrip_cases()
    total = len(VALUE_CASES) + len(VALUE_ERROR_CASES) + len(roundtrip)
    fn = ns.get('parse_csv')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for text, expected in VALUE_CASES + roundtrip:
        try:
            got = fn(text)
        except Exception:
            continue
        if not isinstance(got, list) or got != expected:
            continue
        shape_ok = all(isinstance(r, list) and all(type(c) is str for c in r) for r in got)
        if shape_ok:
            ok += 1
    for text in VALUE_ERROR_CASES:
        try:
            fn(text)
        except ValueError:
            ok += 1
        except Exception:
            pass
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 11
    {
        "env_id": "graph_bounded_hop_min_cost",
        "category": "graph_dp",
        "entry_point": "min_cost_walk",
        "prompt": """Implement a Python function
`min_cost_walk(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, min_edges: int, max_edges: int) -> int`.

You are given a directed weighted graph on nodes `0 .. n - 1`. Each edge is a tuple `(u, v, w)`
meaning a directed edge from `u` to `v` of weight `w`, with `w >= 0`. Parallel edges and self-loops
may appear.

Consider every **walk** from `src` to `dst` — a sequence of edges where each edge starts at the node
the previous one ended on. Nodes and edges may be revisited. Let `e` be the number of edges used.
Return the minimum total weight over all walks with `min_edges <= e <= max_edges`, or `-1` if no such
walk exists.

Rules:
- `0 <= src, dst < n`, `0 <= min_edges <= max_edges`, and `max_edges <= 300`.
- A walk of 0 edges is allowed when `src == dst` and `min_edges == 0`; its weight is 0.
- Because edge weights can be 0 and a hop count can be *forced* by `min_edges`, you cannot simply
  run plain Dijkstra — the number of edges used is part of the state.
- Your solution must run in O(max_edges * len(edges)) time.

Examples:
- `min_cost_walk(3, [(0,1,100),(1,2,100),(0,2,500)], 0, 2, 0, 1) == 500`
- `min_cost_walk(3, [(0,1,100),(1,2,100),(0,2,500)], 0, 2, 0, 2) == 200`
- `min_cost_walk(3, [(0,1,100),(1,2,100),(0,2,500)], 0, 2, 2, 2) == 200`
- `min_cost_walk(3, [(0,1,100),(1,2,100),(0,2,500)], 0, 2, 3, 4) == -1`
- `min_cost_walk(2, [(0,0,7),(0,1,1)], 0, 1, 2, 2) == 8`
- `min_cost_walk(2, [], 0, 0, 0, 5) == 0`
""",
        "reference_solution": r'''
def min_cost_walk(n, edges, src, dst, min_edges, max_edges):
    INF = float('inf')
    layer = [INF] * n
    layer[src] = 0
    best = INF
    if min_edges <= 0:
        best = layer[dst]
    for step in range(1, max_edges + 1):
        nxt = [INF] * n
        for u, v, w in edges:
            if layer[u] + w < nxt[v]:
                nxt[v] = layer[u] + w
        layer = nxt
        if step >= min_edges and layer[dst] < best:
            best = layer[dst]
    if best == INF:
        return -1
    return int(best)
''',
        "test_code": r'''
import itertools
import random


def _oracle(n, edges, src, dst, min_edges, max_edges):
    """Independent brute force: enumerate every edge sequence up to max_edges."""
    best = None
    if min_edges == 0 and src == dst:
        best = 0
    states = {(src, 0)}
    for depth in range(1, max_edges + 1):
        grown = set()
        for node, cost in states:
            for u, v, w in edges:
                if u == node:
                    grown.add((v, cost + w))
        states = grown
        if not states:
            break
        if depth >= min_edges:
            for node, cost in states:
                if node == dst and (best is None or cost < best):
                    best = cost
    return -1 if best is None else best


def _build_cases():
    base = [(0, 1, 100), (1, 2, 100), (0, 2, 500)]
    cases = [
        ((3, base, 0, 2, 0, 1), 500),
        ((3, base, 0, 2, 0, 2), 200),
        ((3, base, 0, 2, 2, 2), 200),
        ((3, base, 0, 2, 1, 1), 500),
        ((3, base, 0, 2, 3, 4), -1),
        ((2, [(0, 0, 7), (0, 1, 1)], 0, 1, 2, 2), 8),
        ((2, [], 0, 0, 0, 5), 0),
        ((2, [], 0, 0, 1, 5), -1),
        ((2, [], 0, 1, 0, 5), -1),
        ((1, [(0, 0, 0)], 0, 0, 3, 3), 0),
        ((1, [(0, 0, 2)], 0, 0, 0, 3), 0),
        ((1, [(0, 0, 2)], 0, 0, 1, 3), 2),
        ((3, [(0, 1, 0), (1, 2, 0), (2, 0, 0)], 0, 0, 1, 2), -1),
        ((3, [(0, 1, 0), (1, 2, 0), (2, 0, 0)], 0, 0, 3, 3), 0),
        ((4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 10)], 0, 3, 0, 1), 10),
        ((4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 10)], 0, 3, 0, 3), 3),
        ((3, [(0, 1, 5), (0, 1, 2), (1, 2, 1)], 0, 2, 0, 2), 3),
    ]
    rng = random.Random(97531246)
    for _ in range(40):
        n = rng.randint(1, 5)
        m = rng.randint(0, 7)
        edges = []
        for _ in range(m):
            edges.append((rng.randrange(n), rng.randrange(n), rng.randint(0, 9)))
        src = rng.randrange(n)
        dst = rng.randrange(n)
        lo = rng.randint(0, 3)
        hi = lo + rng.randint(0, 3)
        args = (n, edges, src, dst, lo, hi)
        cases.append((args, _oracle(*args)))
    # Larger instance: a long chain where the hop bound forces the longer route.
    chain = [(i, i + 1, 1) for i in range(60)]
    chain.append((0, 60, 500))
    cases.append(((61, chain, 0, 60, 0, 300), 60))
    cases.append(((61, chain, 0, 60, 0, 1), 500))
    cases.append(((61, chain, 0, 60, 61, 300), -1))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('min_cost_walk')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for (n, edges, src, dst, lo, hi), expected in cases:
        try:
            got = fn(n, list(edges), src, dst, lo, hi)
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 12
    {
        "env_id": "graph_dag_heaviest_path",
        "category": "graph_dp",
        "entry_point": "heaviest_path",
        "prompt": """Implement a Python function `heaviest_path(n: int, edges: list[tuple[int, int, int]]) -> int`.

You are given a directed graph on nodes `0 .. n - 1`; each edge is a tuple `(u, v, w)` meaning a
directed edge `u -> v` with integer weight `w`, which **may be negative**. Parallel edges are allowed.

- If the graph contains at least one directed cycle (a self-loop `(u, u, w)` counts), return `-1`.
- Otherwise return the maximum total weight over all directed paths in the graph. The path may start
  and end at any nodes. A path consisting of a single node and no edges has weight `0`, so the answer
  is never negative.
- `n >= 1`; `edges` may be empty.
- Your solution must run in O(n + len(edges)) time, so use a topological order rather than exploring
  paths one by one.

Examples:
- `heaviest_path(3, [(0,1,5),(1,2,7)]) == 12`
- `heaviest_path(3, []) == 0`
- `heaviest_path(2, [(0,1,-4)]) == 0`
- `heaviest_path(2, [(0,1,1),(1,0,1)]) == -1`
- `heaviest_path(1, [(0,0,3)]) == -1`
- `heaviest_path(4, [(0,1,3),(0,2,10),(2,3,1),(1,3,20)]) == 23`
- `heaviest_path(4, [(0,1,-1),(1,2,-1),(2,3,100)]) == 100`
""",
        "reference_solution": r'''
from collections import deque


def heaviest_path(n, edges):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v, w in edges:
        adj[u].append((v, w))
        indeg[v] += 1
    queue = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt, _w in adj[node]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(order) != n:
        return -1
    best = [0] * n
    answer = 0
    for node in reversed(order):
        local = 0
        for nxt, w in adj[node]:
            if w + best[nxt] > local:
                local = w + best[nxt]
        best[node] = local
        if local > answer:
            answer = local
    return answer
''',
        "test_code": r'''
import random


def _has_cycle(n, edges):
    """Independent cycle check: iterative DFS with colours."""
    adj = [[] for _ in range(n)]
    for u, v, _w in edges:
        adj[u].append(v)
    colour = [0] * n
    for root in range(n):
        if colour[root] != 0:
            continue
        stack = [(root, iter(adj[root]))]
        colour[root] = 1
        while stack:
            node, it = stack[-1]
            advanced = False
            for nxt in it:
                if colour[nxt] == 1:
                    return True
                if colour[nxt] == 0:
                    colour[nxt] = 1
                    stack.append((nxt, iter(adj[nxt])))
                    advanced = True
                    break
            if not advanced:
                colour[node] = 2
                stack.pop()
    return False


def _oracle(n, edges):
    """Independent brute force: DFS over every simple path."""
    if _has_cycle(n, edges):
        return -1
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    best = 0

    def walk(node, total, seen):
        nonlocal best
        if total > best:
            best = total
        for nxt, w in adj[node]:
            if nxt in seen:
                continue
            seen.add(nxt)
            walk(nxt, total + w, seen)
            seen.remove(nxt)

    for start in range(n):
        walk(start, 0, {start})
    return best


def _build_cases():
    fixed = [
        (3, [(0, 1, 5), (1, 2, 7)]),
        (3, []),
        (1, []),
        (2, [(0, 1, -4)]),
        (2, [(0, 1, 1), (1, 0, 1)]),
        (1, [(0, 0, 3)]),
        (1, [(0, 0, -3)]),
        (4, [(0, 1, 3), (0, 2, 10), (2, 3, 1), (1, 3, 20)]),
        (4, [(0, 1, -1), (1, 2, -1), (2, 3, 100)]),
        (4, [(0, 1, -1), (1, 2, -1), (2, 3, 1)]),
        (5, [(0, 1, 2), (1, 2, 2), (3, 4, 100)]),
        (3, [(0, 1, 4), (0, 1, 9), (1, 2, 1)]),
        (6, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (0, 5, 3)]),
        (4, [(1, 2, 5), (2, 3, 5), (3, 1, 5)]),
        (3, [(2, 1, 7), (1, 0, 7)]),
        (2, [(0, 1, 0)]),
        (5, [(0, 1, -5), (1, 2, -5), (2, 3, -5), (3, 4, -5)]),
    ]
    cases = [((n, edges), _oracle(n, edges)) for n, edges in fixed]
    rng = random.Random(86420975)
    for _ in range(45):
        n = rng.randint(1, 6)
        edges = []
        for _ in range(rng.randint(0, 8)):
            u = rng.randrange(n)
            v = rng.randrange(n)
            edges.append((u, v, rng.randint(-6, 9)))
        cases.append(((n, edges), _oracle(n, edges)))
    # Guaranteed-acyclic random DAGs (u < v) so the DP branch is exercised a lot.
    for _ in range(25):
        n = rng.randint(2, 7)
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < 0.45:
                    edges.append((u, v, rng.randint(-6, 9)))
        cases.append(((n, edges), _oracle(n, edges)))
    # Large chain: needs the linear-time algorithm.
    big_edges = [(i, i + 1, 1) for i in range(20000)]
    cases.append(((20001, big_edges), 20000))
    big_cycle = [(i, (i + 1) % 20000, 1) for i in range(20000)]
    cases.append(((20000, big_cycle), -1))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('heaviest_path')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for (n, edges), expected in cases:
        try:
            got = fn(n, list(edges))
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
]
