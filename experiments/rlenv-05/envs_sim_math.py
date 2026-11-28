"""Systems-simulation (2) and math-code (2) coding RL environments.

The scheduler verifier compares against a tick-by-tick oracle (the reference is
event-driven, so the two agree only if the specified ordering rules are honoured).
The number-theory verifiers use a closed-form oracle (Legendre via base-p digit
sums) and full property verification, both independent of the reference code.
"""

from __future__ import annotations

ENVS: list[dict] = [
    # ------------------------------------------------------------------ 13
    {
        "env_id": "sim_round_robin_scheduler",
        "category": "systems_sim",
        "entry_point": "simulate_rr",
        "prompt": """Implement a Python function
`simulate_rr(tasks: list[tuple[str, int, int]], quantum: int) -> list[tuple[str, int]]`
that simulates a single-CPU round-robin scheduler.

Each task is `(name, arrival, burst)`: a unique non-empty name, an arrival time `arrival >= 0`, and
a required CPU time `burst >= 1`. `quantum >= 1`. All times are integers.

Return the list of `(name, completion_time)` pairs **in completion order**.

Simulation rules — time advances in whole units, and at each integer time `t` the following happens
in exactly this order:
1. Every task whose `arrival == t` is appended to the back of the FIFO ready queue, in the order the
   tasks appear in the input list.
2. If a task was running and its quantum has just been used up at time `t` while it still has
   remaining burst, it is appended to the back of the ready queue **now** — i.e. after the tasks that
   arrived at time `t`.
3. If no task is running and the ready queue is non-empty, the task at the front of the queue is
   popped and starts running with a fresh quantum.
Then, if a task is running, it executes for one time unit (consuming one unit of burst and one unit
of its quantum) and `t` becomes `t + 1`.

Additional rules:
- A running task is never preempted by an arrival; only quantum exhaustion preempts it.
- The instant a task's remaining burst reaches 0 it completes; its completion time is the time at
  which that final unit finished, and it is not put back on the queue.
- If no task is running and the ready queue is empty, time jumps forward to the next arrival time.
- `tasks` may be empty, in which case return `[]`. The input list is not necessarily sorted by arrival.

Example: `simulate_rr([('a', 0, 5), ('b', 1, 3)], 2) == [('b', 7), ('a', 8)]`
- `a` runs during [0,2), `b` arrives at 1; at t=2 `a`'s quantum expires and it is queued behind `b`.
- `b` runs [2,4), then `a` runs [4,6), then `b` runs [6,7) and finishes with completion time 7.
- `a` then runs [7,8) and finishes with completion time 8.

Example: `simulate_rr([('x', 0, 1), ('y', 5, 2)], 3) == [('x', 1), ('y', 7)]` (the CPU idles during [1,5)).
""",
        "reference_solution": r'''
from collections import deque


def simulate_rr(tasks, quantum):
    sequence = sorted(range(len(tasks)), key=lambda i: (tasks[i][1], i))
    left = [task[2] for task in tasks]
    ready = deque()
    finished = []
    clock = 0
    cursor = 0
    while len(finished) < len(tasks):
        while cursor < len(sequence) and tasks[sequence[cursor]][1] <= clock:
            ready.append(sequence[cursor])
            cursor += 1
        if not ready:
            clock = tasks[sequence[cursor]][1]
            continue
        current = ready.popleft()
        chunk = quantum if quantum < left[current] else left[current]
        clock += chunk
        left[current] -= chunk
        while cursor < len(sequence) and tasks[sequence[cursor]][1] <= clock:
            ready.append(sequence[cursor])
            cursor += 1
        if left[current] == 0:
            finished.append((tasks[current][0], clock))
        else:
            ready.append(current)
    return finished
''',
        "test_code": r'''
import random


def _oracle(tasks, quantum):
    """Independent tick-by-tick simulation."""
    n = len(tasks)
    left = [task[2] for task in tasks]
    admitted = [False] * n
    ready = []
    finished = []
    running = None
    used = 0
    clock = 0
    while len(finished) < n:
        for i in range(n):
            if not admitted[i] and tasks[i][1] == clock:
                admitted[i] = True
                ready.append(i)
        if running is not None and used >= quantum and left[running] > 0:
            ready.append(running)
            running = None
            used = 0
        if running is None and ready:
            running = ready.pop(0)
            used = 0
        if running is None:
            upcoming = [tasks[i][1] for i in range(n) if not admitted[i]]
            if not upcoming:
                break
            clock = min(upcoming)
            continue
        left[running] -= 1
        used += 1
        clock += 1
        if left[running] == 0:
            finished.append((tasks[running][0], clock))
            running = None
            used = 0
    return finished


def _build_cases():
    fixed = [
        ([], 1),
        ([('a', 0, 5), ('b', 1, 3)], 2),
        ([('x', 0, 1), ('y', 5, 2)], 3),
        ([('solo', 0, 4)], 1),
        ([('solo', 7, 4)], 10),
        ([('a', 0, 3), ('b', 0, 3), ('c', 0, 3)], 1),
        ([('a', 0, 3), ('b', 0, 3), ('c', 0, 3)], 3),
        ([('a', 0, 3), ('b', 0, 3), ('c', 0, 3)], 100),
        ([('a', 0, 4), ('b', 2, 1)], 2),
        ([('a', 0, 4), ('b', 4, 1)], 2),
        ([('a', 0, 4), ('b', 2, 4), ('c', 2, 1)], 2),
        ([('late', 10, 2), ('early', 0, 2)], 1),
        ([('a', 0, 1), ('b', 1, 1), ('c', 2, 1), ('d', 3, 1)], 1),
        ([('a', 0, 6), ('b', 1, 1), ('c', 2, 1), ('d', 3, 1)], 3),
        ([('a', 5, 2), ('b', 5, 2), ('c', 5, 2)], 2),
        ([('a', 0, 2), ('b', 3, 2), ('c', 6, 2)], 2),
        ([('g', 0, 7), ('h', 0, 1)], 7),
        ([('g', 0, 7), ('h', 7, 1)], 7),
        ([('p', 0, 3), ('q', 3, 3), ('r', 3, 3)], 3),
        ([('a', 1, 1), ('b', 0, 1)], 4),
    ]
    cases = [((tasks, quantum), _oracle(tasks, quantum)) for tasks, quantum in fixed]
    rng = random.Random(13572468)
    names = ['t0', 't1', 't2', 't3', 't4', 't5']
    for _ in range(45):
        count = rng.randint(1, 6)
        tasks = []
        for i in range(count):
            tasks.append((names[i], rng.randint(0, 9), rng.randint(1, 7)))
        rng.shuffle(tasks)
        quantum = rng.randint(1, 4)
        cases.append(((tasks, quantum), _oracle(tasks, quantum)))
    # A longer run with bigger bursts.
    long_tasks = [('w' + str(i), i * 3, 10 + (i * 7) % 13) for i in range(8)]
    cases.append(((long_tasks, 4), _oracle(long_tasks, 4)))
    cases.append(((long_tasks, 1), _oracle(long_tasks, 1)))
    cases.append(((long_tasks, 50), _oracle(long_tasks, 50)))
    return cases


def evaluate(ns):
    cases = _build_cases()
    total = len(cases)
    fn = ns.get('simulate_rr')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for (tasks, quantum), expected in cases:
        try:
            got = fn(list(tasks), quantum)
        except Exception:
            continue
        if not isinstance(got, list) or len(got) != len(expected):
            continue
        shaped = True
        for item in got:
            if not isinstance(item, tuple) or len(item) != 2:
                shaped = False
                break
            if type(item[0]) is not str or type(item[1]) is not int:
                shaped = False
                break
        if shaped and [tuple(x) for x in got] == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 14
    {
        "env_id": "sim_stack_vm_interpreter",
        "category": "systems_sim",
        "entry_point": "run_vm",
        "prompt": """Implement a Python function `run_vm(program: list[str], inputs: list[int]) -> dict` that
interprets a tiny stack virtual machine.

`program` is a list of instruction strings; the instruction pointer starts at index 0. Each
instruction is a mnemonic, optionally followed by exactly one single space and one decimal integer
operand (an optional leading `+`/`-` is allowed, e.g. `'PUSH -4'`). Mnemonics are case-sensitive.

Instruction set (the stack holds ints; `pop b` then `pop a` means `b` was on top):
- `PUSH n` — push `n`.
- `POP` — pop one value and discard it.
- `DUP` — push a copy of the top value.
- `SWAP` — exchange the top two values.
- `ADD` / `SUB` / `MUL` / `DIV` — pop `b`, pop `a`, push `a + b` / `a - b` / `a * b` / `a / b`.
  `DIV` is integer division **truncated toward zero** (`-7 / 2 == -3`), not Python's `//`.
- `JMP t` — set the instruction pointer to `t`.
- `JZ t` — pop one value; if it equals 0 set the instruction pointer to `t`, otherwise fall through
  to the next instruction.
- `READ` — push the next not-yet-consumed element of `inputs`.
- `PRINT` — pop one value and append it to the output list.
- `HALT` — stop execution successfully.

Return a dict with exactly these keys:
- `'status'`: one of `'ok'`, `'div_zero'`, `'no_input'`, `'stack_underflow'`, `'bad_jump'`,
  `'bad_instruction'`, `'step_limit'`.
- `'output'`: the list of values appended by `PRINT`, in order.
- `'stack'`: the remaining stack, bottom element first.
- `'steps'`: how many instructions executed successfully.

Halting rules:
- `HALT` stops with `'ok'` and counts as an executed instruction.
- Falling off the end (the instruction pointer becomes exactly `len(program)`) stops with `'ok'`.
- An instruction needing more operands than the stack holds fails with `'stack_underflow'`.
- `DIV` by zero fails with `'div_zero'`.
- `READ` with no input left fails with `'no_input'`.
- For `JMP`/`JZ`, the target must satisfy `0 <= t < len(program)`; otherwise the instruction fails
  with `'bad_jump'`. The target is validated **before** `JZ` pops its value, so a `JZ` with an
  invalid target always fails regardless of the stack.
- An unknown mnemonic, a missing operand, a non-integer operand, or an unexpected extra operand
  fails with `'bad_instruction'`. This is only detected when that instruction is *executed*, so
  unreachable garbage is harmless.
- At most 10000 instructions may execute; if the program is still running after that, stop with
  `'step_limit'`.
- A **failing** instruction does not count as an executed step and leaves the stack, output and
  input cursor exactly as they were before it started.

Examples:
- `run_vm(['PUSH 2', 'PUSH 3', 'ADD', 'PRINT'], []) == {'status': 'ok', 'output': [5], 'stack': [], 'steps': 4}`
- `run_vm([], []) == {'status': 'ok', 'output': [], 'stack': [], 'steps': 0}`
- `run_vm(['PUSH 1', 'PUSH 0', 'DIV'], []) == {'status': 'div_zero', 'output': [], 'stack': [1, 0], 'steps': 2}`
- `run_vm(['JMP 0'], []) == {'status': 'step_limit', 'output': [], 'stack': [], 'steps': 10000}`
- `run_vm(['PUSH 1', 'HALT', 'PUSH 2'], []) == {'status': 'ok', 'output': [], 'stack': [1], 'steps': 2}`
""",
        "reference_solution": r'''
NULLARY = ('POP', 'DUP', 'SWAP', 'ADD', 'SUB', 'MUL', 'DIV', 'READ', 'PRINT', 'HALT')
UNARY = ('PUSH', 'JMP', 'JZ')
STEP_LIMIT = 10000


def _decode(line):
    """Return (mnemonic, operand); the mnemonic is None for a malformed instruction."""
    if not isinstance(line, str):
        return (None, None)
    parts = line.split(' ')
    head = parts[0]
    if head in UNARY:
        if len(parts) != 2:
            return (None, None)
        raw = parts[1]
        digits = raw[1:] if raw[:1] in ('+', '-') else raw
        if not digits.isdigit():
            return (None, None)
        return (head, int(raw))
    if head in NULLARY:
        if len(parts) != 1:
            return (None, None)
        return (head, None)
    return (None, None)


def run_vm(program, inputs):
    stack = []
    output = []
    pointer = 0
    steps = 0
    taken = 0
    size = len(program)

    def snapshot(status):
        return {'status': status, 'output': output, 'stack': stack, 'steps': steps}

    while True:
        if pointer == size:
            return snapshot('ok')
        if steps >= STEP_LIMIT:
            return snapshot('step_limit')
        name, arg = _decode(program[pointer])
        if name is None:
            return snapshot('bad_instruction')
        if name in ('JMP', 'JZ'):
            if arg < 0 or arg >= size:
                return snapshot('bad_jump')
            if name == 'JZ':
                if not stack:
                    return snapshot('stack_underflow')
                top = stack.pop()
                steps += 1
                pointer = arg if top == 0 else pointer + 1
            else:
                steps += 1
                pointer = arg
            continue
        if name == 'PUSH':
            stack.append(arg)
        elif name == 'POP':
            if not stack:
                return snapshot('stack_underflow')
            stack.pop()
        elif name == 'DUP':
            if not stack:
                return snapshot('stack_underflow')
            stack.append(stack[-1])
        elif name == 'SWAP':
            if len(stack) < 2:
                return snapshot('stack_underflow')
            stack[-1], stack[-2] = stack[-2], stack[-1]
        elif name in ('ADD', 'SUB', 'MUL', 'DIV'):
            if len(stack) < 2:
                return snapshot('stack_underflow')
            right = stack[-1]
            leftv = stack[-2]
            if name == 'DIV' and right == 0:
                return snapshot('div_zero')
            stack.pop()
            stack.pop()
            if name == 'ADD':
                stack.append(leftv + right)
            elif name == 'SUB':
                stack.append(leftv - right)
            elif name == 'MUL':
                stack.append(leftv * right)
            else:
                mag = abs(leftv) // abs(right)
                stack.append(-mag if (leftv < 0) != (right < 0) else mag)
        elif name == 'READ':
            if taken >= len(inputs):
                return snapshot('no_input')
            stack.append(inputs[taken])
            taken += 1
        elif name == 'PRINT':
            if not stack:
                return snapshot('stack_underflow')
            output.append(stack.pop())
        else:
            steps += 1
            return snapshot('ok')
        steps += 1
        pointer += 1
''',
        "test_code": r'''
CASES = [
    (['PUSH 2', 'PUSH 3', 'ADD', 'PRINT'], [], ('ok', [5], [], 4)),
    ([], [], ('ok', [], [], 0)),
    (['HALT'], [], ('ok', [], [], 1)),
    (['PUSH 1', 'HALT', 'PUSH 2'], [], ('ok', [], [1], 2)),
    (['READ', 'DUP', 'PRINT', 'JZ 5', 'HALT', 'PUSH 9', 'PRINT'], [0], ('ok', [0, 9], [], 6)),
    (['READ', 'DUP', 'PRINT', 'JZ 5', 'HALT', 'PUSH 9', 'PRINT'], [4], ('ok', [4], [], 5)),
    (['READ', 'PRINT'], [], ('no_input', [], [], 0)),
    (['READ', 'READ', 'ADD', 'PRINT'], [10, 20], ('ok', [30], [], 4)),
    (['READ', 'READ', 'ADD', 'PRINT'], [10], ('no_input', [], [10], 1)),
    (['PUSH 1', 'PUSH 0', 'DIV'], [], ('div_zero', [], [1, 0], 2)),
    (['PUSH 2', 'PUSH 0', 'DIV', 'PRINT'], [], ('div_zero', [], [2, 0], 2)),
    (['PUSH 7', 'PUSH 2', 'DIV', 'PRINT'], [], ('ok', [3], [], 4)),
    (['PUSH -7', 'PUSH 2', 'DIV', 'PRINT'], [], ('ok', [-3], [], 4)),
    (['PUSH 7', 'PUSH -2', 'DIV', 'PRINT'], [], ('ok', [-3], [], 4)),
    (['PUSH -9', 'PUSH -2', 'DIV', 'PRINT'], [], ('ok', [4], [], 4)),
    (['PUSH +5', 'PRINT'], [], ('ok', [5], [], 2)),
    (['PUSH 5', 'PUSH 3', 'SUB', 'PRINT'], [], ('ok', [2], [], 4)),
    (['PUSH 3', 'PUSH 5', 'SUB', 'PRINT'], [], ('ok', [-2], [], 4)),
    (['PUSH 6', 'PUSH 7', 'MUL', 'PRINT'], [], ('ok', [42], [], 4)),
    (['PUSH 1', 'PUSH 2', 'SWAP', 'PRINT', 'PRINT'], [], ('ok', [1, 2], [], 5)),
    (['POP'], [], ('stack_underflow', [], [], 0)),
    (['DUP'], [], ('stack_underflow', [], [], 0)),
    (['PRINT'], [], ('stack_underflow', [], [], 0)),
    (['PUSH 1', 'SWAP'], [], ('stack_underflow', [], [1], 1)),
    (['PUSH 1', 'ADD'], [], ('stack_underflow', [], [1], 1)),
    (['PUSH 1', 'POP', 'POP'], [], ('stack_underflow', [], [], 2)),
    (['JMP 0'], [], ('step_limit', [], [], 10000)),
    (['PUSH 0', 'JZ 0'], [], ('step_limit', [], [], 10000)),
    (['JMP 5'], [], ('bad_jump', [], [], 0)),
    (['JMP -1'], [], ('bad_jump', [], [], 0)),
    (['JZ 9', 'HALT'], [], ('bad_jump', [], [], 0)),
    (['PUSH 0', 'JZ 9'], [], ('bad_jump', [], [0], 1)),
    (['JZ 0'], [], ('stack_underflow', [], [], 0)),
    (['PUSH 1', 'JZ 0', 'HALT'], [], ('ok', [], [], 3)),
    (['FOO'], [], ('bad_instruction', [], [], 0)),
    (['PUSH'], [], ('bad_instruction', [], [], 0)),
    (['PUSH x'], [], ('bad_instruction', [], [], 0)),
    (['PUSH 1 2'], [], ('bad_instruction', [], [], 0)),
    (['POP 1'], [], ('bad_instruction', [], [], 0)),
    (['halt'], [], ('bad_instruction', [], [], 0)),
    (['PUSH 3.5'], [], ('bad_instruction', [], [], 0)),
    (['PUSH 1', 'JMP 3', 'FOO', 'PUSH 2', 'PRINT'], [], ('ok', [2], [1], 4)),
    (['PUSH 1', 'PUSH 2', 'PUSH 3'], [], ('ok', [], [1, 2, 3], 3)),
    (['PUSH 10', 'PRINT', 'PUSH 20', 'PRINT', 'HALT'], [], ('ok', [10, 20], [], 5)),
    (
        ['READ', 'DUP', 'PRINT', 'PUSH -1', 'ADD', 'DUP', 'JZ 8', 'JMP 1', 'HALT'],
        [3],
        ('ok', [3, 2, 1], [0], 22),
    ),
    (
        ['READ', 'DUP', 'PRINT', 'PUSH -1', 'ADD', 'DUP', 'JZ 8', 'JMP 1', 'HALT'],
        [1],
        ('ok', [1], [0], 8),
    ),
]


def evaluate(ns):
    total = len(CASES)
    fn = ns.get('run_vm')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for program, inputs, expected in CASES:
        status, output, stack, steps = expected
        try:
            got = fn(list(program), list(inputs))
        except Exception:
            continue
        if not isinstance(got, dict):
            continue
        if got.get('status') != status:
            continue
        if got.get('output') != output or got.get('stack') != stack:
            continue
        if got.get('steps') != steps or type(got.get('steps')) is not int:
            continue
        ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 15
    {
        "env_id": "math_factorial_trailing_zeros",
        "category": "math_code",
        "entry_point": "trailing_zeros_factorial",
        "prompt": """Implement a Python function `trailing_zeros_factorial(n: int, base: int) -> int` that returns the
number of trailing zero digits of `n!` when `n!` is written in the given `base`.

Constraints:
- `0 <= n <= 10 ** 18` and `2 <= base <= 10 ** 6`.
- **Never build `n!`** — `n` is far too large for that. Count how many times `base` divides `n!`
  instead: factor `base` into primes, count the exponent of each prime `p` in `n!` with Legendre's
  formula `v_p(n!) = floor(n/p) + floor(n/p^2) + floor(n/p^3) + ...`, and remember that a prime
  appearing `e` times in `base` only contributes `floor(v_p / e)` zeros.
- `0! == 1! == 1`, which has no trailing zeros, so the answer is 0 for `n < 2`.
- The answer is the *largest* `z` such that `base ** z` divides `n!`.

Examples:
- `trailing_zeros_factorial(10, 10) == 2`   (10! == 3628800)
- `trailing_zeros_factorial(10, 2) == 8`
- `trailing_zeros_factorial(10, 4) == 4`
- `trailing_zeros_factorial(0, 7) == 0`
- `trailing_zeros_factorial(25, 100) == 3`
- `trailing_zeros_factorial(100, 12) == 48`
- `trailing_zeros_factorial(5, 10) == 1`
- `trailing_zeros_factorial(4, 10) == 0`
""",
        "reference_solution": r'''
def trailing_zeros_factorial(n, base):
    def legendre(limit, prime):
        total = 0
        power = prime
        while power <= limit:
            total += limit // power
            power *= prime
        return total

    answer = None
    remainder = base
    divisor = 2
    while divisor * divisor <= remainder:
        if remainder % divisor == 0:
            exponent = 0
            while remainder % divisor == 0:
                remainder //= divisor
                exponent += 1
            share = legendre(n, divisor) // exponent
            if answer is None or share < answer:
                answer = share
        divisor += 1
    if remainder > 1:
        share = legendre(n, remainder)
        if answer is None or share < answer:
            answer = share
    return answer
''',
        "test_code": r'''
import math


def _brute(n, base):
    """Independent oracle for small n: build n! and strip digits."""
    value = math.factorial(n)
    if value == 0:
        return 0
    zeros = 0
    while value % base == 0:
        value //= base
        zeros += 1
    return zeros


def _digit_sum(n, p):
    total = 0
    while n:
        total += n % p
        n //= p
    return total


def _closed_form(n, base):
    """Independent oracle for huge n: Legendre via v_p(n!) = (n - s_p(n)) / (p - 1)."""
    factors = {}
    rest = base
    d = 2
    while d * d <= rest:
        while rest % d == 0:
            factors[d] = factors.get(d, 0) + 1
            rest //= d
        d += 1
    if rest > 1:
        factors[rest] = factors.get(rest, 0) + 1
    best = None
    for prime, exponent in factors.items():
        vp = (n - _digit_sum(n, prime)) // (prime - 1)
        share = vp // exponent
        if best is None or share < best:
            best = share
    return best


SMALL_CASES = [
    (0, 2), (0, 7), (1, 2), (1, 10), (2, 2), (3, 2), (4, 10), (5, 10),
    (10, 10), (10, 2), (10, 4), (10, 8), (10, 3), (10, 9), (10, 6), (10, 7),
    (25, 100), (25, 10), (25, 5), (25, 25), (25, 125), (30, 12), (30, 16),
    (40, 1000), (49, 49), (50, 2), (50, 6), (50, 36), (60, 11), (60, 121),
    (64, 64), (70, 128), (70, 210), (70, 999), (12, 1000000), (99, 100),
    (100, 12), (100, 10), (100, 20), (100, 1024), (120, 720), (150, 625),
    (200, 256), (200, 243), (250, 15), (300, 30), (300, 97), (300, 9409),
]

BIG_CASES = [
    (10 ** 18, 10),
    (10 ** 18, 2),
    (10 ** 18, 1000000),
    (10 ** 18, 999983),
    (10 ** 15, 12),
    (10 ** 15, 720),
    (10 ** 12, 1024),
    (10 ** 12, 999983),
    (10 ** 9, 999999),
    (10 ** 9, 100),
    (123456789012345678, 10),
    (123456789012345678, 7),
    (999999999999999989, 1000000),
    (10 ** 6, 999983),
    (999982, 999983),
    (999983, 999983),
    (2 ** 50, 65536),
    (3 ** 30, 59049),
    (10 ** 17 + 7, 90),
    (10 ** 18, 510510),
]


def evaluate(ns):
    total = len(SMALL_CASES) + len(BIG_CASES)
    fn = ns.get('trailing_zeros_factorial')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for n, base in SMALL_CASES:
        expected = _brute(n, base)
        try:
            got = fn(n, base)
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    for n, base in BIG_CASES:
        expected = _closed_form(n, base)
        try:
            got = fn(n, base)
        except Exception:
            continue
        if type(got) is int and got == expected:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
    # ------------------------------------------------------------------ 16
    {
        "env_id": "math_crt_congruences",
        "category": "math_code",
        "entry_point": "solve_congruences",
        "prompt": """Implement a Python function
`solve_congruences(pairs: list[tuple[int, int]]) -> tuple[int, int] | None`.

Each pair `(a, m)` with `m >= 1` is the congruence `x = a (mod m)`. Solve the whole system.

- If the system has a solution, return the tuple `(x, M)` where `M` is the least common multiple of
  all the moduli and `x` is the **smallest non-negative** solution, so `0 <= x < M`.
- If the system is inconsistent, return `None`.
- The moduli are **not** assumed to be pairwise coprime, so a general construction (extended
  Euclid / iterative merging with gcd checks) is required.
- `a` may be negative or larger than `m`; reduce it modulo `m`.
- `m == 1` imposes no constraint.
- The empty list is a consistent system: return `(0, 1)`.
- There may be up to 50 congruences with moduli up to `10 ** 9`, so the modulus `M` can be astronomically
  large. Never scan candidate values of `x`.

Examples:
- `solve_congruences([]) == (0, 1)`
- `solve_congruences([(7, 1)]) == (0, 1)`
- `solve_congruences([(-3, 5)]) == (2, 5)`
- `solve_congruences([(2, 3), (3, 5), (2, 7)]) == (23, 105)`
- `solve_congruences([(1, 4), (3, 6)]) == (9, 12)`
- `solve_congruences([(1, 2), (2, 4)]) is None`
- `solve_congruences([(4, 6), (10, 15)]) == (10, 30)`
""",
        "reference_solution": r'''
import math


def solve_congruences(pairs):
    position = 0
    modulus = 1
    for raw, m in pairs:
        target = raw % m
        common = math.gcd(modulus, m)
        if (target - position) % common != 0:
            return None
        reduced = m // common
        combined = modulus // common * m
        if reduced > 1:
            inverse = pow((modulus // common) % reduced, -1, reduced)
            shift = (target - position) // common % reduced * inverse % reduced
            position = (position + modulus * shift) % combined
        modulus = combined
        position %= modulus
    return (position % modulus, modulus)
''',
        "test_code": r'''
import math
import random

SMALL_SYSTEMS = [
    [],
    [(7, 1)],
    [(0, 1), (0, 1)],
    [(-3, 5)],
    [(13, 5)],
    [(2, 3), (3, 5), (2, 7)],
    [(1, 4), (3, 6)],
    [(1, 2), (2, 4)],
    [(4, 6), (10, 15)],
    [(2, 4), (2, 6)],
    [(0, 3), (0, 5), (0, 7)],
    [(1, 3), (1, 5), (1, 7)],
    [(5, 10), (5, 15), (5, 6)],
    [(1, 6), (4, 9)],
    [(3, 6), (4, 9)],
    [(-10, 7), (-10, 11)],
    [(100, 3), (100, 4), (100, 5)],
    [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6)],
    [(1, 2), (2, 3), (3, 4), (4, 5)],
    [(0, 12), (6, 18)],
    [(6, 12), (6, 18)],
    [(2, 8), (6, 12), (10, 20)],
    [(1, 1), (5, 1), (-7, 1)],
    [(9, 16), (1, 24)],
    [(9, 16), (9, 24), (9, 40)],
]


def _brute(system):
    """Independent oracle: lcm plus a direct scan (small moduli only)."""
    modulus = 1
    for _a, m in system:
        modulus = modulus * m // math.gcd(modulus, m)
    for x in range(modulus):
        if all((x - a) % m == 0 for a, m in system):
            return (x, modulus)
    return None


def _verify(system, got):
    """Property check that pins the unique correct answer without recomputing it."""
    modulus = 1
    for _a, m in system:
        modulus = modulus * m // math.gcd(modulus, m)
    if type(got) is not tuple or len(got) != 2:
        return False
    x, reported = got
    if type(x) is not int or type(reported) is not int:
        return False
    if reported != modulus or not (0 <= x < modulus):
        return False
    return all((x - a) % m == 0 for a, m in system)


def _random_small():
    rng = random.Random(192837465)
    out = []
    while len(out) < 40:
        system = []
        for _ in range(rng.randint(1, 4)):
            m = rng.randint(1, 20)
            system.append((rng.randint(-25, 40), m))
        modulus = 1
        for _a, m in system:
            modulus = modulus * m // math.gcd(modulus, m)
        if modulus > 30000:
            continue
        out.append(system)
    return out


BIG_SOLVABLE = [
    [(123456, 999999937), (654321, 1000000007)],
    [(5, 999999937), (5, 1000000007), (5, 998244353)],
    [(1, 536870912), (1, 387420489), (1, 976562500)],
    [(12345678, 999999999), (87654321, 999999998)],
    [(0, 999999937), (0, 1000000007)],
    [(-1, 999999937), (-1, 1000000007), (-1, 999999893)],
    [(7, 2), (7, 3), (7, 5), (7, 7), (7, 11), (7, 13), (7, 17), (7, 19), (7, 23), (7, 29)],
    [(1, 999999999), (2, 999999998), (3, 999999997)],
    [(10 ** 9, 999999937), (123, 1000000007)],
    [(2, 4), (6, 8), (14, 16), (30, 32), (62, 64)],
]

BIG_UNSOLVABLE = [
    [(0, 999999937), (1, 999999937)],
    [(1, 1048576), (3, 2097152)],
    [(0, 999999999), (1, 333333333)],
    [(5, 1000000000), (6, 500000000)],
    [(1, 999999937), (1, 1000000007), (2, 999999937)],
]


def evaluate(ns):
    small = SMALL_SYSTEMS + _random_small()
    total = len(small) + len(BIG_SOLVABLE) + len(BIG_UNSOLVABLE)
    fn = ns.get('solve_congruences')
    if not callable(fn):
        return {'reward': 0.0, 'passed': False, 'n_passed': 0, 'n_total': total}
    ok = 0
    for system in small:
        expected = _brute(system)
        try:
            got = fn([tuple(p) for p in system])
        except Exception:
            continue
        if expected is None:
            if got is None:
                ok += 1
        elif type(got) is tuple and got == expected:
            ok += 1
    for system in BIG_SOLVABLE:
        try:
            got = fn([tuple(p) for p in system])
        except Exception:
            continue
        if _verify(system, got):
            ok += 1
    for system in BIG_UNSOLVABLE:
        try:
            got = fn([tuple(p) for p in system])
        except Exception:
            continue
        if got is None:
            ok += 1
    return {'reward': ok / total, 'passed': ok == total, 'n_passed': ok, 'n_total': total}
''',
    },
]
