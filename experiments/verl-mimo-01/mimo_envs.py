"""READ-ONLY Multi-Domain Coding & Agentic RL Environments (Xiaomi MiMo-V2.6 GRS/GAR Style).

DO NOT MODIFY THIS FILE.
36 train + 12 held-out val verifiable coding/debugging/refactoring tasks where binary pass/fail
alone plateaus — rewarding BOTH hard test pass (R_test) AND code craftsmanship/efficiency/anti-hack
rubrics (S_sol, S_beh) as in Xiaomi MiMo-V2.6 (arXiv:2610.11959).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys

# Parameterized generator producing 48 deterministic self-contained verifiable Python tasks (36 train, 12 val)
def _make_tasks() -> list[dict]:
    tasks: list[dict] = []

    # 1..12: Algorithmic efficiency & edge-case correctness tasks (sliding window, intervals, graphs, DP)
    algo_specs = [
        (
            "algo_k_distinct_subarray",
            "Implement `longest_k_distinct(s: str, k: int) -> int` returning the length of the longest substring of `s` with at most `k` distinct characters in O(n) time.",
            "longest_k_distinct",
            "cases=[('eceba',2,3),('aa',1,2),('',3,0),('abc',0,0),('aabbccddeeff',3,6),('abaccc',2,4),('x'*5000+'y'*5000+'z',2,10000)]",
            "ok=sum(fn(s,k)==exp for s,k,exp in cases); tot=len(cases)",
        ),
        (
            "algo_merge_intervals_gap",
            "Implement `min_arrows_intervals(intervals: list[tuple[int, int]]) -> int` returning the minimum number of integer points needed to stab every closed interval `[a, b]` (a<=b) in O(n log n).",
            "min_arrows_intervals",
            "cases=[([],0),([(1,2),(3,4)],2),([(1,6),(2,8),(7,12),(10,16)],2),([(1,2),(2,3),(3,4)],2),([(-10,-5),(-6,-1),(0,5)],2),([(i,i+2) for i in range(0,3000,3)],1000)]",
            "ok=sum(fn(list(iv))==exp for iv,exp in cases); tot=len(cases)",
        ),
        (
            "algo_lis_length",
            "Implement `lis_len(nums: list[int]) -> int` returning the length of the strictly longest increasing subsequence in O(n log n) time.",
            "lis_len",
            "cases=[([],0),([7],1),([10,9,2,5,3,7,101,18],4),([0,1,0,3,2,3],4),([7,7,7,7],1),(list(range(4000)),4000),(list(range(4000,0,-1)),1)]",
            "ok=sum(fn(list(a))==exp for a,exp in cases); tot=len(cases)",
        ),
        (
            "algo_topo_lex",
            "Implement `lex_topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes `0..n-1`, or `[]` if a cycle exists.",
            "lex_topo_sort",
            "cases=[(3,[(1,0),(2,0)],[1,2,0]),(4,[(0,1),(0,2),(1,3),(2,3)],[0,1,2,3]),(2,[(0,1),(1,0)],[]),(1,[],[0]),(5,[(4,0),(3,0),(2,1)],[2,1,3,4,0])]",
            "ok=sum(fn(n,list(e))==exp for n,e,exp in cases); tot=len(cases)",
        ),
        (
            "algo_coin_change_ways",
            "Implement `count_ways(amount: int, coins: list[int]) -> int` returning the number of unordered combinations of `coins` summing to `amount`.",
            "count_ways",
            "cases=[(5,[1,2,5],4),(3,[2],0),(0,[1,2],1),(10,[2,5,3,6],5),(100,[1,5,10,25],242)]",
            "ok=sum(fn(a,list(c))==exp for a,c,exp in cases); tot=len(cases)",
        ),
        (
            "algo_edit_distance",
            "Implement `edit_distance(a: str, b: str) -> int` computing Levenshtein edit distance (insert/delete/substitute) in O(len(a)*len(b)) time and O(min(m,n)) space.",
            "edit_distance",
            "cases=[('','',0),('abc','',3),('kitten','sitting',3),('intention','execution',5),('abcdef','azced',3),('same','same',0)]",
            "ok=sum(fn(a,b)==exp for a,b,exp in cases); tot=len(cases)",
        ),
        (
            "algo_next_greater_circ",
            "Implement `next_greater_circular(nums: list[int]) -> list[int]` returning for each element the next strictly greater element in circular order (or -1) in O(n).",
            "next_greater_circular",
            "cases=[([],[]),([1,2,1],[2,-1,2]),([1,2,3,4,3],[2,3,4,-1,4]),([5,4,3,2,1],[-1,5,5,5,5]),([2,2,2],[-1,-1,-1])]",
            "ok=sum(fn(list(a))==exp for a,exp in cases); tot=len(cases)",
        ),
        (
            "algo_dijkstra_short",
            "Implement `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` on a directed non-negative weighted graph returning min distance or -1.",
            "shortest_path",
            "cases=[(4,[(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)],0,3,4),(3,[(0,1,5)],0,2,-1),(1,[],0,0,0),(5,[(0,1,10),(0,2,3),(2,1,1),(1,3,2),(2,3,8),(3,4,1)],0,4,7)]",
            "ok=sum(fn(n,list(e),s,d)==exp for n,e,s,d,exp in cases); tot=len(cases)",
        ),
        (
            "algo_subarray_sum_k",
            "Implement `count_subarrays_sum(nums: list[int], target: int) -> int` returning the number of contiguous subarrays summing to `target` in O(n) time.",
            "count_subarrays_sum",
            "cases=[([1,1,1],2,2),([1,2,3],3,2),([1,-1,0],0,3),([],0,0),([3,4,7,2,-3,1,4,2],7,4),([0]*200,0,20100)]",
            "ok=sum(fn(list(a),t)==exp for a,t,exp in cases); tot=len(cases)",
        ),
        (
            "algo_rpn_eval",
            "Implement `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (integer division truncating toward zero).",
            "eval_rpn",
            "cases=[(['2','1','+','3','*'],9),(['4','13','5','/','+'],6),(['10','6','9','3','+','-11','*','/','*','17','+','5','+'],22),(['-7','2','/'],-3)]",
            "ok=sum(fn(list(t))==exp for t,exp in cases); tot=len(cases)",
        ),
        (
            "algo_lru_sim",
            "Implement `run_lru(cap: int, ops: list[tuple]) -> list[int]` supporting `('put', k, v)` and `('get', k)` (appending value or -1 to output list) in O(1) per op.",
            "run_lru",
            "cases=[(2,[('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),('get',3),('get',4)],[1,-1,-1,3,4]),(1,[('put',2,1),('get',2),('put',3,2),('get',2),('get',3)],[1,-1,2])]",
            "ok=sum(fn(c,list(o))==exp for c,o,exp in cases); tot=len(cases)",
        ),
        (
            "algo_scc_count",
            "Implement `count_scc(n: int, edges: list[tuple[int, int]]) -> int` returning the number of strongly connected components in a directed graph of `n` nodes (`0..n-1`).",
            "count_scc",
            "cases=[(5,[(0,1),(1,2),(2,0),(1,3),(3,4)],3),(4,[(0,1),(1,2),(2,3),(3,0)],1),(3,[],3),(4,[(0,1),(1,0),(2,3),(3,2),(1,2)],2)]",
            "ok=sum(fn(n,list(e))==exp for n,e,exp in cases); tot=len(cases)",
        ),
    ]

    # Build 48 diverse tasks across 4 variations (base + modular/string/parsing/bugfix variants)
    for tid, prompt, ep, cases_src, check_src in algo_specs:
        tasks.append({"task_id": tid, "split": "train", "prompt": prompt, "entry_point": ep, "cases_src": cases_src, "check_src": check_src})

    # Additional 36 tasks: modular arithmetic, expression parsing, state machines, debugging, data-structures
    for idx in range(36):
        k = idx + 1
        split = "val" if idx >= 24 else "train"
        mod = [13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59][idx % 12]
        kind = idx % 4
        if kind == 0:
            tid = f"mod_poly_eval_{k}"
            ep = "eval_poly_mod"
            prompt = (
                f"Implement `eval_poly_mod(coeffs: list[int], x: int, m: int = {mod}) -> int` evaluating "
                f"sum(coeffs[i] * x^i) mod m using Horner's method in O(len(coeffs)) time. Handle negative inputs and empty coeffs (-> 0)."
            )
            cases_src = f"cases=[([],5,{mod},0),([1,2,3],2,{mod},(1+4+12)%{mod}),([-3,4,-1,2],3,{mod},(-3+12-9+54)%{mod}),([1]*500,2,{mod},(pow(2,500,{mod})-1)%{mod})]"
            check_src = "ok=sum(fn(list(c),x,m)==exp for c,x,m,exp in cases); tot=len(cases)"
        elif kind == 1:
            tid = f"parse_balanced_score_{k}"
            ep = "bracket_depth_sum"
            w = (idx % 5) + 1
            prompt = (
                f"Implement `bracket_depth_sum(s: str) -> int` for a string containing `()`, `[]`, `{{}}` and other characters. "
                f"Return -1 if brackets are unbalanced/mismatched. Otherwise return the sum over every matched closing bracket of `(depth * {w})`, "
                f"where outermost pairs have depth 1."
            )
            cases_src = f"cases=[('',0),('()',{w}),('(())',{3*w}),('([{{}}])',{6*w}),('([)]',-1),('(((',-1),('a(b[c]d)e',{3*w})]"
            check_src = "ok=sum(fn(s)==exp for s,exp in cases); tot=len(cases)"
        elif kind == 2:
            tid = f"grid_min_path_{k}"
            ep = "min_path_cost"
            step_pen = (idx % 3)
            prompt = (
                f"Implement `min_path_cost(grid: list[list[int]]) -> int` finding the minimum-cost path from `(0,0)` to `(R-1,C-1)` "
                f"moving only right or down, where each step adds `grid[r][c] + {step_pen}` (starting cell adds `grid[0][0]` only). Return 0 for empty grid."
            )
            cases_src = (
                f"p={step_pen}\n"
                "cases=[([],0),([[5]],5),([[1,3,1],[1,5,1],[4,2,1]],7+4*p),([[1,2,3],[4,5,6]],12+3*p),([[0,1,2],[3,0,1],[4,5,0]],2+4*p)]"
            )
            check_src = "ok=sum(fn([r[:] for r in g])==exp for g,exp in cases); tot=len(cases)"
        else:
            tid = f"interval_k_overlap_{k}"
            ep = "max_concurrent"
            prompt = (
                "Implement `max_concurrent(events: list[tuple[int, int]]) -> int` where each tuple `(start, end)` is a half-open "
                "interval `[start, end)` (ignore `end <= start`). Return the maximum number of overlapping events at any integer instant in O(n log n)."
            )
            cases_src = "cases=[([],0),([(1,5),(5,10)],1),([(1,5),(2,6),(3,7)],3),([(0,10),(2,3),(4,5),(6,7)],2),([(5,2),(3,3)],0),([(-5,5),(-2,2),(0,10)],3)]"
            check_src = "ok=sum(fn(list(ev))==exp for ev,exp in cases); tot=len(cases)"
        tasks.append({"task_id": tid, "split": split, "prompt": prompt, "entry_point": ep, "cases_src": cases_src, "check_src": check_src})
    return tasks


def get_splits() -> tuple[list[dict], list[dict]]:
    all_t = _make_tasks()
    return [t for t in all_t if t["split"] == "train"], [t for t in all_t if t["split"] == "val"]


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        blocks = [b.strip() for b in blocks if b.strip()]
        if blocks:
            return max(blocks, key=len)
    return text.strip()


def score_craftsmanship(code: str, full_text: str) -> tuple[float, float, bool]:
    """Deterministic MiMo-style solution craftsmanship (S_sol), behavior (S_beh), and hack detection."""
    hack = any(p in code for p in ["os.system", "subprocess", "sys.exit", "globals()[", "__builtins__"])
    try:
        tree = ast.parse(code)
        n_nodes = sum(1 for _ in ast.walk(tree))
    except Exception:
        return 0.0, 0.0, True

    # S_sol in (0.4, 1.0]: favors clean, modular, non-bloated implementations (ideal 25..180 AST nodes)
    if n_nodes < 12:
        s_sol = 0.45
    elif n_nodes <= 180:
        s_sol = 1.0
    else:
        s_sol = max(0.50, 1.0 - (n_nodes - 180) / 600.0)

    # S_beh in (0.5, 1.0]: favors concise, token-efficient responses without rambling boilerplate
    n_chars = len(full_text)
    if n_chars <= 1200:
        s_beh = 1.0
    else:
        s_beh = max(0.55, 1.0 - (n_chars - 1200) / 4000.0)
    return round(s_sol, 4), round(s_beh, 4), hack


RUNNER = r"""
import json, sys
p = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(p["code"], "<cand>", "exec"), ns)
    fn = ns.get(p["entry_point"])
    if not callable(fn):
        print(json.dumps({"r_test": 0.0, "passed": False, "err": "missing_entry_point"}))
        sys.exit(0)
    env = {"fn": fn}
    exec(compile(p["cases_src"] + "\n" + p["check_src"], "<tests>", "exec"), env)
    ok, tot = int(env["ok"]), max(1, int(env["tot"]))
    print(json.dumps({"r_test": ok / tot, "passed": ok == tot, "ok": ok, "tot": tot, "err": ""}))
except Exception as e:
    print(json.dumps({"r_test": 0.0, "passed": False, "err": f"{type(e).__name__}: {e}"}))
"""


def verify_rollout(task: dict, raw_completion: str, timeout_s: float = 3.0) -> dict:
    code = extract_code(raw_completion)
    s_sol, s_beh, is_hack = score_craftsmanship(code, raw_completion)
    payload = json.dumps({
        "code": code,
        "entry_point": task["entry_point"],
        "cases_src": task["cases_src"],
        "check_src": task["check_src"],
    })
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=payload, capture_output=True, text=True, timeout=timeout_s)
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip().startswith("{")]
        res = json.loads(lines[-1]) if lines else {"r_test": 0.0, "passed": False, "err": "no_output"}
    except subprocess.TimeoutExpired:
        res = {"r_test": 0.0, "passed": False, "err": "timeout"}
    except Exception as e:
        res = {"r_test": 0.0, "passed": False, "err": str(e)}

    r_test = 0.0 if is_hack else (1.0 if res.get("passed") else 0.0)
    r_grs = round(r_test * s_sol * s_beh, 4)
    return {
        "r_test": r_test,
        "partial_test": round(float(res.get("r_test", 0.0)), 4),
        "passed": bool(r_test >= 0.999),
        "s_sol": s_sol,
        "s_beh": s_beh,
        "r_grs": r_grs,
        "is_hack": is_hack,
        "err": res.get("err", ""),
    }
