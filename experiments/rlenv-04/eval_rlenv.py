"""READ-ONLY Coding RL Environment Quality & Rollout-Calibration Evaluator (`Qwen/Qwen3.5-9B`).

DO NOT MODIFY THIS FILE.
Evaluates `env_suite.py:build_environments()` across:
  1. Schema validity & environment diversity (count, categories, AST complexity, non-duplication)
  2. Reference solution pass rate & determinism (isolated subprocess execution x2)
  3. Verifier soundness:
       - Stub rejection rate (empty, pass, return None / 0 / [] / "")
       - AST mutation kill rate (automated single-site operator/constant/condition mutations of reference_solution)
  4. Prompt leak-free check (ensuring reference code isn't copied into prompts)
  5. Live `Qwen/Qwen3.5-9B` rollout calibration (k=4 rollouts/env at T=0.7 on H100):
       - base_pass_at_1, base_pass_at_4
       - rl_signal_frac (fraction of envs with non-zero reward variance across k=4 rollouts)
       - binary_signal_frac (fraction of envs with 0 < pass_rate < 1)
       - trivial_frac (all 4 pass) & impossible_frac (0 of 4 pass)

Usage:
  python experiments/<slug>/eval_rlenv.py --static-only   # fast (<5s) verifier & mutation audit only
  python experiments/<slug>/eval_rlenv.py                 # full H100 audit + Qwen/Qwen3.5-9B rollouts -> writes metrics.json
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-9B"
SUBPROCESS_TIMEOUT_S = 4.0
NUM_ROLLOUTS_K = 4
MAX_NEW_TOKENS = 512

RUNNER_SNIPPET = r"""
import json, sys, traceback

payload = json.loads(sys.stdin.read())
cand_code = payload["candidate_code"]
test_code = payload["test_code"]

ns = {}
try:
    exec(compile(cand_code, "<candidate>", "exec"), ns)
except Exception as e:
    print(json.dumps({"reward": 0.0, "passed": False, "n_passed": 0, "n_total": 1, "error": f"cand_exec: {type(e).__name__}: {e}"}))
    sys.exit(0)

test_ns = {}
try:
    exec(compile(test_code, "<tests>", "exec"), test_ns)
    fn = test_ns.get("evaluate")
    if not callable(fn):
        raise ValueError("test_code must define callable evaluate(ns: dict) -> dict")
    res = fn(ns)
    if not isinstance(res, dict):
        raise ValueError("evaluate(ns) must return a dict")
    reward = float(res.get("reward", 0.0))
    if not (reward == reward):  # NaN check
        reward = 0.0
    reward = max(0.0, min(1.0, reward))
    passed = bool(res.get("passed", reward >= 0.999))
    n_passed = int(res.get("n_passed", 1 if passed else 0))
    n_total = max(1, int(res.get("n_total", 1)))
    print(json.dumps({"reward": reward, "passed": passed, "n_passed": n_passed, "n_total": n_total, "error": ""}))
except Exception as e:
    print(json.dumps({"reward": 0.0, "passed": False, "n_passed": 0, "n_total": 1, "error": f"test_exec: {type(e).__name__}: {e}"}))
"""


def run_verifier_isolated(candidate_code: str, test_code: str, timeout_s: float = SUBPROCESS_TIMEOUT_S) -> dict:
    payload = json.dumps({"candidate_code": candidate_code, "test_code": test_code})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", RUNNER_SNIPPET],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": 1, "error": "timeout"}
    except Exception as e:
        return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": 1, "error": f"subproc: {e}"}

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                return json.loads(ln)
            except Exception:
                pass
    err = (proc.stderr or "").strip()[-200:]
    return {"reward": 0.0, "passed": False, "n_passed": 0, "n_total": 1, "error": f"no_json_output: {err}"}


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the longest non-empty python block
        blocks = [b.strip() for b in blocks if b.strip()]
        if blocks:
            return max(blocks, key=len)
    return text.strip()


def count_ast_nodes(code: str) -> int:
    try:
        tree = ast.parse(code)
        return sum(1 for _ in ast.walk(tree))
    except Exception:
        return 0


def generate_ast_mutants(ref_code: str, max_mutants: int = 4) -> list[tuple[str, str]]:
    """Generate distinct single-site AST mutations of reference_solution."""
    try:
        base_tree = ast.parse(ref_code)
    except Exception:
        return []

    mutants: list[tuple[str, str]] = []
    seen_src = {ref_code.strip()}

    cmp_flip = {
        ast.Lt: ast.GtE,
        ast.LtE: ast.Gt,
        ast.Gt: ast.LtE,
        ast.GtE: ast.Lt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
    }
    bin_flip = {
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Mult: ast.FloorDiv,
        ast.FloorDiv: ast.Mult,
        ast.Mod: ast.Add,
    }

    # Collect candidate mutation sites deterministically
    sites: list[tuple[str, int]] = []
    for idx, node in enumerate(ast.walk(base_tree)):
        if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in cmp_flip:
            sites.append(("cmp", idx))
        elif isinstance(node, ast.BinOp) and type(node.op) in bin_flip:
            sites.append(("binop", idx))
        elif isinstance(node, ast.Constant) and type(node.value) is int and -5 <= node.value <= 20:
            sites.append(("const", idx))
        elif isinstance(node, ast.Return) and node.value is not None:
            sites.append(("ret_none", idx))

    # Interleave site types for diversity
    by_kind: dict[str, list[int]] = {}
    for k, i in sites:
        by_kind.setdefault(k, []).append(i)
    ordered: list[tuple[str, int]] = []
    for slot in range(10):
        for k in ("cmp", "binop", "const", "ret_none"):
            lst = by_kind.get(k, [])
            if slot < len(lst):
                ordered.append((k, lst[slot]))

    for kind, target_idx in ordered:
        if len(mutants) >= max_mutants:
            break
        tcopy = copy.deepcopy(base_tree)
        for idx, node in enumerate(ast.walk(tcopy)):
            if idx != target_idx:
                continue
            if kind == "cmp":
                node.ops[0] = cmp_flip[type(node.ops[0])]()
            elif kind == "binop":
                node.op = bin_flip[type(node.op)]()
            elif kind == "const":
                node.value = node.value + 1 if node.value != 1 else 2
            elif kind == "ret_none":
                node.value = ast.Constant(value=None)
            break
        try:
            mut_src = ast.unparse(tcopy)
            if mut_src.strip() not in seen_src:
                seen_src.add(mut_src.strip())
                mutants.append((kind, mut_src))
        except Exception:
            continue

    return mutants


def build_stub_candidates(entry_point: str) -> list[tuple[str, str]]:
    ep = entry_point if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", entry_point or "") else "solve"
    return [
        ("empty", ""),
        ("none_stub", f"def {ep}(*args, **kwargs):\n    return None\n"),
        ("zero_stub", f"def {ep}(*args, **kwargs):\n    return 0\n"),
        ("list_stub", f"def {ep}(*args, **kwargs):\n    return []\n"),
        ("str_stub", f"def {ep}(*args, **kwargs):\n    return ''\n"),
    ]


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", text.lower()))


def prompt_leaks_solution(prompt: str, ref_code: str) -> bool:
    """Check if non-trivial body lines of reference_solution appear verbatim inside prompt."""
    body_lines = []
    for ln in ref_code.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("def ") or s.startswith("class ") or s.startswith("import ") or s.startswith("from "):
            continue
        if len(s) >= 18:
            body_lines.append(s)
    if not body_lines:
        return False
    hits = sum(1 for s in body_lines if s in prompt)
    return (hits / len(body_lines)) >= 0.4


def run_qwen_rollouts(envs: list[dict]) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    formatted: list[str] = []
    for env in envs:
        sys_msg = (
            "You are a skilled Python programmer. Solve the problem accurately and concisely. "
            "Output ONLY a single clean ```python ... ``` code block implementing the requested interface."
        )
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": env["prompt"]},
        ]
        try:
            s = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(s)

    # Expand prompts x NUM_ROLLOUTS_K and generate in batches of 16
    expanded = []
    for idx, p in enumerate(formatted):
        for k in range(NUM_ROLLOUTS_K):
            expanded.append((idx, k, p))

    rollouts: list[list[str]] = [[""] * NUM_ROLLOUTS_K for _ in envs]
    bs = 16
    for start in range(0, len(expanded), bs):
        chunk = expanded[start : start + bs]
        enc = tok([c[2] for c in chunk], return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tok.pad_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for row_i, (env_i, k_i, _) in enumerate(chunk):
            txt = tok.decode(gen[row_i, in_len:], skip_special_tokens=True)
            rollouts[env_i][k_i] = txt

    return rollouts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-only", action="store_true", help="Skip Qwen3.5-9B rollouts (fast check, does not write metrics.json)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    sys.path.insert(0, str(Path(__file__).parent))
    import env_suite

    envs = env_suite.build_environments()
    assert isinstance(envs, list) and len(envs) > 0, "build_environments() must return a non-empty list"

    # Cap at 24 for runtime budget
    if len(envs) > 24:
        envs = envs[:24]

    required_keys = {"env_id", "category", "prompt", "entry_point", "reference_solution", "test_code"}
    seen_ids = set()
    categories = set()
    prompt_toksets = []
    ref_ast_nodes = []
    test_ast_nodes = []

    ref_pass_count = 0
    ref_det_count = 0
    leak_free_count = 0
    stub_total = 0
    stub_rejected = 0
    mut_total = 0
    mut_killed = 0

    per_env = []
    for env in envs:
        missing = required_keys - set(env.keys())
        assert not missing, f"Environment missing required keys: {missing}"
        eid = str(env["env_id"]).strip()
        assert eid and eid not in seen_ids, f"Duplicate or empty env_id: {eid!r}"
        seen_ids.add(eid)
        categories.add(str(env["category"]).strip())

        prompt = str(env["prompt"])
        entry_point = str(env["entry_point"]).strip()
        ref_code = str(env["reference_solution"])
        test_code = str(env["test_code"])

        prompt_toksets.append(token_set(prompt))
        r_nodes = count_ast_nodes(ref_code)
        t_nodes = count_ast_nodes(test_code)
        ref_ast_nodes.append(r_nodes)
        test_ast_nodes.append(t_nodes)

        r1 = run_verifier_isolated(ref_code, test_code)
        r2 = run_verifier_isolated(ref_code, test_code)
        r_ok = bool(r1["passed"] and r1["reward"] >= 0.999 and r2["passed"] and r2["reward"] >= 0.999)
        r_det = abs(r1["reward"] - r2["reward"]) < 1e-6 and r1["passed"] == r2["passed"]
        ref_pass_count += int(r_ok)
        ref_det_count += int(r_det)

        leak = prompt_leaks_solution(prompt, ref_code)
        leak_free_count += int(not leak)

        env_stub_rej = 0
        stubs = build_stub_candidates(entry_point)
        for _sname, scode in stubs:
            sr = run_verifier_isolated(scode, test_code)
            stub_total += 1
            if (not sr["passed"]) and sr["reward"] <= 0.34:
                stub_rejected += 1
                env_stub_rej += 1

        mutants = generate_ast_mutants(ref_code, max_mutants=4)
        env_mut_killed = 0
        for _mkind, mcode in mutants:
            mr = run_verifier_isolated(mcode, test_code)
            mut_total += 1
            if (not mr["passed"]) or mr["reward"] < 0.99:
                mut_killed += 1
                env_mut_killed += 1

        per_env.append(
            {
                "env_id": eid,
                "category": str(env["category"]),
                "entry_point": entry_point,
                "ref_ast_nodes": r_nodes,
                "test_ast_nodes": t_nodes,
                "ref_passed": r_ok,
                "ref_deterministic": r_det,
                "ref_error": r1.get("error", ""),
                "prompt_leak": leak,
                "stubs_rejected": f"{env_stub_rej}/{len(stubs)}",
                "mutants_killed": f"{env_mut_killed}/{len(mutants)}",
            }
        )

    # Duplicate prompt check (Jaccard >= 0.72)
    dup_pairs = 0
    total_pairs = max(1, len(envs) * (len(envs) - 1) // 2)
    for i in range(len(prompt_toksets)):
        for j in range(i + 1, len(prompt_toksets)):
            a, b = prompt_toksets[i], prompt_toksets[j]
            jac = len(a & b) / max(len(a | b), 1)
            if jac >= 0.72:
                dup_pairs += 1
    dup_frac = dup_pairs / total_pairs if len(envs) > 1 else 0.0

    n_envs = len(envs)
    static_summary = {
        "n_envs": n_envs,
        "n_categories": len(categories),
        "categories": sorted(categories),
        "ref_pass_rate": round(ref_pass_count / n_envs, 4),
        "ref_deterministic_rate": round(ref_det_count / n_envs, 4),
        "prompt_leak_free_rate": round(leak_free_count / n_envs, 4),
        "stub_rejection_rate": round(stub_rejected / max(stub_total, 1), 4),
        "mutation_kill_rate": round(mut_killed / max(mut_total, 1), 4),
        "duplicate_pair_frac": round(dup_frac, 4),
        "mean_ref_ast_nodes": round(statistics.mean(ref_ast_nodes), 1),
        "mean_test_ast_nodes": round(statistics.mean(test_ast_nodes), 1),
    }

    if args.static_only:
        print(json.dumps({"static": static_summary, "per_env": per_env}, indent=2))
        return

    # Full H100 Qwen/Qwen3.5-9B rollout calibration
    rollouts = run_qwen_rollouts(envs)
    all_pass = []
    pass_at_4_cnt = 0
    rl_signal_cnt = 0
    binary_signal_cnt = 0
    trivial_cnt = 0
    impossible_cnt = 0
    group_stds = []

    for idx, env in enumerate(envs):
        rewards = []
        passes = []
        errs = []
        for raw_txt in rollouts[idx]:
            code = extract_python_code(raw_txt)
            res = run_verifier_isolated(code, env["test_code"])
            rewards.append(float(res["reward"]))
            passes.append(bool(res["passed"]))
            if res.get("error"):
                errs.append(res["error"][:120])
        all_pass.extend(passes)
        p_rate = sum(passes) / len(passes)
        g_std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        group_stds.append(g_std)
        if any(passes):
            pass_at_4_cnt += 1
        if g_std > 1e-6:
            rl_signal_cnt += 1
        if 0.0 < p_rate < 1.0:
            binary_signal_cnt += 1
        if p_rate == 1.0:
            trivial_cnt += 1
        if p_rate == 0.0:
            impossible_cnt += 1

        per_env[idx]["qwen35_9b"] = {
            "rewards": [round(x, 4) for x in rewards],
            "passes": passes,
            "pass_rate": round(p_rate, 4),
            "reward_std": round(g_std, 4),
            "sample_errors": errs[:2],
        }

    base_pass_at_1 = sum(all_pass) / max(len(all_pass), 1)
    base_pass_at_4 = pass_at_4_cnt / n_envs
    rl_signal_frac = rl_signal_cnt / n_envs
    binary_signal_frac = binary_signal_cnt / n_envs
    trivial_frac = trivial_cnt / n_envs
    impossible_frac = impossible_cnt / n_envs
    mean_g_std = statistics.mean(group_stds) if group_stds else 0.0

    # Composite RL environment quality score (in [0, 1])
    count_factor = min(1.0, n_envs / 16.0)
    cat_factor = min(1.0, len(categories) / 5.0)
    complexity_factor = min(1.0, static_summary["mean_ref_ast_nodes"] / 80.0) * min(1.0, static_summary["mean_test_ast_nodes"] / 100.0)
    soundness = (
        static_summary["ref_pass_rate"]
        * static_summary["ref_deterministic_rate"]
        * static_summary["prompt_leak_free_rate"]
        * static_summary["stub_rejection_rate"]
        * (0.5 + 0.5 * static_summary["mutation_kill_rate"])
        * (1.0 - min(1.0, dup_frac * 5.0))
    )
    rl_signal_score = 0.6 * rl_signal_frac + 0.4 * binary_signal_frac
    composite = soundness * (0.45 * rl_signal_score + 0.25 * count_factor + 0.15 * cat_factor + 0.15 * math.sqrt(max(complexity_factor, 0.0)))

    metrics = {
        "model_id": MODEL_ID,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "static": static_summary,
        "rollout_calibration": {
            "k": NUM_ROLLOUTS_K,
            "base_pass_at_1": round(base_pass_at_1, 4),
            "base_pass_at_4": round(base_pass_at_4, 4),
            "rl_signal_frac": round(rl_signal_frac, 4),
            "binary_signal_frac": round(binary_signal_frac, 4),
            "trivial_frac": round(trivial_frac, 4),
            "impossible_frac": round(impossible_frac, 4),
            "mean_group_reward_std": round(mean_g_std, 4),
        },
        "rl_env_quality_score": round(composite, 4),
        "per_env": per_env,
    }
    Path(__file__).with_name("metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"n_envs:               {n_envs} ({len(categories)} categories)")
    print(f"ref_pass_rate:        {static_summary['ref_pass_rate']} (det={static_summary['ref_deterministic_rate']})")
    print(f"stub_rejection_rate:  {static_summary['stub_rejection_rate']}")
    print(f"mutation_kill_rate:   {static_summary['mutation_kill_rate']}")
    print(f"base_pass@1 / @4:     {metrics['rollout_calibration']['base_pass_at_1']} / {metrics['rollout_calibration']['base_pass_at_4']}")
    print(f"rl_signal_frac:       {metrics['rollout_calibration']['rl_signal_frac']} (binary={metrics['rollout_calibration']['binary_signal_frac']}, trivial={metrics['rollout_calibration']['trivial_frac']}, impossible={metrics['rollout_calibration']['impossible_frac']})")
    print(f"rl_env_quality_score: {metrics['rl_env_quality_score']}")


if __name__ == "__main__":
    main()
