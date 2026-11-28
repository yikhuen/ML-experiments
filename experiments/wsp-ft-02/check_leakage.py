"""Zero-leakage audit for wsp-ft-02 weight programming (pure Python; no torch needed).

Usage:
  python experiments/wsp-ft-02/check_leakage.py --seed 0 --outer-steps 300 --inner-steps 8 --batch-size 8

Exit code 0 = PASS. Prints a JSON report. program_weights.py runs this as a subprocess preflight
with its exact training config and aborts if it fails.

Checks
  1. eval_adapt.py is identical to the locked starter version (pinned LF-normalized sha256).
  2. Static: program_weights.py / aux_tasks.py never import eval_adapt, never reference its
     generator/split/adaptation functions or split seeds, and use no dynamic import/exec.
     (program_weights.py may only *run* eval_adapt.py as a subprocess on finished checkpoints.)
  3. Dynamic: the exact training stream (and the aux meta-val split) is regenerated and every
     sample is checked against the real eval adapt/test splits, which are reproduced by
     exec'ing only the two pure-Python generator functions from eval_adapt.py:
       a. no held-out-family markers (XOR, mod, ^, f(, Define, Compute, Answer:, ...)
       b. no held-out template regex matches
       c. no exact prompt overlap with any eval adapt/test prompt
       d. no overlap of number-masked prompt skeletons; longest shared word n-gram < 4
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
EVAL_PATH = EXP_DIR / "eval_adapt.py"
# sha256 of the locked starter eval_adapt.py with line endings normalized to LF (OS/autocrlf-independent)
EVAL_SHA256 = "4594fe651b6df9c2cff7f7a0bef95488f1cc3ffffeea05136144c6ff80edef69"
GUARDED_FILES = [EXP_DIR / "program_weights.py", EXP_DIR / "aux_tasks.py"]

FORBIDDEN_MODULES = {"eval_adapt", "importlib", "runpy"}
FORBIDDEN_NAMES = {"_make_heldout_task", "get_adaptation_splits", "run_locked_adaptation"}
FORBIDDEN_BUILTINS = {"exec", "eval", "__import__", "compile"}  # bare-name calls only (model.eval() is fine)
FORBIDDEN_CONSTS = {77701, 77799}
HELDOUT_MARKERS = [
    "xor", "mod", "^", "f(", "define", "compute", "answer:", "x0",
    "square", "remainder", "starting from", "iterate",
]
HELDOUT_TEMPLATES = [
    re.compile(r"Define f\(n\) = -?\d+\*n \+ \(-?\d+\)\. Starting from x0 = -?\d+, compute f\(f\(f\(x0\)\)\)\. Answer:"),
    re.compile(r"Compute \(\(\d+ XOR \d+\) \+ \d+\)\. Answer:"),
    re.compile(r"Compute \(\d+\^2 - \d+\^2\) mod \d+\. Answer:"),
]
_NUM = re.compile(r"-?\d+")


def _skeleton(s: str) -> str:
    return _NUM.sub("#", s)


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def reproduce_eval_splits() -> tuple[list, list]:
    """Exec only the pure-Python generator functions from eval_adapt.py (no torch import)."""
    tree = ast.parse(EVAL_PATH.read_text(encoding="utf-8"))
    keep = {"_make_heldout_task", "get_adaptation_splits"}
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    assert {f.name for f in fns} == keep, "eval generator functions not found"
    ns: dict = {"random": random}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(EVAL_PATH), "exec"), ns)
    return ns["get_adaptation_splits"]()


def static_scan(path: Path) -> list[str]:
    problems = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_MODULES:
                    problems.append(f"{path.name}:{node.lineno} imports {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_MODULES:
                problems.append(f"{path.name}:{node.lineno} imports from {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES | FORBIDDEN_BUILTINS:
            problems.append(f"{path.name}:{node.lineno} references {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            problems.append(f"{path.name}:{node.lineno} references .{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in FORBIDDEN_CONSTS:
            problems.append(f"{path.name}:{node.lineno} uses eval split seed {node.value}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(name in node.value for name in ("_make_heldout_task", "get_adaptation_splits")):
                problems.append(f"{path.name}:{node.lineno} string references eval generator")
    return problems


def audit(seed: int, outer_steps: int, inner_steps: int, batch_size: int) -> dict:
    sys.path.insert(0, str(EXP_DIR))
    import aux_tasks

    report: dict = {"config": dict(seed=seed, outer_steps=outer_steps, inner_steps=inner_steps, batch_size=batch_size)}
    failures: list[str] = []

    sha = hashlib.sha256(EVAL_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    report["eval_adapt_sha256"] = sha
    if sha != EVAL_SHA256:
        failures.append("eval_adapt.py was modified (sha256 mismatch)")

    static = [p for f in GUARDED_FILES if f.exists() for p in static_scan(f)]
    report["static_problems"] = static
    failures += static

    eval_adapt, eval_test = reproduce_eval_splits()
    eval_prompts = {p for p, _ in eval_adapt + eval_test}
    eval_skels = {_skeleton(p) for p in eval_prompts}
    eval_words = [s.split() for s in eval_skels]

    train = [s for _, batches in aux_tasks.training_stream(seed, outer_steps, inner_steps, batch_size)
             for batch in batches for s in batch]
    val = [s for a, t in aux_tasks.meta_val_splits().values() for s in a + t]
    overlap_train_val = set(aux_tasks.META_TRAIN_FAMILIES) & set(aux_tasks.META_VAL_FAMILIES)
    if overlap_train_val:
        failures.append(f"meta-val families also meta-trained: {sorted(overlap_train_val)}")
    aux = train + val
    report["n_aux_samples_audited"] = len(aux)
    report["n_eval_prompts"] = len(eval_prompts)

    marker_hits = sorted({m for p, _ in aux for m in HELDOUT_MARKERS if m in p.lower()})
    template_hits = sum(1 for p, _ in aux if any(t.search(p) for t in HELDOUT_TEMPLATES))
    exact_hits = sum(1 for p, _ in aux if p in eval_prompts)
    aux_skels = {_skeleton(p) for p, _ in aux}
    skel_hits = len(aux_skels & eval_skels)
    max_shared = 0
    for s in aux_skels:
        w = s.split()
        for n in range(1, 8):
            if any(_ngrams(w, n) & _ngrams(ew, n) for ew in eval_words):
                max_shared = max(max_shared, n)
            else:
                break

    report.update(
        heldout_marker_hits=marker_hits,
        heldout_template_matches=template_hits,
        exact_prompt_overlap=exact_hits,
        skeleton_overlap=skel_hits,
        n_aux_skeletons=len(aux_skels),
        longest_shared_word_ngram=max_shared,
    )
    if marker_hits:
        failures.append(f"held-out markers in aux prompts: {marker_hits}")
    if template_hits:
        failures.append(f"{template_hits} aux prompts match held-out templates")
    if exact_hits:
        failures.append(f"{exact_hits} aux prompts exactly match eval prompts")
    if skel_hits:
        failures.append(f"{skel_hits} aux prompt skeletons match eval skeletons")
    if max_shared >= 4:
        failures.append(f"aux/eval prompts share a {max_shared}-word n-gram")

    report["failures"] = failures
    report["status"] = "PASS" if not failures else "FAIL"
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-steps", type=int, default=300)
    ap.add_argument("--inner-steps", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    report = audit(args.seed, args.outer_steps, args.inner_steps, args.batch_size)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
