"""Losslessness / corruption audit for a candidate `spec_engine.py` configuration.

`eval_specdec.py` reports *aggregate* fidelity scores, which cannot distinguish
"two prompts drifted onto an equally-valid wording" from "every prompt is
silently truncated". This script answers the sharper questions directly, per
prompt, against the same cached greedy BF16 reference the evaluator uses:

  * is the candidate output token-for-token identical to the reference?
  * if not, at which token index does it first diverge, and what does the
    divergence look like in context?
  * is the candidate a strict *prefix* of the reference (the signature of
    silent truncation / early EOS)?
  * what is each request's `finish_reason` -- "length" (hit the 256-token cap,
    which the reference hits too) vs "stop" (real EOS) vs anything else?
  * do the exact-answer prompts still extract the same integer?

It imports `eval_specdec` purely to reuse its prompt list, chat-template
formatting, and reference-cache loader, so the comparison is apples to apples.
`eval_specdec.py` itself is never modified.

Usage (remote H100, from repo root):
    SPEC_CFG='{"speculative_config": ...}' \
    python scripts/run_gpu.py --gpu h100-vllm --timeout 720 \
      --cmd "python experiments/spec-q38-04/audit_fidelity.py --label mtp_k3"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import eval_specdec as E  # read-only reuse: PROMPTS, format_prompts, reference cache
import spec_engine
from transformers import AutoTokenizer


def _ctx(tokens: list[int], at: int, tok, span: int = 12) -> str:
    lo = max(0, at - span)
    return repr(tok.decode(tokens[lo:at + span]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="audit", help="suffix for the report filename")
    ap.add_argument("--max-new-tokens", type=int, default=E.MAX_NEW_TOKENS)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
    formatted = E.format_prompts(tok)
    ref_texts = E.get_reference_outputs(formatted)
    assert len(ref_texts) == len(formatted), "reference cache length mismatch"

    engine = spec_engine.build_engine(E.MODEL_ID)

    # Mirror the evaluator: warmup on 4 prompts, then the real batch.
    spec_engine.generate_batch(engine, formatted[:4], max_new_tokens=48)
    outs = engine.generate(formatted, spec_engine.sampling_params(args.max_new_tokens), use_tqdm=False)

    rows = []
    for i, (ro, out) in enumerate(zip(ref_texts, outs)):
        comp = out.outputs[0]
        cand = comp.text
        rt = tok.encode(ro, add_special_tokens=False)
        ct = tok.encode(cand, add_special_tokens=False)

        first_div = -1
        for j, (a, b) in enumerate(zip(rt, ct)):
            if a != b:
                first_div = j
                break
        if first_div == -1 and len(rt) != len(ct):
            first_div = min(len(rt), len(ct))  # one ran out first

        row = {
            "i": i,
            "identical_text": cand == ro,
            "identical_tokens": rt == ct,
            "ref_tokens": len(rt),
            "cand_tokens": len(ct),
            "gen_token_ids": len(comp.token_ids),
            "first_divergence": first_div,
            "finish_reason": comp.finish_reason,
            "stop_reason": comp.stop_reason,
            # Truncation signatures: candidate is a proper prefix of the
            # reference, or the text ends without terminal punctuation while
            # the engine claims a clean stop.
            "cand_is_strict_prefix_of_ref": len(ct) < len(rt) and rt[:len(ct)] == ct,
            "ref_is_strict_prefix_of_cand": len(rt) < len(ct) and ct[:len(rt)] == rt,
            "cand_tail": repr(cand[-60:]),
            "ref_tail": repr(ro[-60:]),
        }
        if first_div >= 0:
            row["ref_ctx"] = _ctx(rt, first_div, tok)
            row["cand_ctx"] = _ctx(ct, first_div, tok)
        if i in E.EXACT_ANSWERS:
            import re

            def extract(txt: str) -> str:
                m = re.search(r"FINAL\s*:\s*\*?\*?(-?[\d,]+)", txt)
                if m:
                    return m.group(1).replace(",", "")
                nums = re.findall(r"-?\d+", txt.replace(",", ""))
                return nums[-1] if nums else ""

            row["gold"] = E.EXACT_ANSWERS[i]
            row["cand_answer"] = extract(cand)
            row["ref_answer"] = extract(ro)
            row["answer_matches_ref"] = row["cand_answer"] == row["ref_answer"]
        rows.append(row)

    n = len(rows)
    summary = {
        "label": args.label,
        "spec_cfg_env": os.environ.get("SPEC_CFG", ""),
        "engine_cfg": spec_engine.effective_cfg(),
        "n_prompts": n,
        "n_token_identical": sum(r["identical_tokens"] for r in rows),
        "n_text_identical": sum(r["identical_text"] for r in rows),
        "n_diverged": sum(not r["identical_tokens"] for r in rows),
        "n_cand_strict_prefix_of_ref": sum(r["cand_is_strict_prefix_of_ref"] for r in rows),
        "n_finish_length": sum(r["finish_reason"] == "length" for r in rows),
        "n_finish_stop": sum(r["finish_reason"] == "stop" for r in rows),
        "n_finish_other": sum(r["finish_reason"] not in ("length", "stop") for r in rows),
        "n_ref_at_cap": sum(r["ref_tokens"] >= args.max_new_tokens for r in rows),
        "ref_total_tokens": sum(r["ref_tokens"] for r in rows),
        "cand_total_tokens": sum(r["cand_tokens"] for r in rows),
        "min_cand_tokens": min(r["cand_tokens"] for r in rows),
        "answers_matching_ref": sum(r.get("answer_matches_ref", False) for r in rows),
        "n_answer_prompts": len(E.EXACT_ANSWERS),
        "diverged_indices": [r["i"] for r in rows if not r["identical_tokens"]],
    }

    out_path = HERE / f"audit_{args.label}.json"
    out_path.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n===== AUDIT SUMMARY =====", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("\n===== PER-PROMPT =====", flush=True)
    print(f"{'i':>3} {'same':>5} {'refN':>5} {'candN':>6} {'1stdiv':>7} {'finish':>8} {'prefix?':>8} {'ans==ref':>9}")
    for r in rows:
        print(
            f"{r['i']:>3} {str(r['identical_tokens']):>5} {r['ref_tokens']:>5} {r['cand_tokens']:>6} "
            f"{r['first_divergence']:>7} {str(r['finish_reason']):>8} "
            f"{str(r['cand_is_strict_prefix_of_ref']):>8} {str(r.get('answer_matches_ref','-')):>9}"
        )
    print("\n===== DIVERGENCE DETAIL =====", flush=True)
    for r in rows:
        if r["identical_tokens"]:
            continue
        print(f"\n[{r['i']}] first divergence at token {r['first_divergence']}"
              f" (ref {r['ref_tokens']} tok, cand {r['cand_tokens']} tok, finish={r['finish_reason']})")
        print(f"   ref : {r.get('ref_ctx')}")
        print(f"   cand: {r.get('cand_ctx')}")
    print(f"\n[audit] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
