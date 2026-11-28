"""Losslessness audit for spec_engine.py (diagnostic only; does not write metrics.json).

Runs the committed spec_engine config on the same 24 prompts as eval_specdec.py and reports:
  * per-prompt first token divergence vs the cached greedy BF16 reference,
  * finish reasons / output lengths (silent-truncation check),
  * corruption checks (U+FFFD, detokenize round-trip, degenerate repetition),
  * run-to-run determinism of the spec engine itself,
  * MTP acceptance statistics,
  * at each divergence point, the *target model's own* top-5 logprobs given the shared prefix
    (teacher-forced prefill, no drafting involved) -> distinguishes bf16 near-ties from real
    spec-decode errors (a lossless verifier must only ever emit the target's argmax, modulo ties).

Usage (repo root): SPEC_OVERRIDES='{"disable_log_stats": false}' python experiments/spec-q38-02/check_lossless.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

import eval_specdec as ev
import spec_engine


def _first_div(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _max_ngram_repeat(ids: list[int], n: int = 8) -> int:
    counts: dict[tuple, int] = {}
    for i in range(len(ids) - n + 1):
        k = tuple(ids[i : i + n])
        counts[k] = counts.get(k, 0) + 1
    return max(counts.values(), default=0)


def main() -> None:
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    formatted = ev.format_prompts(tok)
    ref_texts = ev.get_reference_outputs(formatted)
    engine = spec_engine.build_engine(ev.MODEL_ID)

    _ = spec_engine.generate_batch(engine, formatted[:4], max_new_tokens=48)
    sp = SamplingParams(temperature=0.0, max_tokens=ev.MAX_NEW_TOKENS)
    run1 = engine.generate(formatted, sp, use_tqdm=False)
    run2 = engine.generate(formatted, sp, use_tqdm=False)
    torch.cuda.synchronize()

    rows, probes = [], []
    for i, (o1, o2, ref) in enumerate(zip(run1, run2, ref_texts)):
        c = o1.outputs[0]
        ids = list(c.token_ids)
        # EOS stop: token_ids carries the stop token, the (detokenized) reference text does not
        if c.finish_reason == "stop" and c.stop_reason is None and ids:
            ids = ids[:-1]
        ref_ids = tok.encode(ref, add_special_tokens=False)
        reenc = tok.encode(c.text, add_special_tokens=False)
        d = _first_div(ref_ids, ids)
        row = {
            "i": i,
            "ref_len": len(ref_ids),
            "cand_len": len(ids),
            "finish": c.finish_reason,
            "first_div": d,
            "deterministic": list(o2.outputs[0].token_ids) == list(c.token_ids),
            "fffd": "�" in c.text,
            "roundtrip_ok": tok.decode(ids, skip_special_tokens=True) == c.text,
            "reencode_eq": reenc == ids,
            "max_8gram_repeat": _max_ngram_repeat(ids),
            # truncation: stopped by length below the cap, or stop/EOS while ref ran to the cap
            "suspicious_trunc": (c.finish_reason == "length" and len(ids) < ev.MAX_NEW_TOKENS)
            or (c.finish_reason == "stop" and len(ids) < 0.5 * len(ref_ids)),
        }
        rows.append(row)
        if d is not None and d < min(len(ref_ids), len(ids)):
            p_ids = tok.encode(formatted[i], add_special_tokens=False) + ids[:d]
            probes.append((i, d, ref_ids[d], ids[d], p_ids))

    # Teacher-forced target-model judgment at each divergence point (prefill only, no drafting).
    lp_params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)
    probe_out = engine.generate(
        [TokensPrompt(prompt_token_ids=p[4]) for p in probes], lp_params, use_tqdm=False
    ) if probes else []
    verdicts = []
    for (i, d, r_tok, c_tok, _), po in zip(probes, probe_out):
        lp = po.outputs[0].logprobs[0]
        top = sorted(((v.logprob, k) for k, v in lp.items()), reverse=True)
        top1_lp, top1 = top[0]
        r_lp = lp[r_tok].logprob if r_tok in lp else None
        c_lp = lp[c_tok].logprob if c_tok in lp else None
        gap = None if (r_lp is None or c_lp is None) else round(abs(r_lp - c_lp), 4)
        verdicts.append({
            "i": i, "pos": d,
            "ref_tok": tok.decode([r_tok]), "cand_tok": tok.decode([c_tok]),
            "ref_lp": None if r_lp is None else round(r_lp, 4),
            "cand_lp": None if c_lp is None else round(c_lp, 4),
            "tf_argmax_is": "cand" if top1 == c_tok else ("ref" if top1 == r_tok else "other"),
            "ref_cand_gap": gap,
            # bf16 logits near |16..32| are quantized to 0.125; <=2 ULP => numerical tie
            "near_tie": gap is not None and gap <= 0.25,
        })

    spec_metrics = {}
    try:
        for m in engine.get_metrics():
            if "spec_decode" in m.name:
                spec_metrics[m.name] = getattr(m, "value", None) if hasattr(m, "value") else str(m)
    except Exception as e:  # noqa: BLE001
        spec_metrics["error"] = repr(e)

    summary = {
        "n": len(rows),
        "identical_to_ref": sum(r["first_div"] is None for r in rows),
        "deterministic_all": all(r["deterministic"] for r in rows),
        "any_fffd": any(r["fffd"] for r in rows),
        "all_roundtrip_ok": all(r["roundtrip_ok"] for r in rows),
        "any_suspicious_trunc": any(r["suspicious_trunc"] for r in rows),
        "ref_total_tokens": sum(r["ref_len"] for r in rows),
        "cand_total_tokens": sum(r["cand_len"] for r in rows),
        "n_divergences": len(verdicts),
        "n_near_tie": sum(v["near_tie"] for v in verdicts),
        "n_not_near_tie": sum(not v["near_tie"] for v in verdicts),
        "fidelity_vs_ref": ev.compute_fidelity(ref_texts, [o.outputs[0].text for o in run1], tok),
    }
    summary["fidelity_vs_ref"].pop("exact_answer_details", None)
    print("LOSSLESS_ROWS: " + json.dumps(rows), flush=True)
    print("LOSSLESS_DIVERGENCES: " + json.dumps(verdicts, ensure_ascii=False), flush=True)
    print("LOSSLESS_SPEC_METRICS: " + json.dumps(spec_metrics, default=str), flush=True)
    print("LOSSLESS_SUMMARY: " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
