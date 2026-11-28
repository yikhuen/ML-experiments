#!/usr/bin/env python3
"""Losslessness / corruption audit for `spec_engine.py`. Never touches `eval_specdec.py`.

Usage (remote h100-vllm worker):
    python experiments/spec-q38-03/probe_lossless.py mtp3 cudagraph

For each preset a fresh subprocess is spawned (so vLLM fully releases the GPU) which
  * imports the evaluator module to reuse its *exact* prompts/chat formatting,
  * reads the cached greedy BF16 reference read-only (never regenerates it),
  * builds the engine through `spec_engine.build_engine` -- the same code path as the eval,
  * emits three generation passes over the 24 evaluator prompts:
        P1  engine.generate(..., logprobs=5)   -> token ids + top-2 logprob gap per position
        P2  engine.generate(...)               -> token ids, clean sampler path (eval-like)
        P3  spec_engine.generate_batch(...)     -> texts, the literal eval code path
and dumps the per-prompt records to `probe_<preset>.json`.

The parent then reports, per preset:
  * TRUNCATION AUDIT  - finish_reason, 256-cap hits, EOS presence, empty/short outputs,
                        candidate length vs reference length
  * CORRUPTION AUDIT  - U+FFFD replacement chars, control chars, degenerate repetition,
                        duplicate outputs, and P2-vs-P3 text equality (does generate_batch
                        reorder or mangle anything?)
  * SELF-CONSISTENCY  - P1 vs P2 token agreement = this engine's own nondeterminism floor
  * vs REFERENCE      - first-divergence index per prompt
and across presets:
  * SPEC-vs-NONSPEC   - mtp3 vs cudagraph token agreement, and at each first divergence the
                        *non-speculative* top-1/top-2 logprob gap. A near-tie gap (<~0.1 nat)
                        means the flip is bf16 reduction-order noise at a coin-flip position;
                        a wide gap would mean a draft token was accepted that the target model
                        would not have emitted -- i.e. genuinely lossy acceptance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

N_LOGPROBS = 5
MAX_REPORT_PROMPTS = 24


# --------------------------------------------------------------------------------------
# child: one preset, one engine, three passes
# --------------------------------------------------------------------------------------
def run_child(preset: str) -> int:
    os.environ["SPEC_PRESET"] = preset

    import eval_specdec as ev  # read-only import; its main() is __main__-guarded
    import spec_engine
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    if not ev.CACHE_REF_PATH.exists():
        print(f"[probe] FATAL: cached reference {ev.CACHE_REF_PATH} missing; refusing to "
              f"regenerate it (that would overwrite the shared fidelity baseline).")
        return 2

    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    formatted = ev.format_prompts(tok)
    ref_texts = json.loads(ev.CACHE_REF_PATH.read_text(encoding="utf-8"))
    assert len(ref_texts) == len(formatted), "cached reference length mismatch"

    engine = spec_engine.build_engine(ev.MODEL_ID)

    # Mirror the evaluator's warmup exactly so engine state matches the timed run.
    _ = spec_engine.generate_batch(engine, formatted[:4], max_new_tokens=48)

    def dump(outs, with_lp: bool) -> list[dict]:
        recs = []
        for o in outs:
            c = o.outputs[0]
            rec = {
                "text": c.text,
                "token_ids": list(c.token_ids),
                "n_tokens": len(c.token_ids),
                "finish_reason": str(c.finish_reason),
                "stop_reason": None if c.stop_reason is None else str(c.stop_reason),
            }
            if with_lp and c.logprobs:
                top1, top2, chosen_rank = [], [], []
                for pos, lp in enumerate(c.logprobs):
                    if not lp:
                        top1.append(None); top2.append(None); chosen_rank.append(None)
                        continue
                    ranked = sorted(lp.items(), key=lambda kv: kv[1].logprob, reverse=True)
                    top1.append([int(ranked[0][0]), round(float(ranked[0][1].logprob), 5)])
                    top2.append([int(ranked[1][0]), round(float(ranked[1][1].logprob), 5)]
                                if len(ranked) > 1 else None)
                    tid = c.token_ids[pos]
                    r = lp.get(tid)
                    chosen_rank.append(None if r is None or r.rank is None else int(r.rank))
                rec["top1"] = top1
                rec["top2"] = top2
                rec["chosen_rank"] = chosen_rank
            recs.append(rec)
        return recs

    sp_lp = SamplingParams(temperature=0.0, max_tokens=ev.MAX_NEW_TOKENS, logprobs=N_LOGPROBS)
    sp = SamplingParams(temperature=0.0, max_tokens=ev.MAX_NEW_TOKENS)

    p1 = dump(engine.generate(formatted, sp_lp, use_tqdm=False), with_lp=True)
    p2 = dump(engine.generate(formatted, sp, use_tqdm=False), with_lp=False)
    p3_texts = spec_engine.generate_batch(engine, formatted, max_new_tokens=ev.MAX_NEW_TOKENS)

    eos_ids = sorted({i for i in (tok.eos_token_id, getattr(tok, "pad_token_id", None)) if i is not None})
    out = {
        "preset": preset,
        "max_new_tokens": ev.MAX_NEW_TOKENS,
        "eos_token_ids": eos_ids,
        "ref_token_lens": [len(tok.encode(t, add_special_tokens=False)) for t in ref_texts],
        "ref_texts": ref_texts,
        "p1": p1,
        "p2": p2,
        "p3_texts": p3_texts,
        # re-encode lengths, i.e. what eval_specdec.py actually measures
        "p2_reencode_lens": [len(tok.encode(r["text"], add_special_tokens=False)) for r in p2],
    }
    (HERE / f"probe_{preset}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"[probe] preset={preset} wrote probe_{preset}.json "
          f"(p1={sum(r['n_tokens'] for r in p1)} p2={sum(r['n_tokens'] for r in p2)} tokens)")
    return 0


# --------------------------------------------------------------------------------------
# parent: analysis
# --------------------------------------------------------------------------------------
def first_div(a: list, b: list) -> int | None:
    """Index of first differing element, or None if one is a prefix of the other."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def agree_frac(a: list, b: list, n: int) -> float:
    m = min(len(a), len(b), n)
    if m == 0:
        return 0.0
    return sum(1 for x, y in zip(a[:m], b[:m]) if x == y) / m


def max_repeat_run(ids: list[int], w: int = 8) -> int:
    """Longest number of consecutive repeats of any w-token window (degeneration probe)."""
    if len(ids) < 2 * w:
        return 0
    best = 0
    for i in range(len(ids) - w):
        win = ids[i:i + w]
        reps = 0
        j = i + w
        while j + w <= len(ids) and ids[j:j + w] == win:
            reps += 1
            j += w
        best = max(best, reps)
    return best


def bad_chars(s: str) -> int:
    return sum(1 for ch in s
               if ch == "�" or (unicodedata.category(ch) == "Cc" and ch not in "\n\t\r"))


def analyze(presets: list[str]) -> int:
    data = {}
    for p in presets:
        f = HERE / f"probe_{p}.json"
        if not f.exists():
            print(f"[probe] MISSING probe_{p}.json -- child failed")
            continue
        data[p] = json.loads(f.read_text(encoding="utf-8"))
    if not data:
        return 1

    any_ref = next(iter(data.values()))
    ref_lens = any_ref["ref_token_lens"]
    cap = any_ref["max_new_tokens"]
    n = len(ref_lens)
    report: dict = {"presets": {}, "cross": {}}

    for p, d in data.items():
        p1, p2, p3 = d["p1"], d["p2"], d["p3_texts"]
        print("\n" + "=" * 100)
        print(f"PRESET {p}")
        print("=" * 100)

        # ---------------- truncation audit ----------------
        cap_hits = [i for i, r in enumerate(p2) if r["n_tokens"] >= cap]
        len_fr = [i for i, r in enumerate(p2) if r["finish_reason"] == "length"]
        stopped = [i for i, r in enumerate(p2) if r["stop_reason"] not in (None, "None")]
        empties = [i for i, r in enumerate(p2) if r["n_tokens"] == 0]
        ends_eos = [i for i, r in enumerate(p2)
                    if r["token_ids"] and r["token_ids"][-1] in d["eos_token_ids"]]
        print(f"[trunc] cap={cap}  outputs at cap: {cap_hits}")
        print(f"[trunc] finish_reason=='length': {len_fr}")
        print(f"[trunc] non-null stop_reason (would mean an injected stop string): {stopped}")
        print(f"[trunc] empty outputs: {empties}")
        print(f"[trunc] outputs ending in EOS: {len(ends_eos)}/{n}")
        print(f"[trunc] re-encode drift (eval's measure vs true ids): "
              f"{sum(1 for a, b in zip(d['p2_reencode_lens'], [r['n_tokens'] for r in p2]) if a != b)}/{n} prompts")

        print(f"\n{'idx':>3} {'ref_len':>7} {'cand':>5} {'delta':>6} {'finish':>8} "
              f"{'div@ref':>8} {'badch':>6} {'rep':>4}")
        # The reference is only available as text, so divergence vs it is measured at the
        # character level: tokenizer-free and strictly conservative.
        for i in range(n):
            r2 = p2[i]
            ref_t = d["ref_texts"][i]
            cand_t = r2["text"]
            # character-level first divergence is tokenizer-free and strictly conservative
            cdiv = first_div(list(ref_t), list(cand_t))
            print(f"{i:>3} {ref_lens[i]:>7} {r2['n_tokens']:>5} "
                  f"{r2['n_tokens'] - ref_lens[i]:>+6} {r2['finish_reason']:>8} "
                  f"{(cdiv if cdiv is not None else -1):>8} "
                  f"{bad_chars(cand_t):>6} {max_repeat_run(r2['token_ids']):>4}")

        # ---------------- corruption audit ----------------
        n_bad = sum(bad_chars(r["text"]) for r in p2)
        n_rep = sum(1 for r in p2 if max_repeat_run(r["token_ids"]) >= 3)
        uniq = len({r["text"].strip() for r in p2})
        p2_vs_p3 = sum(1 for a, b in zip([r["text"] for r in p2], p3) if a != b)
        print(f"\n[corrupt] replacement/control chars across all outputs: {n_bad}")
        print(f"[corrupt] outputs with >=3x repeated 8-token window: {n_rep}")
        print(f"[corrupt] unique outputs: {uniq}/{n}")
        print(f"[corrupt] generate_batch(P3) texts differing from engine.generate(P2): {p2_vs_p3}/{n}"
              f"   <- nonzero here is nondeterminism, not reordering, unless shapes differ")
        print(f"[corrupt] P3 count == n: {len(p3) == n}")

        # ---------------- self-consistency: P1 vs P2 ----------------
        ids1 = [r["token_ids"] for r in p1]
        ids2 = [r["token_ids"] for r in p2]
        s32 = sum(agree_frac(a, b, 32) for a, b in zip(ids1, ids2)) / n
        sall = sum(agree_frac(a, b, 10**9) for a, b in zip(ids1, ids2)) / n
        ident = sum(1 for a, b in zip(ids1, ids2) if a == b)
        print(f"\n[self] P1 vs P2 identical token sequences: {ident}/{n}")
        print(f"[self] P1 vs P2 prefix-32 agreement: {s32:.4f}   full-length agreement: {sall:.4f}")
        print(f"[self]   ^ this is {p}'s own run-to-run nondeterminism floor")

        report["presets"][p] = {
            "cap_hits": cap_hits,
            "finish_length": len_fr,
            "stop_reason_set": stopped,
            "empty": empties,
            "ends_eos": len(ends_eos),
            "bad_chars": n_bad,
            "degenerate_repetition": n_rep,
            "unique_outputs": uniq,
            "p2_vs_p3_text_diffs": p2_vs_p3,
            "self_identical": ident,
            "self_pref32": round(s32, 4),
            "self_full": round(sall, 4),
            "cand_minus_ref_len": [p2[i]["n_tokens"] - ref_lens[i] for i in range(n)],
            "total_tokens": sum(r["n_tokens"] for r in p2),
            "ref_total_tokens": sum(ref_lens),
        }

    # ---------------- cross-preset: is speculation lossy? ----------------
    if "mtp3" in data and "cudagraph" in data:
        spec, base = data["mtp3"], data["cudagraph"]
        print("\n" + "=" * 100)
        print("SPEC vs NON-SPEC  (mtp3 against cudagraph: identical engine, speculation the only delta)")
        print("=" * 100)
        gaps, wide, rows = [], [], []
        for i in range(n):
            a = spec["p2"][i]["token_ids"]
            b = base["p2"][i]["token_ids"]
            dv = first_div(a, b)
            if dv is None:
                rows.append((i, None, None, None, None))
                continue
            # non-speculative top-1/top-2 gap at the position where mtp3 first disagrees
            t1 = base["p1"][i].get("top1") or []
            t2 = base["p1"][i].get("top2") or []
            gap = None
            spec_is_runnerup = None
            if dv < len(t1) and t1[dv] and dv < len(t2) and t2[dv]:
                gap = round(t1[dv][1] - t2[dv][1], 5)
                spec_is_runnerup = (a[dv] == t2[dv][0])
                gaps.append(gap)
                if gap > 0.5:
                    wide.append((i, dv, gap, spec_is_runnerup))
            rows.append((i, dv, gap, spec_is_runnerup, len(a)))

        print(f"{'idx':>3} {'first_div':>9} {'nonspec_top1-top2_gap':>22} {'spec_tok_was_runnerup':>22}")
        for r in rows:
            i, dv, gap, ru = r[0], r[1], r[2], r[3]
            print(f"{i:>3} {('same' if dv is None else dv):>9} "
                  f"{('-' if gap is None else f'{gap:.5f}'):>22} {str(ru):>22}")

        ident = sum(1 for i in range(n) if spec["p2"][i]["token_ids"] == base["p2"][i]["token_ids"])
        a32 = sum(agree_frac(spec["p2"][i]["token_ids"], base["p2"][i]["token_ids"], 32)
                  for i in range(n)) / n
        print(f"\n[spec] identical token sequences: {ident}/{n}")
        print(f"[spec] prefix-32 agreement: {a32:.4f}")
        if gaps:
            gaps_sorted = sorted(gaps)
            med = gaps_sorted[len(gaps_sorted) // 2]
            print(f"[spec] divergence-position gaps: n={len(gaps)} min={gaps_sorted[0]:.5f} "
                  f"median={med:.5f} max={gaps_sorted[-1]:.5f}")
            print(f"[spec] near-ties (gap < 0.10 nat): "
                  f"{sum(1 for g in gaps if g < 0.10)}/{len(gaps)}")
            print(f"[spec] WIDE-GAP divergences (gap > 0.5 nat -- would indicate lossy acceptance): "
                  f"{len(wide)}")
            for i, dv, gap, ru in wide:
                print(f"[spec]   prompt {i} pos {dv} gap {gap:.5f} spec_tok_was_runnerup={ru}")
        report["cross"] = {
            "identical": ident, "pref32": round(a32, 4),
            "gaps": gaps, "wide_gap": wide,
        }

    (HERE / "probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[probe] wrote probe_report.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", default=None, help="internal: run one preset in this process")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("presets", nargs="*", default=[])
    args = ap.parse_args()

    if args.child:
        return run_child(args.child)

    presets = args.presets or ["mtp3", "cudagraph"]
    if not args.analyze_only:
        for p in presets:
            print(f"\n{'#' * 100}\n[probe] spawning child for preset={p}\n{'#' * 100}", flush=True)
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", p],
                               cwd=str(HERE))
            if r.returncode != 0:
                print(f"[probe] child preset={p} FAILED rc={r.returncode}", flush=True)
    return analyze(presets)


if __name__ == "__main__":
    raise SystemExit(main())
