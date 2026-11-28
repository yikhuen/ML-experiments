"""Per-prompt losslessness diagnostic for spec_engine.py (helper; not used by eval_specdec.py).

1. Generates with spec_engine (same warmup + batch flow as eval_specdec.py) and compares every
   prompt token-by-token against the cached greedy BF16 reference: first divergence index,
   length / finish_reason (truncation check), and detokenization round-trip (corruption check).
2. Tears the engine down and re-loads the target with the *reference* config (eager, no spec)
   to score each divergence point: logprob of the reference token vs the candidate token.
   A tiny gap => bf16 near-tie flip (numerics), a large gap => real speculative-decoding error.

Usage: python experiments/spec-q38-01/diag_lossless.py <tag>
Writes experiments/spec-q38-01/runs/diag_<tag>.json
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

import eval_specdec as ev  # noqa: E402  (read-only import: prompts / reference / constants)
import spec_engine  # noqa: E402


def first_div(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "cur"
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    formatted = ev.format_prompts(tok)
    ref_texts = ev.get_reference_outputs(formatted)

    engine = spec_engine.build_engine(ev.MODEL_ID)
    _ = spec_engine.generate_batch(engine, formatted[:4], max_new_tokens=48)
    torch.cuda.synchronize()
    sp = SamplingParams(temperature=0.0, max_tokens=ev.MAX_NEW_TOKENS)
    t0 = time.perf_counter()
    outs = engine.generate(formatted, sp, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    rows = []
    for i, (o, ref) in enumerate(zip(outs, ref_texts)):
        c = o.outputs[0]
        gen_ids = list(c.token_ids)
        ref_ids = tok.encode(ref, add_special_tokens=False)
        cand_ids = tok.encode(c.text, add_special_tokens=False)
        d = first_div(ref_ids, cand_ids)
        rows.append(
            {
                "idx": i,
                "prompt_ids": list(o.prompt_token_ids),
                "gen_ids": gen_ids,
                "ref_ids": ref_ids,
                "ref_len": len(ref_ids),
                "cand_len": len(cand_ids),
                "gen_len": len(gen_ids),
                "finish_reason": c.finish_reason,
                "text_equal_ref": c.text == ref,
                "first_div": d,
                "first_div_gen": first_div(ref_ids, gen_ids),
                "detok_roundtrip_ok": tok.decode(gen_ids, skip_special_tokens=True) == c.text,
                "len_hits_cap": len(gen_ids) >= ev.MAX_NEW_TOKENS,
                "ref_hits_cap": len(ref_ids) >= ev.MAX_NEW_TOKENS - 2,
            }
        )
    n_exact = sum(r["text_equal_ref"] for r in rows)
    print(f"[diag] elapsed={elapsed:.3f}s  exact_text_match={n_exact}/{len(rows)}")

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # --- score divergence points under the reference (eager, no-spec) numerics ---
    scores_ok = True
    try:
        ref_llm = LLM(
            model=ev.MODEL_ID,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            language_model_only=True,
        )
        # score at the first divergence of the raw generated ids vs the (retokenized) reference
        div_rows = [r for r in rows if 0 <= r["first_div_gen"] < min(r["ref_len"], len(r["gen_ids"]))]
        reqs = [TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["ref_ids"][: r["first_div_gen"]]) for r in div_rows]
        if reqs:
            sc = ref_llm.generate(
                reqs, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), use_tqdm=False
            )
            for r, s in zip(div_rows, sc):
                lp = s.outputs[0].logprobs[0]
                d = r["first_div_gen"]
                rt = r["ref_ids"][d]
                ct = r["gen_ids"][d]
                top = sorted(lp.items(), key=lambda kv: -kv[1].logprob)
                r["div_ref_tok"] = tok.decode([rt])
                r["div_cand_tok"] = tok.decode([ct])
                r["div_ref_logprob"] = round(lp[rt].logprob, 4) if rt in lp else None
                r["div_cand_logprob"] = round(lp[ct].logprob, 4) if ct in lp else None
                r["div_eager_greedy_tok"] = tok.decode([top[0][0]])
                r["div_top2_gap"] = round(top[0][1].logprob - top[1][1].logprob, 4) if len(top) > 1 else None
                if r["div_ref_logprob"] is not None and r["div_cand_logprob"] is not None:
                    r["div_logprob_gap"] = round(abs(r["div_ref_logprob"] - r["div_cand_logprob"]), 4)
                else:
                    r["div_logprob_gap"] = None
    except Exception as e:  # scoring is best-effort; generation stats above are still valid
        scores_ok = False
        print(f"[diag] scoring failed: {type(e).__name__}: {e}")

    for r in rows:
        r.pop("prompt_ids")
        r.pop("gen_ids")
        r.pop("ref_ids")
        print(
            f"[diag] p{r['idx']:02d} ref={r['ref_len']:3d} cand={r['cand_len']:3d} fin={r['finish_reason']:6s} "
            f"div={r['first_div']:4d} exact={int(r['text_equal_ref'])} rt_ok={int(r['detok_roundtrip_ok'])}"
            + (
                f" ref_tok={r.get('div_ref_tok')!r} cand_tok={r.get('div_cand_tok')!r} "
                f"lp_gap={r.get('div_logprob_gap')} eager_greedy={r.get('div_eager_greedy_tok')!r}"
                if "div_ref_tok" in r
                else ""
            )
        )
    out = {
        "tag": tag,
        "elapsed_s": round(elapsed, 4),
        "exact_text_match": n_exact,
        "n": len(rows),
        "scoring_ok": scores_ok,
        "rows": rows,
    }
    p = HERE / "runs" / f"diag_{tag}.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[diag] wrote {p}")


if __name__ == "__main__":
    main()
