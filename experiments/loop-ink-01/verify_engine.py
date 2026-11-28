"""Correctness gate for `loop_engine.py`. Run this before trusting any metric.

  V1  The instrumented `_looped_text_forward` is BIT-EXACT against the upstream
      `Inkling2LoopTextModel.forward` with mitigations off, at p = 1, 3, 6 (p=3 is the shipped
      config). This is what makes "naive" a faithful baseline rather than a reimplementation.
  V2  Per-pass KV/conv cache indexing: `len(cache.layers) == 24 + (p-1)*12`, every layer holds the
      whole sequence after prefill, each pass's layers are distinct objects holding *different*
      keys (so no pass is overwriting another's slot), and after a decode step EVERY pass's layers
      advanced by exactly one token (this is what a skipped pass would break).
  V3  `LoopControl.active` is False for neutral knobs, and the mitigated path changes the output
      only where it is supposed to.
  V4  Halting bookkeeping: halt_tau=inf with min_passes=2 gives exactly 2 effective passes.
  V5  Greedy decoding is run-to-run deterministic for a fixed batch, so the only measurement
      noise is batch composition (bf16 reduction order).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

import loop_engine as eng  # noqa: E402  (registers the arch mapping on import)
from eval_loops import make_multihop_benchmark  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
failures: list[str] = []


def log(*a):
    print(*a, flush=True)


def check(name: str, ok: bool, detail: str = "") -> None:
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    tm = eng.get_text_model(model)
    log("text model:", type(tm).__name__, "| layers:", len(tm.layers))

    items = make_multihop_benchmark()
    texts = [eng.render_prompt(tok, it["prompt"]) for it in items[8:12]]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    n_tok = enc["input_ids"].shape[1]
    log("probe batch:", tuple(enc["input_ids"].shape))

    def logits_for(p: int, patched: bool, ctrl=None, record=False):
        tm.config.loop_num_passes = p
        if patched:
            eng.install(model)
            tm._engine_ctrl = ctrl or eng.NAIVE
            tm._engine_traj = eng._Trajectory() if record else None
        else:
            eng.uninstall(model)
        with torch.no_grad():
            out = model(**enc, use_cache=False)
        traj = getattr(tm, "_engine_traj", None)
        if patched:
            tm._engine_traj = None
        return out.logits.float(), (traj.summary() if traj is not None else None)

    # ---- V1: bit-exactness vs upstream ----
    log("\nV1  instrumented forward == upstream forward (mitigations off)")
    for p in (1, 3, 6):
        ref, _ = logits_for(p, patched=False)
        got, series = logits_for(p, patched=True, record=True)
        diff = (ref - got).abs().max().item()
        check(f"p={p} bit-exact", diff == 0.0, f"max|dlogit|={diff:.3e}")
        npass = len(series["prefill"]["rms"]["value"])
        check(f"p={p} trajectory has {p} passes", npass == p, f"got {npass}")
    del ref, got

    # ---- V2: per-pass cache indexing ----
    log("\nV2  per-pass KV/conv cache indexing")
    from transformers.cache_utils import DynamicCache

    for p in (1, 3, 6):
        tm.config.loop_num_passes = p
        eng.install(model)
        tm._engine_ctrl = eng.NAIVE
        tm._engine_traj = None
        cache = DynamicCache(config=tm.config)
        with torch.no_grad():
            model(**enc, cache=cache, use_cache=True)
        want = 24 + (p - 1) * 12
        check(f"p={p} cache layer count", len(cache.layers) == want, f"{len(cache.layers)} vs {want}")
        lens = [c.get_seq_length() for c in cache.layers]
        check(f"p={p} all layers hold full prefill", set(lens) == {n_tok}, f"lens={sorted(set(lens))}")

        if p > 1:
            # layer 6 of each pass: pass0 -> cache idx 6, pass j -> 24 + (j-1)*12 + 0
            idxs = [6] + [24 + (j - 1) * 12 for j in range(1, p)]
            keys = [cache.layers[i].keys for i in idxs]
            distinct_objs = len({id(k) for k in keys}) == len(keys)
            check(f"p={p} per-pass slots are distinct objects", distinct_objs)
            pairwise = [
                (keys[a].float() - keys[b].float()).abs().max().item()
                for a in range(len(keys))
                for b in range(a + 1, len(keys))
            ]
            check(
                f"p={p} per-pass keys differ (no slot clobbering)",
                all(d > 0 for d in pairwise),
                f"min pairwise max|dk|={min(pairwise):.3e}",
            )

        # one decode step must advance EVERY pass's cache layers by exactly one token
        nxt = torch.full((enc["input_ids"].shape[0], 1), 1000, device="cuda", dtype=torch.long)
        mask = torch.cat([enc["attention_mask"], torch.ones_like(nxt)], dim=1)
        with torch.no_grad():
            model(input_ids=nxt, attention_mask=mask, cache=cache, use_cache=True)
        lens2 = [c.get_seq_length() for c in cache.layers]
        check(f"p={p} decode step advances all pass caches", set(lens2) == {n_tok + 1}, f"lens={sorted(set(lens2))}")
        del cache

    # ---- V3: mitigation activation ----
    log("\nV3  mitigation activation")
    neutral = eng.LoopControl(damp_beta=1.0, renorm_alpha=0.0, halt_tau=0.0, message_scale=1.0)
    check("neutral control is inactive", not neutral.active)
    check("calibrated MITIGATED is active", eng.MITIGATED.active, str(eng.MITIGATED))
    ref, _ = logits_for(6, patched=False)
    same, _ = logits_for(6, patched=True, ctrl=neutral)
    check("neutral mitigation == upstream", (ref - same).abs().max().item() == 0.0)
    mit, _ = logits_for(6, patched=True, ctrl=eng.MITIGATED)
    d_mit = (ref - mit).abs().max().item()
    check("calibrated mitigation changes logits", d_mit > 0.0, f"max|dlogit|={d_mit:.3f}")

    # The construction guarantee: mitigations touch only the EXTRAPOLATED passes, so every pass
    # count inside the trained regime must come out bit-identical to naive.
    log(f"    native_passes={eng.MITIGATED.native_passes}")
    for p in (1, 2, 3):
        refp, _ = logits_for(p, patched=False)
        mitp, _ = logits_for(p, patched=True, ctrl=eng.MITIGATED)
        d = (refp - mitp).abs().max().item()
        check(f"p={p} (trained regime) mitigated == naive bit-exact", d == 0.0, f"max|dlogit|={d:.3e}")
    ref4, _ = logits_for(4, patched=False)
    mit4, _ = logits_for(4, patched=True, ctrl=eng.MITIGATED)
    d4 = (ref4 - mit4).abs().max().item()
    check("p=4 (first extrapolated pass) mitigated != naive", d4 > 0.0, f"max|dlogit|={d4:.3f}")

    # ---- V4: halting bookkeeping ----
    log("\nV4  halting bookkeeping")
    always = eng.LoopControl(damp_beta=1.0, renorm_alpha=0.0, halt_tau=1e9, min_passes=2, message_scale=1.0)
    _, series = logits_for(6, patched=True, ctrl=always, record=True)
    eff = series["prefill"]["mean_halt_depth"]["value"][-1]
    # halting is confined to the extrapolated regime, so the earliest possible halt is after the
    # last native pass -> 3 effective passes, not min_passes=2.
    check("halt_tau=inf -> 3 effective passes (native regime floor)", abs(eff - 3.0) < 1e-6, f"eff={eff}")
    never = eng.LoopControl(damp_beta=0.9, halt_tau=0.0)
    _, series = logits_for(6, patched=True, ctrl=never, record=True)
    eff = series["prefill"]["mean_halt_depth"]["value"][-1]
    check("halt_tau=0 -> all 6 passes effective", abs(eff - 6.0) < 1e-6, f"eff={eff}")

    # ---- V5: decode determinism ----
    log("\nV5  greedy decode determinism (same batch, twice)")
    for mitigated in (False, True):
        a = eng.run_looped_batch(model, tok, items[:8], num_passes=6, mitigated=mitigated, record=False)
        b = eng.run_looped_batch(model, tok, items[:8], num_passes=6, mitigated=mitigated, record=False)
        check(
            f"mitigated={mitigated} reproducible",
            a["predictions"] == b["predictions"],
            f"{a['predictions']}",
        )

    log("\n" + ("ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
