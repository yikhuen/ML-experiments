# Experiment notes / design log

## Protocol choice: forced answer channel (no CoT scratchpad)

Inkling-2-Mini is a reasoning model. Left to itself it emits
`<|message_model|><|content_thinking|>…` and **solves the pointer chain in plain text**:

```
<|content_thinking|>Start N08. Hop1: N08->N21. Hop2: N21->N33. Hop3: N33->N42.
Hop4: N42->N07. Final N07.<|end_message|><|content_text|>N07
```

Even at `reasoning_effort="none"` it wrote ~135 thinking tokens. That is a problem for this
experiment in two ways:

1. **It measures the wrong thing.** The hop-chasing happens token-by-token in the scratchpad, so
   accuracy reflects CoT ability and the recurrent core's depth barely registers. A loop-depth
   scaling study needs the multi-hop work to happen *latently*, inside the core.
2. **It does not fit the budget.** 26 s/item x 32 items x 6 depths x 2 modes is ~2.8 h, and
   `run_gpu.py` caps a single call at 900 s. The evaluator is one unmodifiable script, so the
   whole grid must fit in one call.

So `loop_engine` appends `<|message_model|><|content_text|>` to the rendered prompt, forcing the
answer channel directly. Generations drop to ~4 tokens and all multi-hop computation is pushed
into the looped core — exactly the quantity of interest.

**Tradeoff, stated plainly:** this is mildly off-distribution (the model was trained to think
first), and absolute accuracy is therefore low. It is *not* a measure of Inkling-2-Mini's
multi-hop ability in normal use. It is a controlled probe of latent recurrent computation, and
since every depth and both modes share the identical protocol, the depth effect is cleanly
isolated. One visible symptom of the off-distribution push: at large naive depth the model starts
leaking thinking text into the answer channel (`"N21We need a"`).

## Why batch size 1

Left-padding a batch changes bf16 reduction order, and this benchmark sits close to chance, so
predictions became dependent on batch composition: in a direct test, 2 of 8 items flipped between
a batch-of-8 run and one-at-a-time runs (both flips on near-chance 8-hop items). The relative
position bias is translation-invariant so left padding is not *logically* wrong here, but
batch-composition-dependent results are not acceptable for a scaling study. Batch 1 is
padding-free and exactly reproducible; it costs wall-clock but fits the budget.

## Why hooks rather than a rewritten forward

`Inkling2LoopTextModel.forward` runs the whole loop internally. Rewriting it would risk silently
diverging from the reference implementation (masks, relative distances, block-state accumulation,
per-pass `cache_offset`). Instead everything is done with module hooks:

* **pre-hook on the text model** — resets per-forward pass state, so pass indices are right for
  the prefill and for every decode step;
* **forward hook on core layer 17** (`core_end - 1`) — fires exactly once per pass. Its output is
  both `previous_hidden_states` for the next pass *and*, after the final pass, the tensor handed
  to the post-loop layers, which makes it the correct and only place to read per-pass diagnostics
  and to freeze halted tokens;
* **wrappers on the four `Inkling2LoopMessageGate`s per core layer** — carry clamp, damping
  schedule, residual-norm cap.

Non-core computation stays bit-for-bit faithful to upstream. A built-in check: the hook must fire
exactly `num_passes` times per forward, so `hidden_norm_by_pass` has exactly `num_passes` entries
(and `cos_prev_pass_by_pass` has `num_passes - 1`). An empty dict would mean the hook never fired.

## Statistical power

The evaluator's benchmark is n=32, so a 95% CI half-width at acc≈0.22 is **±0.14** (≈4.6 items).
Single-item differences are noise. Any headline claim is therefore re-checked on 96 extra items
from three further benchmark seeds (`calibrate.py robust`), and reported with that caveat.

## Diagnostics recorded

Measured on the **prefill** forward only, at its last position — the `<|content_text|>` token that
must emit the answer, i.e. the one position where the entire chain has to be resolved latently.
Decode steps are excluded so the curves are not averaged over mid-answer positions.

* `hidden_norm_by_pass` — L2 norm of the end-of-core hidden state per pass; `norm_growth_ratio`
  is last/first.
* `cos_prev_pass_by_pass` — cosine between consecutive passes' end-of-core states. A converging
  core gives a monotone tail rising toward 1; an oscillating one does not.
* `oscillation_index` — mean |Δcosine| between consecutive passes; `cos_decrease_rate` — fraction
  of pass steps where the cosine *fell*.
* `halt_fraction`, `halt_pass_mean`, `loop_work_saved_frac` — adaptive-halting behaviour
  (mitigated only).
