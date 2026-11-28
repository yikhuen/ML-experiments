# Deep-Recurrence Scaling in `thinkingmachines/Inkling-2-Mini`

Overthinking in a looped transformer's recurrent core: what actually breaks, and
what fixes it. All numbers from an H100 80GB via `scripts/run_gpu.py`.

## 1. The architecture, as actually implemented

Verified by reading the installed `transformers.models.inkling2_loop`
(transformers 5.24.1) and the checkpoint `config.json`. The model's
`loop_config` is exactly as documented: `core_start=6, core_end=18,
num_passes=3, gate_rank=64` (plus `is_varloop=false`).

| | |
|---|---|
| Layers 0–5 | pre-loop |
| Layers 6–17 | **recurrent core** (12 layers = two 6-layer attention-residual blocks) |
| Layers 18–23 | post-loop |
| Params | 26.4B (MoE, 128 experts, 8 active), ~51 GiB bf16 |

Two facts about the core drive everything below:

1. **Passes do not stack residually.** Pass 1 runs the core with
   `messages=None`. Every later pass *restarts from the pre-loop snapshot*, and
   the only state carried across passes is a gated "message" — a learned-query
   attention (`message_input`) over the previous pass's mid-core block state and
   end-of-core hidden state. Each loop layer mixes it in at four sites (q/k/v/mlp)
   as `(1 - forget_gate) * h + message_gate * message`, both gates `tanh`-bounded.
   So the core is a **fixed-point-style iteration**, not a deepening residual
   stack — and because `(1 - forget_gate) ∈ (0, 2)`, it is *not* a contraction.

2. **Every pass owns its own KV *and short-convolution* cache**, indexed by
   `cache_offset = num_hidden_layers + (pass-1)*num_loop_layers - loop_start`.
   The extra layers are appended once, guarded by
   `len(cache.layers) == num_hidden_layers`.

Consequence (2) is a trap for mitigation design: running a *different number of
passes for different tokens* would leave later passes' caches missing entries for
halted tokens, silently corrupting attention for every subsequent token. So every
mitigation here **executes all P passes for all tokens** and intervenes only on
what is carried and on which pass's state is read out.

## 2. Infrastructure findings (required to run the benchmark at all)

* `AutoModelForCausalLM.from_pretrained(MODEL_ID)` — exactly what the read-only
  `eval_loops.py` calls — **fails**: transformers registers only
  `Inkling2LoopTextConfig` for `AutoModelForCausalLM`, not the top-level
  multimodal `Inkling2LoopConfig`. Since `eval_loops.py` does `import loop_engine`
  before loading, `loop_engine` registers the mapping at import time, which makes
  the evaluator work unmodified.
* The checkpoint declares `quant_method: "modelopt"` (NVFP4), which transformers
  does not recognise and **skips**. Despite the scary warning the load is
  faithful: experts materialise as bf16 with **0 missing / 0 unexpected /
  0 mismatched keys**.
* `reasoning_effort="none"` does **not** suppress the thinking block. The model
  still emits `<|content_thinking|>`, so a short generation is truncated mid-CoT
  and `extract_node()` (which takes the *last* `N\d\d` match) reads a node ID out
  of the reasoning text — pure noise. The engine instead forces an empty thinking
  block and opens a text block, so the model commits to an answer immediately.
  This isolates what the *recurrent core* computes latently, which is the object
  of study, and is applied identically to both arms.

## 3. Verification: the requested depth really runs

`verify_and_diagnose.py`:

* **V1 — instrumentation is exact.** The engine's replacement forward is
  bit-identical to the stock one with mitigation off: `max |Δlogit| = 0.0`,
  full argmax agreement.
* **V2 — no silent clamping.** For `P ∈ {1,3,6,9,12,16,24}`, the core executes
  exactly `P` passes with `cache_layers == 24 + (P-1)*12` (24→300). Depth is
  *not* clamped to the checkpoint's 3.
* **V3 — batching.** Batch-1 and batch-8 disagree on ~3/32 items. This is **not**
  padding leakage: all prompts in a hop bucket have identical length, and an item
  flips even in a zero-padding batch of 2. It is bf16 batch-shape reduction
  nondeterminism on borderline argmaxes. Mitigated by bucketing on *exact* token
  length (zero padding), used identically in both arms. **It also sets a noise
  floor: on 32 items, ~±3 items (±0.09 accuracy) is not a real difference.**

## 4. Mechanism: it is a limit cycle, not norm blow-up

Per-pass early-exit readout through the real post-loop layers + `lm_head`
(prompt suffixed with `"N"` so the next token *names* the node):

| pass | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 9 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | .000 | .031 | **.219** | .000 | .031 | **.312** | .000 | .031 | .000 | .000 |
| gold rank | 14.1 | 8.9 | 5.5 | 16.2 | 10.1 | 5.7 | 20.5 | 9.4 | 20.9 | 16.4 |
| state RMS | 5.13 | 4.89 | 4.69 | 2.81 | 4.74 | 3.91 | 2.69 | 2.99 | 3.01 | 2.67 |

* **Norm growth does not explain it.** The end-of-core RMS *shrinks*: growth
  ratio **0.52** at P=16. There is no blow-up to clamp. Enabling norm
  stabilization gave no consistent dev gain — consistent with this.
* **It is a period-3 limit cycle**, period = the trained pass count. Accuracy
  peaks at passes ≡ 0 (mod 3) and troughs one pass later; gold rank improves
  within each 3-pass phase, then resets *worse*. `P=16` is the worst case
  because `16 % 3 == 1`.
* **The answer flip-flops.** Over 16 passes: mean 7.4 argmax changes, 4.6 distinct
  answers per item, 47% of items never settle.
* **The model becomes confidently wrong.** Top-1 logprob rises −0.29 → −0.03
  (near-certain) while gold logprob falls −13.9 → −27.8. This is the signature of
  overthinking: rising confidence, falling correctness.
* **The envelope decays.** Even on-phase, accuracy fades (pass 3 .219, pass 6
  .312, pass 9 .031, pass 12 .000), so phase alignment alone cannot save depth.
* **Convergence halting is inapplicable.** Relative state change never drops
  below 0.05, so halting was bit-identical to no halting at every ε tried. There
  is no convergence to detect — a direct corollary of the limit cycle.

## 5. Mitigation

Three components, each targeting a measured pathology. None changes the number
of passes executed; all are exact identities at the trained depth P=3.

**(a) Damped carry** — `λ = (2/(P-1))^γ`, γ = 0.25, scaling the cross-pass
message. Krasnoselskii–Mann under-relaxation: shrink the per-pass step so deep
iteration stays near the regime the gates were trained in. This targets the
envelope decay. The exponent interpolates between no damping (γ=0, collapses at
depth) and strict injection-budget matching (γ=1, over-damps and starves the
core). **λ = 1.0 exactly at P=3**, so the mitigated arm reduces to the naive arm
at the trained depth and cannot flatter itself there.

**(b) Phase-snapped readout** — freeze the state handed to the post-loop layers
at the largest multiple of 3 ≤ P. Targets the limit cycle. All P passes still
execute, so this is a readout choice, not a depth reduction; `metrics.json`
reports `requested_passes`, `executed_passes` and `readout_pass` separately.

**(c) Phase-aligned depth ensembling** — hand the post-loop layers the mean of
the on-phase end-of-core states (passes 3, 6, 9, … ≤ readout), rescaled to the
RMS of the last one. This is Cesàro averaging restricted to the cycle's good
phase: extra depth buys more on-phase samples rather than more drift. At P=3
it averages exactly one state, so it is again an identity.

### Selection (held-out dev split only)

Calibrated on **64 dev items** (benchmark seeds 7777/1234, disjoint from the
evaluator's 2026). `calibrate.py` swept λ cheaply via cache-free early-exit
readout; `sweep_dev.py` then compared finalists through the **exact
`run_looped_batch` generate path** the evaluator uses. (Naive and A reproduced
`validation.json` bit-for-bit across separate jobs, so the path is
deterministic.)

| dev, 64 items | P3 | P6 | P9 | P12 | P16 | mean P≥6 | min P≥6 | flip p12/p16 |
|---|---|---|---|---|---|---|---|---|
| naive | .219 | .234 | .078 | .000 | .000 | .078 | .000 | 1.00 / 1.00 |
| A: γ.4 + snap | .219 | .234 | .188 | .219 | .188 | .207 | .188 | .43 / .43 |
| B: γ.25 + snap | .219 | **.281** | .141 | .156 | .188 | .191 | .141 | .57 / .57 |
| C: γ.4 + snap + mean | .219 | .172 | .188 | .156 | .188 | .176 | .156 | .57 / .43 |
| **D: γ.25 + snap + mean** | .219 | .266 | **.203** | **.234** | **.219** | **.231** | **.203** | **.36 / .36** |

The selection criterion was **depth robustness** — mean and worst-case accuracy
over P ≥ 6 plus flip rate — because that is what "overthinking mitigation"
means. It was *not* single-depth peak accuracy (the scalar `eval_loops.py`
headlines); B would have won on that and then drifted again by P=9. D wins
all three robustness criteria. The knobs interact: lighter damping lifts
moderate depth but stops holding deep passes on its own (B); ensembling is what
holds them at γ=.25, while at γ=.4 it over-smooths an already-damped iteration
(C < A). **D's margin over A is ~1–2 of 64 dev items — preferred, not proven.**

`validation.json` is the earlier end-to-end check of config A and is kept for
provenance; `sweep_dev.json` supersedes it.

## 6. Results on the evaluator's test split

`python eval_loops.py` (read-only, 32 items, seed 2026) on H100 → `metrics.json`.
Run once, after the dev selection was frozen.

| test, 32 items | P1 | P3 | P6 | P9 | P12 | P16 | peak | flip p12 / p16 |
|---|---|---|---|---|---|---|---|---|
| naive | .000 | .219 | .250 | .062 | .000 | .031 | .250 | 1.00 / .86 |
| mitigated (D) | .000 | .219 | .156 | .281 | **.312** | .281 | **.312** | **.29 / .43** |

`mitigated_gain_over_p3 = +0.094` (peak .312 at P=12 vs naive P=3 .219).

Every one of the 12 runs reports `executed_passes == P` and
`cache_layers == 24 + (P-1)·12`; P=16 reads out at pass 15 with 5 averaged
on-phase states. P=3 is identical across arms, as designed.

How to read this, honestly:

* **The robust result is that deep recurrence no longer collapses.** Naive
  P9/P12/P16 = .062/.000/.031; mitigated = .281/.312/.281. That is a 7–9 item
  swing at each depth, it replicates the dev pattern, and it is well clear of
  the noise floor. The p12 flip rate falls from 1.00 to 0.29.
* **The peak gain (+3 items) sits right at the ±3-item noise floor** from V3.
  It is consistent with "extra depth helps once the limit cycle is controlled",
  but 32 items cannot establish it.
* **P=6 regressed on test** (.156 vs naive .250, −3 items), where dev predicted
  a small gain (.266 vs .234). At P=6 the method averages only two states, so it
  is the depth where ensembling has the least to work with and damping still
  bites. Read it as noise-level disagreement, not a reliable P=6 win.
* Absolute accuracy stays low (latent-only readout, no CoT; chance ≈ 0.05–0.11).
