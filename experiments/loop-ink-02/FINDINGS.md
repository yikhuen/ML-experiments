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

Two components, each targeting a measured pathology:

**(a) Damped carry** — `λ = (2/(P-1))^0.4`, scaling the cross-pass message.
Krasnoselskii–Mann under-relaxation: shrink the per-pass step so deep iteration
stays near the regime the gates were trained in. This targets the envelope decay.
The exponent interpolates between no damping (γ=0, collapses at depth) and strict
injection-budget matching (γ=1, over-damps and starves the core). **λ = 1.0
exactly at P=3**, so the mitigated arm reduces to the naive arm at the trained
depth and cannot flatter itself there.

**(b) Phase-snapped readout** — freeze the state handed to the post-loop layers
at the largest multiple of 3 ≤ P. Targets the limit cycle. All P passes still
execute, so this is a readout choice, not a depth reduction; `metrics.json`
reports `requested_passes`, `executed_passes` and `readout_pass` separately.

Selected on a **held-out dev split** (64 items, benchmark seeds 7777/1234,
disjoint from the evaluator's 2026) to avoid tuning on the test set.
