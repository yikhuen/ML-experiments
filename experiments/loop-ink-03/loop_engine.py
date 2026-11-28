"""Deep-recurrence loop engine for `thinkingmachines/Inkling-2-Mini`.

Inkling-2-Mini's `loop_config` is `core_start=6, core_end=18, num_passes=3, gate_rank=64`:
layers `[6, 18)` form a *weight-tied* recurrent core that the reference implementation
(`transformers.models.inkling2_loop.Inkling2LoopTextModel.forward`) runs `num_passes` times.

Pass 1 runs the core with `messages=None`. Every later pass **restarts from the saved pre-loop
hidden/block states** and is conditioned on the previous pass only through `messages` produced by
`Inkling2LoopMessageAttentionResidual` (learned per-core-layer queries attending over the previous
pass's block states + hidden state). Each pass owns its own slice of the KV cache:

    cache slot(layer_idx, pass t) = num_hidden_layers + (t-1)*num_loop_layers + (layer_idx - core_start)
                                  = 24 + (t-1)*12 + (layer_idx - 6)        for t = 1..P-1 (0-based)

so `len(cache.layers) == 24 + (P-1)*12`. The reference model appends those extra cache layers
*only while* `len(cache.layers) == num_hidden_layers`, which means a **fresh cache must be built
whenever `num_passes` changes** - reusing one silently mis-indexes the per-pass KV. This engine
therefore constructs a new `DynamicCache(config=...)` for every generation.

Because the core is weight-tied, `num_passes` is a free inference-time knob. Running it far past
the trained depth of 3 exposes *overthinking*: `Inkling2LoopMessageGate` computes

    out = (1 - forget_gate) * hidden + message_gate * message ,   forget_gate, message_gate = tanh(.)

so the carry coefficient `(1 - forget_gate)` lies in `(0, 2)`. The carry path is **not a
contraction**, so extra passes can grow the residual stream geometrically and drive the core into
oscillation rather than a fixed point. `mitigated=True` targets exactly that (see MITIGATIONS).

Everything here intervenes through `torch.nn.Module` hooks / wrappers on the *reference* modules;
the upstream forward is never rewritten, so the non-core computation stays bit-for-bit faithful.
"""

from __future__ import annotations

import math
import statistics
from contextlib import ExitStack, contextmanager

import torch

# ----------------------------------------------------------------------------------------------
# `eval_loops.py` (read-only) loads the model with `AutoModelForCausalLM`, but `inkling2_loop` is
# a *multimodal* config and transformers only registers it under `AutoModelForImageTextToText`
# (`AutoModelForCausalLM` carries `Inkling2LoopTextConfig`, not `Inkling2LoopConfig`). Without the
# shim below the evaluator dies with
#   ValueError: Unrecognized configuration class Inkling2LoopConfig ... AutoModelForCausalLM.
# `eval_loops.main()` runs `import loop_engine` *before* `from_pretrained`, so registering here is
# enough and the evaluator stays byte-for-byte unmodified.
#
# NOTE: `exist_ok=True` is required, not cosmetic. `_LazyAutoMapping.register` silently *returns
# without registering* when the config class's `__module__` starts with "transformers." (it guards
# against remote code hijacking native configs) unless `exist_ok=True` is passed.
# ----------------------------------------------------------------------------------------------
try:
    from transformers import AutoModelForCausalLM
    from transformers.models.inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopForConditionalGeneration,
    )

    AutoModelForCausalLM.register(
        Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True
    )
except Exception as _exc:  # pragma: no cover - keep import side effects non-fatal
    print(f"[loop_engine] AutoModelForCausalLM registration shim skipped: {_exc!r}")

from transformers.cache_utils import DynamicCache  # noqa: E402

# Channel tokens of the Inkling-2 chat protocol (verified against tokenizer_config.json).
EOS_ID = 200006  # <|content_model_end_sampling|>
PAD_ID = 199999  # <|endoftext|>
END_MESSAGE_ID = 200010  # <|end_message|>
ANSWER_CHANNEL_PREFIX = "<|message_model|><|content_text|>"

# The model is a reasoning model: left to itself it emits
# `<|message_model|><|content_thinking|>...` and chases the pointer chain in plain text, which
# measures token-level CoT rather than the recurrent core. We append the answer-channel prefix so
# the model must answer *directly*, forcing all multi-hop work into the looped core. That is the
# quantity this experiment is about, and it keeps generations ~4 tokens instead of ~130.
MAX_NEW_TOKENS = 8
REASONING_EFFORT = "none"

TRAINED_PASSES = 3  # Inkling-2-Mini's pretrained loop depth.

# ----------------------------------------------------------------------------------------------
# MITIGATIONS (active only when `mitigated=True`)
#
# M1  carry clamp            `(1 - forget) <- min(1 - forget, 1)`, making the gate carry path
#                            non-expansive instead of allowing a gain of up to 2x per pass.
# M2  pass-indexed damping   message injection scaled by `lambda(t) = min(1, (3/t)**alpha)`, so
#                            passes at or below the trained depth are untouched and deeper passes
#                            make progressively smaller refinements (a contraction).
# M3  residual norm cap      one-sided soft cap keeping the gate output's RMS within `kappa` of
#                            its hidden-state input's RMS.
# M4  adaptive halting       per *token*, once the end-of-core hidden state stops moving
#                            (cosine to the previous pass >= tau), that token's state is frozen for
#                            all remaining passes, so converged tokens cannot drift late.
# ----------------------------------------------------------------------------------------------
MITIGATION_DEFAULTS = {
    "carry_clamp": True,
    "damp_alpha": 0.5,
    "norm_cap_kappa": 1.05,
    "halt_cos_tau": 0.995,
    "halt_min_pass": TRAINED_PASSES,  # never halt before the trained depth
}


def _text_model(model):
    """Return the `Inkling2LoopTextModel` inside the (multimodal) wrapper."""
    for path in (
        lambda m: m.model.language_model,
        lambda m: m.language_model,
        lambda m: m.model,
    ):
        try:
            cand = path(model)
        except AttributeError:
            continue
        if hasattr(cand, "layers") and hasattr(cand, "config") and hasattr(cand.config, "loop_num_passes"):
            return cand
    raise RuntimeError("could not locate Inkling2LoopTextModel inside the loaded model")


def _rms(x: torch.Tensor) -> torch.Tensor:
    """Root-mean-square over the hidden dimension, in fp32."""
    return x.float().pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


class LoopController:
    """Instruments and (optionally) stabilises the weight-tied recurrent core.

    Implemented entirely with module hooks:

    * a pre-hook on the text model resets per-forward state (so pass indices are correct for both
      the prefill and each decode step);
    * a forward hook on the **last core layer** (`core_end - 1`) fires exactly once per pass and is
      where per-pass diagnostics are read and where adaptive halting freezes converged tokens
      (its output is both `previous_hidden_states` for the next pass and, after the final pass, the
      tensor handed to the post-loop layers);
    * wrappers around every `Inkling2LoopMessageGate` in the core apply the carry clamp, the
      pass-indexed damping schedule and the residual-norm cap.
    """

    def __init__(self, text_model, num_passes: int, mitigated: bool, cfg: dict | None = None):
        self.lm = text_model
        self.num_passes = num_passes
        self.mitigated = mitigated
        self.cfg = {**MITIGATION_DEFAULTS, **(cfg or {})}

        tcfg = text_model.config
        self.core_start = tcfg.loop_layer_index_start
        self.core_end = tcfg.loop_layer_index_end

        # --- per-forward state -------------------------------------------------------------
        self._pass_idx = 0          # 1-based index of the core pass currently running
        self._prev_state = None     # end-of-core hidden states of the previous pass
        self._frozen = None         # halted tokens' frozen hidden states
        self._halted = None         # bool mask, shape (batch, seq)
        self._halt_pass = None      # pass index at which each token halted

        # --- accumulated diagnostics (across every forward of every item) ------------------
        # Keyed by pass index; measured on the answer position (last token of the forward).
        self.norm_by_pass: dict[int, list[float]] = {}
        self.cos_by_pass: dict[int, list[float]] = {}
        self.halt_fraction: list[float] = []
        self.halt_pass_mean: list[float] = []
        self.passes_saved: list[float] = []
        # Answer-position trajectory of each prefill forward, for lag-k (cycle) analysis.
        self._traj: list[torch.Tensor] = []
        self.trajectories: list[list[torch.Tensor]] = []

    # -- gate wrapper ----------------------------------------------------------------------
    def _damping(self) -> float:
        """lambda(t): 1.0 up to the trained depth, decaying as (3/t)**alpha beyond it."""
        alpha = self.cfg["damp_alpha"]
        # The core-exit hook increments `_pass_idx` at the *end* of each pass, so while the gates
        # of pass t are running `_pass_idx == t - 1`.
        t = self._pass_idx + 1
        if alpha <= 0.0 or t <= TRAINED_PASSES:
            return 1.0
        return min(1.0, (TRAINED_PASSES / t) ** alpha)

    def _gate_forward(self, gate):
        """Reimplement `Inkling2LoopMessageGate.forward` with M1/M2/M3 applied."""

        def fwd(hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
            # The gates of pass t run while `_pass_idx == t - 1` (the core-exit hook increments at
            # the end of a pass).
            t = self._pass_idx + 1
            # Every mitigation is inert at or below the trained depth, so p <= TRAINED_PASSES is
            # bit-identical to naive. Perturbing the trained computation measurably hurt accuracy
            # (see runlogs/smoke-8item.md, Finding 3).
            beyond = t > TRAINED_PASSES

            hidden_states, message = hidden_states.float(), message.float()
            gate_hidden = torch.cat([gate.norm(hidden_states), gate.norm(message)], dim=-1)
            gate_hidden = gate.down_proj(gate_hidden.to(gate.down_proj.weight.dtype)).float()

            forget_gate = torch.tanh(gate.forget_gate_proj(gate_hidden))
            message_gate = torch.tanh(gate.message_gate_proj(gate_hidden))

            carry = 1.0 - forget_gate
            if beyond and self.cfg["carry_clamp"]:
                # M1: forbid the (0,2) carry gain from exceeding 1 -> non-expansive carry.
                carry = carry.clamp(max=1.0)

            # M2: shrink refinements made beyond the trained depth.
            msg_scale = self._damping() if beyond else 1.0
            out = carry * hidden_states + msg_scale * message_gate * message

            kappa = self.cfg["norm_cap_kappa"]
            if beyond and kappa is not None and kappa > 0:
                # M3: one-sided RMS cap relative to this gate's own hidden-state input.
                limit = kappa * _rms(hidden_states)
                cur = _rms(out)
                out = out * torch.where(cur > limit, limit / cur, torch.ones_like(cur))
            return out

        return fwd

    # -- hooks -----------------------------------------------------------------------------
    def _reset_forward_state(self, *_):
        if self._traj:
            self.trajectories.append(self._traj)
        self._traj = []
        self._pass_idx = 0
        self._prev_state = None
        self._frozen = None
        self._halted = None
        self._halt_pass = None

    def _core_exit_hook(self, _module, _args, output):
        """Fires once per core pass, on the output of core layer `core_end - 1`."""
        self._pass_idx += 1
        t = self._pass_idx
        state = output if isinstance(output, torch.Tensor) else output[0]
        cur = state.float()

        # Diagnostics are recorded on the *prefill* forward only (seq_len > 1). Its last position
        # is the `<|content_text|>` token that must emit the answer, so it is the one position
        # where the whole multi-hop chain has to be resolved latently - a well-defined probe that
        # is directly comparable across loop depths. Decode steps are skipped so the reported
        # curves are not an average over mid-answer positions.
        is_prefill = state.shape[1] > 1
        if is_prefill:
            ans = cur[:, -1, :]
            self._traj.append(ans[0].detach().clone())
            self.norm_by_pass.setdefault(t, []).append(float(ans.norm(dim=-1).mean()))
            if self._prev_state is not None:
                prev_ans = self._prev_state[:, -1, :]
                cos = torch.nn.functional.cosine_similarity(ans, prev_ans, dim=-1)
                self.cos_by_pass.setdefault(t, []).append(float(cos.mean()))

        if not self.mitigated:
            self._prev_state = cur
            return output

        # ---- M4: per-token adaptive halting on state convergence ----
        if self._halted is None:
            self._halted = torch.zeros(cur.shape[:2], dtype=torch.bool, device=cur.device)
            self._halt_pass = torch.full(cur.shape[:2], float(self.num_passes), device=cur.device)
            self._frozen = cur.clone()

        if self._prev_state is not None:
            tok_cos = torch.nn.functional.cosine_similarity(cur, self._prev_state, dim=-1)
            newly = (tok_cos >= self.cfg["halt_cos_tau"]) & (~self._halted)
            if t < self.cfg["halt_min_pass"]:
                newly = torch.zeros_like(newly)
            if newly.any():
                self._halt_pass = torch.where(newly, torch.full_like(self._halt_pass, float(t)), self._halt_pass)
                self._frozen = torch.where(newly.unsqueeze(-1), cur, self._frozen)
                self._halted = self._halted | newly

        # Freeze halted tokens; let the rest keep refining.
        if self._halted.any():
            cur = torch.where(self._halted.unsqueeze(-1), self._frozen, cur)
            self._frozen = torch.where(self._halted.unsqueeze(-1), self._frozen, cur)
        else:
            self._frozen = cur

        self._prev_state = cur

        if t == self.num_passes and is_prefill:
            self.halt_fraction.append(float(self._halted.float().mean()))
            self.halt_pass_mean.append(float(self._halt_pass.mean()))
            # Fraction of (token, pass) core work a true early-exit implementation would skip.
            self.passes_saved.append(
                float((self.num_passes - self._halt_pass).clamp_min(0).mean()) / max(self.num_passes, 1)
            )
        return cur.to(state.dtype)

    @contextmanager
    def installed(self):
        """Install the pre-hook, the core-exit hook and (if mitigated) the gate wrappers."""
        core_layers = list(self.lm.layers[self.core_start : self.core_end])
        exit_layer = core_layers[-1]
        originals: list[tuple[object, object]] = []
        with ExitStack() as stack:
            h_reset = self.lm.register_forward_pre_hook(self._reset_forward_state)
            stack.callback(h_reset.remove)
            h_exit = exit_layer.register_forward_hook(self._core_exit_hook)
            stack.callback(h_exit.remove)

            if self.mitigated:
                for layer in core_layers:
                    for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                        gate = getattr(layer, name, None)
                        if gate is None:
                            continue
                        originals.append((gate, None))
                        gate.forward = self._gate_forward(gate)
                # Remove the instance attribute so the class's bound method is used again.
                stack.callback(lambda: [g.__dict__.pop("forward", None) for g, _ in originals])
            yield self

    # -- reporting -------------------------------------------------------------------------
    def flush(self) -> None:
        """Commit the final forward's trajectory (the pre-hook only commits the previous one)."""
        if self._traj:
            self.trajectories.append(self._traj)
            self._traj = []

    def stats(self) -> dict:
        def agg(d):
            return {str(k): round(statistics.fmean(v), 4) for k, v in sorted(d.items()) if v}

        norms = agg(self.norm_by_pass)
        coss = agg(self.cos_by_pass)
        out: dict = {
            "num_passes": self.num_passes,
            "mitigated": self.mitigated,
            "hidden_norm_by_pass": norms,
            "cos_prev_pass_by_pass": coss,
            # Self-check: the core-exit hook must fire exactly `num_passes` times per forward, so
            # this must equal `num_passes`. A mismatch means the hook did not see every pass and
            # the diagnostics/halting cannot be trusted.
            "passes_observed": len(norms),
            "passes_observed_ok": len(norms) == self.num_passes,
        }
        if norms:
            keys = sorted(int(k) for k in norms)
            first, last = norms[str(keys[0])], norms[str(keys[-1])]
            out["norm_growth_ratio"] = round(last / max(first, 1e-9), 4)
            out["norm_final"] = last
            out["norm_peak"] = round(max(norms.values()), 4)
        if coss:
            seq = [coss[k] for k in sorted(coss, key=int)]
            out["cos_final"] = seq[-1]
            out["cos_min"] = round(min(seq), 4)
            out["cos_mean"] = round(statistics.fmean(seq), 4)
            # Oscillation: how much consecutive-pass similarity itself keeps moving, plus how
            # often it moves *backwards* (a converging core has a monotone, ~flat tail).
            if len(seq) > 1:
                deltas = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
                out["oscillation_index"] = round(statistics.fmean(abs(d) for d in deltas), 5)
                out["cos_decrease_rate"] = round(sum(1 for d in deltas if d < 0) / len(deltas), 4)
            else:
                out["oscillation_index"] = 0.0
                out["cos_decrease_rate"] = 0.0
        if self.mitigated and self.halt_fraction:
            out["halt_fraction"] = round(statistics.fmean(self.halt_fraction), 4)
            out["halt_pass_mean"] = round(statistics.fmean(self.halt_pass_mean), 4)
            out["loop_work_saved_frac"] = round(statistics.fmean(self.passes_saved), 4)
            out["mitigation_cfg"] = {
                k: v for k, v in self.cfg.items() if k != "halt_min_pass"
            }
        return out


def _render(tokenizer, item: dict) -> str:
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": item["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
    )
    return base + ANSWER_CHANNEL_PREFIX


@torch.no_grad()
def run_looped_batch(
    model,
    tokenizer,
    items: list[dict],
    num_passes: int,
    mitigated: bool = False,
    mitigation_cfg: dict | None = None,
) -> dict:
    """Run `items` through Inkling-2-Mini's recurrent core at depth `num_passes`.

    Returns `{"predictions": [str], "norm_stats": {...}}`, where `norm_stats` carries the per-pass
    hidden-state norm growth, consecutive-pass cosine (oscillation) trace and, when mitigated, the
    adaptive-halting statistics.

    Generation is batch-size 1 on purpose. Left-padding a batch changes bf16 reduction order and
    this benchmark sits close to chance, so padded batches gave batch-composition-dependent
    predictions (verified: 2/8 items flipped between batched and unbatched runs). Batch 1 is
    padding-free and exactly reproducible.
    """
    device = next(model.parameters()).device
    lm = _text_model(model)
    prev_passes = lm.config.loop_num_passes
    lm.config.loop_num_passes = int(num_passes)

    ctrl = LoopController(lm, int(num_passes), mitigated, mitigation_cfg)
    preds: list[str] = []
    try:
        with ctrl.installed():
            for item in items:
                enc = tokenizer(_render(tokenizer, item), return_tensors="pt").to(device)
                n_prompt = enc["input_ids"].shape[1]
                # Fresh cache per generation: the reference model only appends the (P-1)*12
                # per-pass core cache layers while len(cache.layers) == num_hidden_layers.
                out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    eos_token_id=[EOS_ID, END_MESSAGE_ID],
                    pad_token_id=PAD_ID,
                    cache=DynamicCache(config=model.config),
                )
                preds.append(
                    tokenizer.decode(out[0, n_prompt:], skip_special_tokens=True).strip()
                )
    finally:
        lm.config.loop_num_passes = prev_passes

    ctrl.flush()
    stats = ctrl.stats()
    stats["n_items"] = len(items)
    stats["max_new_tokens"] = MAX_NEW_TOKENS
    stats["protocol"] = "forced answer channel (no CoT scratchpad), greedy, batch=1"
    # `trajectories` holds raw tensors for offline cycle analysis; it is deliberately kept out of
    # `norm_stats` so the evaluator's JSON report stays serialisable.
    return {"predictions": preds, "norm_stats": stats, "trajectories": ctrl.trajectories}
