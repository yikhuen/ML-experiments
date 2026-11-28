"""Looped-inference engine for `thinkingmachines/Inkling-2-Mini`.

Architecture facts established by direct inspection of the installed
`transformers.models.inkling2_loop` implementation (transformers 5.24.1) and the
checkpoint's `config.json` (`loop_config`: core_start=6, core_end=18,
num_passes=3, gate_rank=64, is_varloop=false):

* Layers 0-5 are pre-loop, layers 6-17 are the recurrent core (12 layers,
  exactly two 6-layer attention-residual blocks), layers 18-23 are post-loop.
* Pass 1 runs the core with `messages=None`. Passes 2..P **restart from the
  pre-loop snapshot** (`pre_loop_hidden_states`, `pre_loop_block_states`) and
  the *only* information carried across passes is a gated "message" produced by
  `message_input` (a learned-query attention over the previous pass's
  mid-core block state and end-of-core hidden state).
* Each loop layer mixes the message in at four sites (q/k/v/mlp) via
  `Inkling2LoopMessageGate`: `(1 - forget_gate) * h + message_gate * message`,
  with both gates `tanh`-bounded, so the carry is *not* a contraction and can
  amplify.
* Each pass owns its own KV **and short-convolution** cache layers, indexed by
  `cache_offset = num_hidden_layers + (pass_idx - 1) * num_loop_layers - loop_start`.
  Those extra layers are appended once, guarded by
  `len(cache.layers) == num_hidden_layers`.

Two consequences drive this implementation:

1. `loop_num_passes` is read from the config *inside* `forward`, and every
   message/gate parameter is sized by `(core_end - core_start)` rather than by
   the pass count, so arbitrary P needs no new weights. But because the cache
   append is guarded, P must be fixed **before** the cache for a sequence is
   created; mutating it mid-generation would silently reuse a cache built for
   the old P. `executed_passes` below is recorded from inside the forward so the
   report can *prove* the requested depth actually ran.
2. Any mitigation must keep every per-pass cache length-aligned. Running a
   different number of passes for different tokens would leave later passes'
   KV/conv caches missing entries for halted tokens, silently corrupting
   attention for every subsequent token. So all mitigations here **execute all P
   passes for all tokens** and instead intervene on the state that is carried
   and on which pass's state is handed to the post-loop layers.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import torch

# ---------------------------------------------------------------------------
# AutoModelForCausalLM registration.
#
# `eval_loops.py` (read-only) calls
#   AutoModelForCausalLM.from_pretrained("thinkingmachines/Inkling-2-Mini", ...)
# but transformers only registers `Inkling2LoopTextConfig` for AutoModelForCausalLM,
# not the top-level multimodal `Inkling2LoopConfig`, so that call raises
# "Unrecognized configuration class ... for this kind of AutoModel".
# `eval_loops.py` does `import loop_engine` *before* loading the model, so
# registering the mapping at import time is enough to make the read-only
# evaluator work unmodified.
# ---------------------------------------------------------------------------
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopTextModel,
    get_relative_distance,
)

try:
    AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)
except Exception:  # pragma: no cover - already registered
    pass


# ---------------------------------------------------------------------------
# Mitigation / instrumentation state
# ---------------------------------------------------------------------------

TRAINED_NUM_PASSES = 3  # checkpoint's loop_config.num_passes
# Passes that actually *receive* a message in the trained configuration.
TRAINED_MESSAGE_PASSES = TRAINED_NUM_PASSES - 1


@dataclass
class MitigationConfig:
    """Knobs for overthinking mitigation. All are no-ops when `enabled=False`.

    The configuration actually used by the evaluator's mitigated arm is
    `SELECTED_MITIGATION` below, chosen on a held-out dev split (different
    benchmark seeds from the one `eval_loops.py` evaluates on).
    """

    enabled: bool = False

    # (1) Damped carry / loop-gate scaling.
    #
    # The core is a fixed-point-style iteration whose per-pass update is gated by
    # tanh-bounded gates trained for exactly TRAINED_MESSAGE_PASSES message
    # injections. Scaling the message by `damp` is Krasnoselskii-Mann style
    # under-relaxation: it shrinks the per-pass step so the iteration is closer
    # to a contraction. `budget_match=True` sets
    #     damp = (TRAINED_MESSAGE_PASSES / (P - 1)) ** budget_gamma
    # which preserves the total message-injection budget the model was trained
    # with and is exactly 1.0 at P == TRAINED_NUM_PASSES (so the mitigated run
    # reduces to the naive run at the trained depth).
    damp: float = 1.0
    budget_match: bool = True
    budget_gamma: float = 1.0
    damp_floor: float = 0.0

    # (2) Residual norm stabilization: rescale each pass's end-of-core hidden
    # state (per token) toward the RMS of pass 1's end-of-core state. 0 = off,
    # 1 = fully pinned to the pass-1 scale.
    norm_stabilize: float = 0.0

    # (3) Per-token adaptive halting on state convergence. Once a token's
    # relative end-of-core state change drops below `halt_eps`, that token's
    # core output is frozen and later passes can no longer degrade it. All P
    # passes still execute for all tokens, so every per-pass KV/conv cache stays
    # length-aligned (see module docstring).
    halt_eps: float = 0.0  # 0 disables halting
    halt_patience: int = 1  # consecutive converged passes required to freeze

    # (3b) Phase-snapped readout. The core's answer distribution runs a limit
    # cycle whose period equals the trained pass count (measured: 3), so
    # accuracy peaks at passes that are multiples of it and troughs one pass
    # later. Freezing the readout at the largest multiple of `phase_period`
    # that is <= P lands the exit on a trained-phase-aligned state. All P passes
    # still execute, so this is a readout choice, not a reduction in depth --
    # `norm_stats` reports requested, executed and readout passes separately.
    phase_snap: bool = False
    phase_period: int = TRAINED_NUM_PASSES

    # (4) Cesaro (running-mean) averaging of end-of-core states across passes,
    # which damps limit-cycle oscillation that plain iteration cannot escape.
    cesaro: float = 0.0  # 0 = off, 1 = full running mean

    # (5) Phase-aligned depth ensembling. Averaging over a limit cycle's *phase*
    # is the natural refinement of Cesaro averaging when the cycle's period is
    # known: average the end-of-core states at passes that are multiples of
    # `phase_period` (3, 6, 9, ...) and hand that mean to the post-loop layers,
    # instead of any single pass's state. The number of averaged states grows
    # with P, so depth buys variance reduction rather than more drift. At
    # P == phase_period there is exactly one such pass, so this is again an
    # identity at the trained depth. `phase_mean_renorm` optionally rescales the
    # mean back to the RMS of the last averaged state, since averaging
    # decorrelated states shrinks the norm.
    phase_mean: bool = False
    phase_mean_renorm: bool = False

    def resolve_damp(self, num_passes: int) -> float:
        if not self.enabled:
            return 1.0
        d = self.damp
        if self.budget_match and num_passes > 1:
            d = d * (TRAINED_MESSAGE_PASSES / (num_passes - 1)) ** self.budget_gamma
        return float(min(1.0, max(self.damp_floor, d)))

    def resolve_readout_pass(self, num_passes: int) -> int:
        """Which pass's core state is handed to the post-loop layers."""
        if not self.enabled or not self.phase_snap or num_passes < self.phase_period:
            return num_passes
        return max(self.phase_period, (num_passes // self.phase_period) * self.phase_period)


@dataclass
class LoopStats:
    """Per-pass diagnostics collected from inside the instrumented forward."""

    executed_passes: int = 0
    requested_passes: int = 0
    cache_layers_after: int = 0
    core_layer_visits: int = 0
    # end-of-core state series (means over batch+positions), one entry per pass
    rms: list[float] = field(default_factory=list)
    cos_prev: list[float] = field(default_factory=list)
    rel_delta: list[float] = field(default_factory=list)
    frozen_frac: list[float] = field(default_factory=list)
    damp_used: float = 1.0
    n_forwards: int = 0
    phase_mean_n: int = 0


class LoopController:
    """Installs an instrumented replacement for `Inkling2LoopTextModel.forward`.

    The body is a faithful transcription of the installed transformers 5.24.1
    implementation (verified against `inspect.getsource`), with three additions:
    per-pass statistics, message damping, and carried-state stabilization /
    per-token freezing. With `MitigationConfig(enabled=False)` and damp == 1.0
    the computation is numerically identical to the stock forward.
    """

    def __init__(self, model):
        self.model = model
        self.text_config = model.config.text_config
        self.num_passes = int(self.text_config.loop_num_passes)
        self.mit = MitigationConfig()
        self.stats = LoopStats()
        self._collect = False  # only gather per-pass series on demand (prefill)
        self._installed = False

    # -- installation -------------------------------------------------------
    def install(self):
        if self._installed:
            return
        controller = self

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            inputs_embeds=None,
            use_cache=None,
            **kwargs,
        ):
            return controller._forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        self._orig_forward = Inkling2LoopTextModel.forward
        Inkling2LoopTextModel.forward = forward
        self._installed = True

    def uninstall(self):
        if self._installed:
            Inkling2LoopTextModel.forward = self._orig_forward
            self._installed = False

    # -- configuration ------------------------------------------------------
    def set_passes(self, num_passes: int):
        """Set the pass depth. Must happen before a sequence's cache is built."""
        self.num_passes = int(num_passes)
        self.text_config.loop_num_passes = int(num_passes)

    def reset_stats(self, collect: bool = True):
        self.stats = LoopStats(requested_passes=self.num_passes)
        self._collect = collect

    # -- the instrumented forward ------------------------------------------
    def _forward(
        self,
        mod,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        # `merge_with_config_defaults` normally fills `use_cache` from config;
        # replicate that single behaviour since we bypass the decorator stack.
        if use_cache is None:
            use_cache = getattr(mod.config, "use_cache", True)
        # Tolerate the deprecated kwarg name that `deprecate_kwarg` would map.
        if cache is None and kwargs.get("past_key_values") is not None:
            cache = kwargs.pop("past_key_values", None)
        kwargs.pop("past_key_values", None)

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = mod.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=mod.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": mod.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }

        loop_start = mod.config.loop_layer_index_start
        loop_end = mod.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start
        num_passes = mod.config.loop_num_passes

        if cache is not None and len(cache.layers) == mod.config.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (num_passes - 1)]

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        # ---- pre-loop layers (0 .. loop_start-1) -------------------------
        for decoder_layer in mod.layers[:loop_start]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        mit = self.mit
        damp = mit.resolve_damp(num_passes)
        executed = 0

        # ---- first core pass (no messages) -------------------------------
        for decoder_layer in mod.layers[loop_start:loop_end]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states
        executed += 1

        pass1_rms = _per_token_rms(hidden_states)
        self._record(hidden_states, None, 0.0)

        # Mitigation bookkeeping (all tokens still run every pass).
        readout_pass = mit.resolve_readout_pass(num_passes)
        use_freeze = mit.enabled and (mit.halt_eps > 0 or readout_pass < num_passes)
        use_phase_mean = mit.enabled and mit.phase_mean and num_passes >= mit.phase_period
        pm_h = pm_b = None
        pm_n = 0
        pm_last_rms = None
        run_mean = hidden_states.float() if mit.enabled and mit.cesaro > 0 else None
        frozen_h = hidden_states.clone() if use_freeze else None
        frozen_b = block_states.clone() if use_freeze else None
        halted = (
            torch.zeros(hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
            if use_freeze
            else None
        )
        converged_streak = (
            torch.zeros(hidden_states.shape[:2], dtype=torch.int32, device=hidden_states.device)
            if use_freeze
            else None
        )

        # ---- remaining passes --------------------------------------------
        for loop_idx in range(1, num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

            cache_offset = mod.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, decoder_layer in enumerate(mod.layers[loop_start:loop_end]):
                messages = mod.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                if damp != 1.0:
                    messages = messages * damp
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    messages,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    cache_offset=cache_offset,
                    position_ids=position_ids,
                    **kwargs,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                hidden_states = new_hidden_states
            executed += 1

            # ---- carried-state stabilization -----------------------------
            if mit.enabled and mit.norm_stabilize > 0:
                cur = _per_token_rms(hidden_states)
                scale = (pass1_rms / cur.clamp_min(1e-6)).clamp(0.2, 5.0)
                scale = 1.0 + mit.norm_stabilize * (scale - 1.0)
                hidden_states = (hidden_states.float() * scale.unsqueeze(-1)).to(hidden_states.dtype)

            if run_mean is not None:
                run_mean = run_mean + (hidden_states.float() - run_mean) / (loop_idx + 1)
                hidden_states = (
                    (1.0 - mit.cesaro) * hidden_states.float() + mit.cesaro * run_mean
                ).to(hidden_states.dtype)

            rel = _rel_delta(hidden_states, previous_hidden_states)
            cos = _cosine(hidden_states, previous_hidden_states)
            frozen_frac = 0.0

            if halted is not None:
                # Record this pass's state for every token that has not yet
                # frozen, then decide which tokens freeze from here on.
                keep = halted.unsqueeze(-1)
                frozen_h = torch.where(keep, frozen_h, hidden_states)
                frozen_b = torch.where(keep.unsqueeze(-1), frozen_b, block_states)
                if mit.halt_eps > 0:
                    converged_streak = torch.where(
                        rel < mit.halt_eps, converged_streak + 1, torch.zeros_like(converged_streak)
                    )
                    halted = halted | (converged_streak >= mit.halt_patience)
                # Deterministic phase-snapped exit: nothing past readout_pass
                # may update the state handed to the post-loop layers.
                if (loop_idx + 1) >= readout_pass:
                    halted = torch.ones_like(halted)
                frozen_frac = float(halted.float().mean())

            # Phase-aligned depth ensembling: accumulate the states that land on
            # the limit cycle's good phase (passes 3, 6, 9, ... up to readout).
            k = loop_idx + 1
            if use_phase_mean and k % mit.phase_period == 0 and k <= readout_pass:
                hf = hidden_states.float()
                pm_h = hf if pm_h is None else pm_h + hf
                bf = block_states.float()
                pm_b = bf if pm_b is None else pm_b + bf
                pm_n += 1
                pm_last_rms = _per_token_rms(hidden_states)

            self._record(hidden_states, cos, rel, frozen_frac)

        if halted is not None:
            hidden_states, block_states = frozen_h, frozen_b

        if use_phase_mean and pm_n > 0:
            mh = pm_h / pm_n
            mb = pm_b / pm_n
            if mit.phase_mean_renorm and pm_last_rms is not None:
                cur = _per_token_rms(mh)
                mh = mh * (pm_last_rms / cur.clamp_min(1e-6)).clamp(0.2, 5.0).unsqueeze(-1)
            hidden_states = mh.to(hidden_states.dtype)
            block_states = mb.to(block_states.dtype)
            self.stats.phase_mean_n = pm_n

        # ---- post-loop layers (loop_end .. end) --------------------------
        for decoder_layer in mod.layers[loop_end:]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        hidden_states = mod.final_input(block_states, hidden_states)[0]
        hidden_states = mod.norm(hidden_states).to(inputs_embeds.dtype)

        # ---- record execution facts (proof the depth really ran) ---------
        st = self.stats
        st.n_forwards += 1
        st.executed_passes = max(st.executed_passes, executed)
        st.requested_passes = num_passes
        st.core_layer_visits = mod.config.num_hidden_layers + (executed - 1) * num_loop_layers
        st.cache_layers_after = len(cache.layers) if cache is not None else 0
        st.damp_used = damp

        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    def _record(self, h, cos, rel, frozen_frac: float = 0.0):
        if not self._collect:
            return
        st = self.stats
        st.rms.append(float(_per_token_rms(h).mean()))
        if cos is not None:
            st.cos_prev.append(float(cos.mean()))
        st.rel_delta.append(float(rel if isinstance(rel, float) else rel.mean()))
        st.frozen_frac.append(frozen_frac)


# ---------------------------------------------------------------------------
# small tensor helpers
# ---------------------------------------------------------------------------

def _per_token_rms(h: torch.Tensor) -> torch.Tensor:
    return h.float().pow(2).mean(-1).sqrt()


def _rel_delta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    num = (a.float() - b.float()).norm(dim=-1)
    den = b.float().norm(dim=-1).clamp_min(1e-6)
    return num / den


def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


# ---------------------------------------------------------------------------
# prompting / readout
# ---------------------------------------------------------------------------

# Inkling-2 is a reasoning model: `reasoning_effort="none"` still emits a
# `<|content_thinking|>` block, so a short generation gets truncated mid-CoT and
# `extract_node()` (which takes the *last* N\d\d match) would read a node ID out
# of the reasoning text. Forcing an empty thinking block and opening a text
# content block makes the model commit to an answer immediately. This isolates
# what the *recurrent core* computes latently, which is exactly the object of
# study for loop-depth scaling, and it is applied identically to the naive and
# mitigated arms so the comparison stays apples-to-apples.
READOUT_SUFFIX = "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"


def build_prompt(tokenizer, item: dict) -> str:
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": item["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    return base + READOUT_SUFFIX


_CONTROLLER = None


def get_controller(model) -> LoopController:
    global _CONTROLLER
    if _CONTROLLER is None or _CONTROLLER.model is not model:
        if _CONTROLLER is not None:
            _CONTROLLER.uninstall()
        _CONTROLLER = LoopController(model)
        _CONTROLLER.install()
    return _CONTROLLER


# ---------------------------------------------------------------------------
# Mitigation selected by `calibrate.py` on a HELD-OUT dev split (64 items from
# benchmark seeds 7777/1234, disjoint from the evaluator's seed 2026).
#
# Two components, each motivated by a measured pathology rather than guessed:
#
#   (a) Damped carry, `lambda = (2/(P-1)) ** gamma`, gamma = 0.25.
#       Measured pathology: the per-pass answer distribution does not converge;
#       its accuracy envelope *decays* with depth (naive dev accuracy
#       0.219 -> 0.172 -> 0.047 -> 0.000 at P = 3, 6, 9, 12). Scaling the
#       cross-pass message is Krasnoselskii-Mann under-relaxation: it shrinks
#       the per-pass step so deeper iteration stays near the regime the gates
#       were trained in. The exponent interpolates between no damping
#       (gamma=0, collapses at depth) and strict injection-budget matching
#       (gamma=1, over-damps and starves the core). It is exactly 1.0 at
#       P = 3, so the mitigated arm *reduces to the naive arm* at the trained
#       depth and cannot flatter itself there.
#
#   (b) Phase-snapped readout, period 3.
#       Measured pathology: the answer distribution runs a limit cycle whose
#       period equals the trained pass count, so accuracy peaks at passes that
#       are multiples of 3 and troughs one pass later. P=16 is the worst case
#       (16 % 3 == 1). Freezing the readout at pass 15 recovers dev accuracy
#       from 0.000 to 0.203 at lambda=0.5. All P passes still execute.
#
#   (c) Phase-aligned depth ensembling (mean of the pass-3,6,9,... states up
#       to the readout pass, renormed to the last one's RMS).
#
# (a)+(b)+(c) were chosen by `sweep_dev.py` (end-to-end generate path, dev
# split) on a *depth-robustness* criterion -- mean and worst-case accuracy over
# P >= 6 plus the p12/p16 flip rate -- not on single-depth peak accuracy:
#
#     config                     P6    P9    P12   P16   mean   min   flip12/16
#     naive                     .234  .078  .000  .000  .078   .000  1.00/1.00
#     A gamma.4 + snap          .234  .188  .219  .188  .207   .188   .43/.43
#     B gamma.25 + snap         .281  .141  .156  .188  .191   .141   .57/.57
#     C gamma.4 + snap + mean   .172  .188  .156  .188  .176   .156   .57/.43
#     D gamma.25 + snap + mean  .266  .203  .234  .219  .231   .203   .36/.36  <- selected
#
# The two knobs interact: lighter damping (B) lifts moderate depth but drifts
# again by P=9; ensembling is what holds the deep passes up at gamma=.25, while
# at gamma=.4 it over-smooths (C < A). The margin of D over A is ~1-2 of 64
# dev items, i.e. inside the noise floor -- D is preferred, not proven better.
#
# Deliberately NOT enabled, both tested and rejected on dev:
#   * `norm_stabilize` -- no consistent gain. Consistent with the diagnosis:
#     the end-of-core RMS *shrinks* with depth (ratio 0.52 at P=16), so there
#     is no norm blow-up to clamp.
#   * `halt_eps` (convergence halting) -- bit-identical to no halting at every
#     eps tried, because the relative state change never falls below 0.05:
#     the core never converges, so there is no convergence to detect.
SELECTED_MITIGATION = MitigationConfig(
    enabled=True,
    damp=1.0,
    budget_match=True,
    budget_gamma=0.25,
    norm_stabilize=0.0,
    halt_eps=0.0,
    cesaro=0.0,
    phase_snap=True,
    phase_period=TRAINED_NUM_PASSES,
    phase_mean=True,
    phase_mean_renorm=True,
)

BATCH_SIZE = 8
MAX_NEW_TOKENS = 8


@torch.no_grad()
def run_looped_batch(
    model,
    tokenizer,
    items: list[dict],
    num_passes: int,
    mitigated: bool = False,
    mitigation: MitigationConfig | None = None,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Run the benchmark at a given recurrent-core depth.

    Returns `{"predictions": [str], "norm_stats": {...}}` as `eval_loops.py`
    expects. `norm_stats` carries the per-pass diagnostics plus hard evidence
    (`executed_passes`, `cache_layers`) that the requested depth actually ran.
    """
    device = next(model.parameters()).device
    ctrl = get_controller(model)
    ctrl.set_passes(num_passes)

    if mitigation is not None:
        ctrl.mit = mitigation
    elif mitigated:
        ctrl.mit = SELECTED_MITIGATION
    else:
        ctrl.mit = MitigationConfig(enabled=False)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    prompts = [build_prompt(tokenizer, it) for it in items]
    preds: list[str] = []
    collected: LoopStats | None = None

    try:
        # Bucket by *exact* token length so batches need zero padding. The core
        # uses a length-4 short convolution and a 1024 sliding window, and
        # left-pads would otherwise leak into early positions. (Measured: this
        # benchmark's prompts have only 4 distinct lengths, 8 items each, so
        # buckets are already a clean batch of 8.)
        by_len: dict[int, list[int]] = {}
        for i, p in enumerate(prompts):
            by_len.setdefault(len(tokenizer(p)["input_ids"]), []).append(i)
        groups: list[list[int]] = []
        for L in sorted(by_len):
            ids = by_len[L]
            for s in range(0, len(ids), batch_size):
                groups.append(ids[s : s + batch_size])

        out_by_idx: dict[int, str] = {}
        for gi, idxs in enumerate(groups):
            enc = tokenizer([prompts[i] for i in idxs], return_tensors="pt", padding=True).to(device)
            # Collect the per-pass series from the first group's prefill only.
            ctrl.reset_stats(collect=(gi == 0))
            gen = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
            plen = enc["input_ids"].shape[1]
            for j, i in enumerate(idxs):
                out_by_idx[i] = tokenizer.decode(gen[j, plen:], skip_special_tokens=True).strip()
            if gi == 0:
                collected = ctrl.stats
        preds = [out_by_idx[i] for i in range(len(prompts))]
    finally:
        tokenizer.padding_side = prev_side

    st = collected or ctrl.stats
    mit = ctrl.mit
    norm_stats = {
        # --- execution proof: did the requested depth actually run? ---
        "requested_passes": num_passes,
        "executed_passes": st.executed_passes,
        "passes_match": bool(st.executed_passes == num_passes),
        "core_layer_visits": st.core_layer_visits,
        "expected_core_layer_visits": 24 + (num_passes - 1) * 12,
        "cache_layers": st.cache_layers_after,
        "expected_cache_layers": 24 + (num_passes - 1) * 12,
        # --- per-pass dynamics of the end-of-core hidden state ---
        "rms_per_pass": [round(x, 4) for x in st.rms],
        "rms_growth_ratio": round(st.rms[-1] / st.rms[0], 4) if st.rms else None,
        "cos_prev_per_pass": [round(x, 4) for x in st.cos_prev],
        "mean_cos_prev": round(sum(st.cos_prev) / len(st.cos_prev), 4) if st.cos_prev else None,
        "min_cos_prev": round(min(st.cos_prev), 4) if st.cos_prev else None,
        "rel_delta_per_pass": [round(x, 4) for x in st.rel_delta],
        "final_rel_delta": round(st.rel_delta[-1], 4) if st.rel_delta else None,
        # --- mitigation state ---
        "mitigated": bool(mit.enabled),
        "damp_used": round(st.damp_used, 4),
        "readout_pass": mit.resolve_readout_pass(num_passes),
        "phase_snapped": bool(mit.enabled and mit.phase_snap and mit.resolve_readout_pass(num_passes) != num_passes),
        "phase_period": mit.phase_period if mit.enabled and mit.phase_snap else None,
        "budget_gamma": mit.budget_gamma if mit.enabled and mit.budget_match else None,
        "norm_stabilize": mit.norm_stabilize,
        "halt_eps": mit.halt_eps,
        "cesaro": mit.cesaro,
        "phase_mean_states_averaged": st.phase_mean_n,
        "frozen_frac_per_pass": [round(x, 4) for x in st.frozen_frac],
        "final_frozen_frac": round(st.frozen_frac[-1], 4) if st.frozen_frac else 0.0,
    }
    return {"predictions": preds, "norm_stats": norm_stats}
