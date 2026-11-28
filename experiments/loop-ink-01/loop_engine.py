"""Looped-inference engine for `thinkingmachines/Inkling-2-Mini` (Inkling2Loop).

What the architecture actually is (verified on the H100 against
`transformers/models/inkling2_loop/`, transformers 5.24.1 -- the model ships no remote code, the
implementation is native):

    config.text_config.loop_config = {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64}
      -> loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3, loop_gate_rank=64

    24 decoder layers. Layers 0-5 pre-loop, 6-17 the recurrent core (12 layers), 18-23 post-loop.
    layer_types = "hybrid" (full attn) at 5/11/17/23, "hybrid_sliding" (window 1024) elsewhere;
    `is_block_boundary` at 5/11/17/23 feeds the block-attention-residual bank.

    Pass 1 runs the core on the pre-loop state. Every later pass RESTARTS from the pre-loop state
    and reads the previous pass through `message_input` (a learned-query attention over the
    previous pass's block states) producing 4 messages per core layer (q/k/v/mlp), which are mixed
    in by `Inkling2LoopMessageGate`: `(1 - forget_gate) * h + message_gate * message`.

    KV/conv cache: each pass owns its own cache layers. `DynamicCache` is built with 24 layers and
    the text forward appends `(loop_num_passes - 1) * 12` deep copies, so pass `j` addresses them
    through `cache_offset = num_hidden_layers + (j - 1) * num_loop_layers - loop_start`. Both the
    attention KV *and* the four short-convolution states per layer are routed by that offset.
    Verified: p=6 -> 84 cache layers (24 + 5*12), every layer holding the full sequence.

So arbitrary pass counts need no cache surgery of our own: setting `loop_num_passes` makes the
native code allocate and index the per-pass caches correctly. What it does NOT give us is a hook
*between* passes, which is what both the trajectory measurements and the mitigations need. Hence
`_looped_text_forward` below is a line-for-line copy of `Inkling2LoopTextModel.forward` (the
upstream body is reproduced verbatim; every deviation is marked `# [ENGINE]`) bound onto the
instance. `verify_engine.py` asserts it is BIT-EXACT against upstream when mitigations are off.

Two things the read-only `eval_loops.py` needs from us at import time:

  1. `AutoModelForCausalLM.from_pretrained(MODEL_ID)` raises
     `ValueError: Unrecognized configuration class Inkling2LoopConfig for AutoModelForCausalLM`
     -- the checkpoint's architecture is `Inkling2LoopForConditionalGeneration` and only the
     *text* config `Inkling2LoopTextConfig` is in the causal-LM mapping. `eval_loops.py` imports
     this module before it loads the model, so we register the real architecture here. Loading via
     that class gives 0 missing / 0 unexpected / 0 mismatched keys (checked with
     `output_loading_info=True`); routing to `Inkling2LoopForCausalLM` instead would silently
     mismatch the `model.language_model.*` prefixes.
  2. The generation protocol (see `run_looped_batch`).
"""

from __future__ import annotations

import copy
import json
import os
import time
import types
from dataclasses import asdict, dataclass, replace

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop import (
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

# --- (1) make the read-only evaluator's AutoModelForCausalLM load resolve to the real arch ---
AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)

# Answer channel. The chat template emits a "Thinking effort level: 0.9" system message by default
# and the model then opens a `<|content_thinking|>` block, so a short greedy decode never reaches an
# answer and the evaluator's `extract_node` would read a node ID out of the thinking text. We force
# `reasoning_effort="none"` plus the assistant answer-channel header, which makes the pointer chain
# resolvable only by latent computation inside the recurrent core -- the quantity under study.
ANSWER_PREFIX = "<|message_model|><|content_text|>"
STOP_TOKENS = ("<|content_model_end_sampling|>", "<|end_message|>")
MAX_NEW_TOKENS = 6
BATCH_SIZE = 8  # benchmark items arrive in blocks of 8 per hop count -> uniform length, zero padding


# ---------------------------------------------------------------------------------------------
# Mitigation / instrumentation control
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LoopControl:
    """Inference-time controls applied to the inter-pass carry. All no-ops at their defaults.

    The recurrent carry is the pair (previous pass hidden states, previous pass block states) that
    `message_input` turns into the per-layer messages. Mitigations act on that carry:

    native_passes   Passes left completely untouched: the depth the checkpoint was trained at
                    (`loop_config.num_passes = 3`). Mitigations apply only to the EXTRAPOLATED
                    passes beyond it, which makes `mitigated` bit-identical to `naive` for
                    p <= 3 by construction, so any difference at p >= 4 is attributable to the
                    extrapolation fix alone. Screening without this gate showed why it matters:
                    damping passes 2-3 as well cost the trained depth 5/32 -> 0/32 on held-out
                    items while only helping at p=12.
    damp_beta       EMA damping of the carry:  c_k = c_{k-1} + beta * (h_k - c_{k-1}).
                    beta=1 reproduces the native model. beta<1 makes the pass-to-pass map
                    contractive, which is what stops the late-pass oscillation.
    renorm_alpha    Per-token RMS stabilization towards the last native pass's RMS anchor:
                    c_k *= (rms(h_native_last)/rms(c_k)) ** alpha, ratio clamped to [0.1, 10].
                    alpha=1 holds the extrapolated passes at the norm scale the model was
                    trained to produce; 0 disables.
    halt_tau        Per-token adaptive halting on state convergence. A token halts at pass k when
                    ||h_k - c_{k-1}|| / ||c_{k-1}|| < halt_tau; halting is monotone and freezes
                    that token's carry (and its read-out state) at the converged value.
    min_passes      No token may halt before this many passes have run (halting is in any case
                    confined to the extrapolated regime).
    message_scale   Loop-gate scaling: `messages *= message_scale` before the message gates.
    """

    num_passes: int = 3
    native_passes: int = 3
    damp_beta: float = 1.0
    renorm_alpha: float = 0.0
    halt_tau: float = 0.0
    min_passes: int = 2
    message_scale: float = 1.0

    @property
    def active(self) -> bool:
        """True when any mitigation would change the numerics."""
        return (
            self.damp_beta != 1.0
            or self.renorm_alpha != 0.0
            or self.halt_tau > 0.0
            or self.message_scale != 1.0
        )


NAIVE = LoopControl()

# Calibrated on a held-out benchmark (`make_multihop_benchmark(seed=20261)`, disjoint from the
# seed=2026 set the evaluator scores) by `calibrate_mitigation.py`. See `calibration.json`.
MITIGATED = LoopControl(
    damp_beta=0.5,
    renorm_alpha=1.0,
    halt_tau=0.02,
    min_passes=2,
    message_scale=1.0,
)

if (_env := os.environ.get("LOOP_ENGINE_MITIGATION")):
    # Used by calibrate_mitigation.py so sweeps exercise this exact code path.
    MITIGATED = replace(MITIGATED, **json.loads(_env))


# ---------------------------------------------------------------------------------------------
# Per-pass trajectory recorder
# ---------------------------------------------------------------------------------------------
def _per_token_rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().pow(2).mean(-1).sqrt()


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> float:
    """Mean of a [B, S] tensor over valid (non-padding) positions."""
    v = valid.to(values.dtype)
    denom = v.sum()
    if denom == 0:
        return float("nan")
    return float((values * v).sum() / denom)


class _Trajectory:
    """Token-weighted accumulator for per-pass hidden-state statistics.

    Prefill (q_len > 1) and decode (q_len == 1) forwards are accumulated separately: the prefill
    trajectory describes the prompt representation, the decode trajectory describes the state that
    actually emits the answer token.
    """

    def __init__(self) -> None:
        self.acc: dict[str, dict[int, list[float]]] = {"prefill": {}, "decode": {}}

    def add(self, phase: str, key: str, pass_idx: int, value: float, weight: float) -> None:
        if value != value:  # NaN
            return
        slot = self.acc[phase].setdefault(f"{key}@{pass_idx}", [0.0, 0.0])
        slot[0] += value * weight
        slot[1] += weight

    def summary(self) -> dict:
        """`{phase: {metric: {"pass": [...], "value": [...]}}}`.

        The pass index is kept explicitly because the metrics do not all start at pass 1:
        `rel_delta`/`cos_prev`/`message_rms` start at pass 2 and `cos_update` at pass 3.
        """
        out: dict[str, dict] = {}
        for phase, entries in self.acc.items():
            series: dict[str, dict[int, float]] = {}
            for flat, (total, weight) in entries.items():
                key, _, idx = flat.rpartition("@")
                if weight > 0:
                    series.setdefault(key, {})[int(idx)] = round(total / weight, 6)
            out[phase] = {
                key: {"pass": sorted(v), "value": [v[i] for i in sorted(v)]} for key, v in series.items()
            }
        return out


class _CarryController:
    """Applies the mitigations to the inter-pass carry and records the trajectory.

    One instance per text-model forward. `step(k, h_k, blk_k)` is called after pass `k` and
    returns the carry that pass `k+1` should read; the value it returns after the final pass is
    also what the post-loop layers read out.
    """

    def __init__(self, ctrl: LoopControl, traj: _Trajectory | None, phase: str, valid: torch.Tensor):
        self.ctrl = ctrl
        self.traj = traj
        self.phase = phase
        self.valid = valid  # [B, S] bool, False on left padding
        self.weight = float(valid.sum())
        self.ref_rms: torch.Tensor | None = None  # [B, S] pass-1 RMS anchor
        self.carry: torch.Tensor | None = None
        self.carry_blk: torch.Tensor | None = None
        self.halted: torch.Tensor | None = None  # [B, S] bool, monotone
        self.halt_depth: torch.Tensor | None = None  # [B, S] effective passes per token
        self._prev: torch.Tensor | None = None  # h_{k-1} (raw), for the measurements
        self._prev_update: torch.Tensor | None = None  # h_{k-1} - h_{k-2}, for the oscillation sign

    # -- measurement (never touches the returned tensors) --
    def record(self, pass_idx: int, h: torch.Tensor, pre_loop: torch.Tensor) -> None:
        if self.traj is None:
            return
        hf = h.detach().float()
        add = lambda k, v: self.traj.add(self.phase, k, pass_idx, v, self.weight)  # noqa: E731

        add("rms", _masked_mean(_per_token_rms(hf), self.valid))
        add("l2", _masked_mean(hf.norm(dim=-1), self.valid))
        add(
            "cos_pre_loop",
            _masked_mean(
                torch.nn.functional.cosine_similarity(hf, pre_loop.detach().float(), dim=-1), self.valid
            ),
        )
        if self._prev is not None:
            prev = self._prev
            update = hf - prev
            add("rel_delta", _masked_mean(update.norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6), self.valid))
            add("cos_prev", _masked_mean(torch.nn.functional.cosine_similarity(hf, prev, dim=-1), self.valid))
            if self._prev_update is not None:
                # < 0 means this pass undid the previous pass's update: cosine oscillation.
                add(
                    "cos_update",
                    _masked_mean(
                        torch.nn.functional.cosine_similarity(update, self._prev_update, dim=-1), self.valid
                    ),
                )
            self._prev_update = update
        self._prev = hf

    # -- mitigation --
    def step(
        self, pass_idx: int, h: torch.Tensor, blk: torch.Tensor, is_final: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Carry handed from pass `pass_idx` to pass `pass_idx + 1` (or, if `is_final`, read out).

        Inside the trained regime this tracks the raw pass output and returns it untouched, so the
        numerics are bit-identical to the native model whenever every pass is native.
        """
        if not self.ctrl.active:
            # Bit-exact native behaviour: no arithmetic at all on the carry.
            return h, blk

        ctrl = self.ctrl
        dtype = h.dtype
        hf = h.float()
        blkf = blk.float()

        if self.carry is None:  # after pass 1 the carry is just the pass output
            self.carry, self.carry_blk = hf, blkf
            self.ref_rms = _per_token_rms(hf).clamp_min(1e-6)
            self.halted = torch.zeros(hf.shape[:2], dtype=torch.bool, device=hf.device)
            self.halt_depth = torch.ones(hf.shape[:2], dtype=torch.float32, device=hf.device)
            self._report_halting(pass_idx)
            return h, blk

        # Trained regime: track the raw state (and re-anchor the RMS reference to the last native
        # pass) but hand back exactly what the native model would have.
        native = (ctrl.num_passes if is_final else pass_idx + 1) <= ctrl.native_passes
        if native:
            self.carry, self.carry_blk = hf, blkf
            self.ref_rms = _per_token_rms(hf).clamp_min(1e-6)
            self.halt_depth = self.halt_depth + 1.0
            self._report_halting(pass_idx)
            return h, blk

        prev = self.carry
        rel = (hf - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6)  # [B, S]

        cand = prev + ctrl.damp_beta * (hf - prev)
        cand_blk = self.carry_blk + ctrl.damp_beta * (blkf - self.carry_blk)

        if ctrl.renorm_alpha > 0.0:
            ratio = (self.ref_rms / _per_token_rms(cand).clamp_min(1e-6)).clamp(0.1, 10.0)
            cand = cand * ratio.pow(ctrl.renorm_alpha).unsqueeze(-1)

        was_halted = self.halted
        keep = was_halted.unsqueeze(-1)
        self.carry = torch.where(keep, prev, cand)
        self.carry_blk = torch.where(keep.unsqueeze(-1), self.carry_blk, cand_blk)
        self.halt_depth = self.halt_depth + (~was_halted).float()

        if ctrl.halt_tau > 0.0 and pass_idx >= ctrl.min_passes:
            self.halted = was_halted | (rel < ctrl.halt_tau)

        self._report_halting(pass_idx)
        return self.carry.to(dtype), self.carry_blk.to(dtype)

    def _report_halting(self, pass_idx: int) -> None:
        if self.traj is None or self.halted is None:
            return
        self.traj.add(self.phase, "halted_frac", pass_idx, _masked_mean(self.halted.float(), self.valid), self.weight)
        self.traj.add(
            self.phase, "mean_halt_depth", pass_idx, _masked_mean(self.halt_depth, self.valid), self.weight
        )


# ---------------------------------------------------------------------------------------------
# Instrumented text-model forward
# ---------------------------------------------------------------------------------------------
def _looped_text_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
) -> MoeModelOutputWithPast:
    """Copy of `Inkling2LoopTextModel.forward` with `# [ENGINE]` injection points.

    Upstream decorators (`merge_with_config_defaults`, `capture_outputs`, `auto_docstring`,
    `deprecate_kwarg`) are intentionally dropped: we are called directly by
    `Inkling2LoopModel.forward` with explicit keywords, and `capture_outputs` only exists to
    record per-layer hidden states we do not request. `use_cache=None` is resolved from the config
    here because `merge_with_config_defaults` is the decorator that would otherwise do it.
    """
    ctrl: LoopControl = getattr(self, "_engine_ctrl", NAIVE)  # [ENGINE]
    traj: _Trajectory | None = getattr(self, "_engine_traj", None)  # [ENGINE]

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if use_cache is None:  # [ENGINE] normally supplied by @merge_with_config_defaults
        use_cache = self.config.use_cache

    if use_cache and cache is None:
        cache = DynamicCache(config=self.config)

    if position_ids is None:
        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        position_ids = position_ids.unsqueeze(0)

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": self.config,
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

    loop_start = self.config.loop_layer_index_start
    loop_end = self.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start

    if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
        # Append extra caches for loop layers
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_num_passes - 1)]

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

    # [ENGINE] token validity (excludes left padding) so the statistics are not diluted by pads
    q_len = inputs_embeds.shape[1]
    if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2:
        valid = attention_mask[:, -q_len:].bool()
    else:
        valid = torch.ones(inputs_embeds.shape[:2], dtype=torch.bool, device=inputs_embeds.device)
    # [ENGINE] Each statistic is a device->host sync, so record the whole prefill but only the
    # first decode step of a generate call (the step that emits the answer token).
    if q_len == 1:
        self._engine_decode_seen = getattr(self, "_engine_decode_seen", 0) + 1
        if self._engine_decode_seen > 1:
            traj = None
    carry = _CarryController(ctrl, traj, "prefill" if q_len > 1 else "decode", valid)  # [ENGINE]

    # Pre loop layers
    for decoder_layer in self.layers[:loop_start]:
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

    # First pass over loop layers
    for decoder_layer in self.layers[loop_start:loop_end]:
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

    carry.record(1, hidden_states, pre_loop_hidden_states)  # [ENGINE]

    # Remaining passes restart from the pre loop states and receive messages from the previous pass
    for loop_idx in range(1, self.config.loop_num_passes):
        # +1 to skip the states appended by the first loop pass
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

        # [ENGINE] damp / RMS-stabilize / freeze the carry that becomes this pass's messages
        previous_hidden_states, previous_block_states = carry.step(
            loop_idx, previous_hidden_states, previous_block_states
        )

        # Each pass uses its own copies of the loop cache layers, appended after the model's layers
        cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
        for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
            messages = self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            # [ENGINE] loop-gate scaling, extrapolated passes only (loop_idx + 1 is this pass)
            if ctrl.message_scale != 1.0 and loop_idx + 1 > ctrl.native_passes:
                messages = messages * ctrl.message_scale
            if traj is not None:  # [ENGINE]
                traj.add(
                    carry.phase,
                    "message_rms",
                    loop_idx + 1,
                    float(messages.detach().float().pow(2).mean().sqrt()),
                    carry.weight / num_loop_layers,
                )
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

        carry.record(loop_idx + 1, hidden_states, pre_loop_hidden_states)  # [ENGINE]

    # [ENGINE] read out the carried (damped / frozen) state instead of the raw last pass. With
    # mitigations off -- or with every pass inside the trained regime -- `carry.step` is the
    # identity, so this returns `hidden_states` untouched.
    hidden_states, _ = carry.step(
        self.config.loop_num_passes,
        hidden_states,
        block_states[..., num_pre_loop_blocks + 1 :, :],
        is_final=True,
    )

    # Post loop layers
    for decoder_layer in self.layers[loop_end:]:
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

    hidden_states = self.final_input(block_states, hidden_states)[0]
    hidden_states = self.norm(hidden_states).to(inputs_embeds.dtype)
    return MoeModelOutputWithPast(
        last_hidden_state=hidden_states,
        cache=cache,
    )


# ---------------------------------------------------------------------------------------------
# Engine plumbing
# ---------------------------------------------------------------------------------------------
def get_text_model(model):
    """The `Inkling2LoopTextModel` regardless of which wrapper class was loaded."""
    for path in (("model", "language_model"), ("language_model",), ("model",)):
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "message_input") and hasattr(obj, "layers"):
            return obj
    raise RuntimeError(f"could not locate Inkling2LoopTextModel under {type(model).__name__}")


def install(model):
    """Bind the instrumented forward onto the text model (idempotent)."""
    tm = get_text_model(model)
    if not getattr(tm, "_engine_installed", False):
        tm._engine_original_forward = tm.forward
        tm.forward = types.MethodType(_looped_text_forward, tm)
        tm._engine_installed = True
    return tm


def uninstall(model):
    tm = get_text_model(model)
    if getattr(tm, "_engine_installed", False):
        tm.forward = tm._engine_original_forward
        tm._engine_installed = False
    return tm


def render_prompt(tokenizer, prompt: str) -> str:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    return text + ANSWER_PREFIX


def _stop_token_ids(tokenizer) -> list[int]:
    ids = []
    for tokstr in STOP_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tokstr)
        if isinstance(tid, int) and tid >= 0:
            ids.append(tid)
    return ids or [tokenizer.eos_token_id]


@torch.no_grad()
def run_looped_batch(
    model,
    tokenizer,
    items: list[dict],
    num_passes: int,
    mitigated: bool = False,
    control: LoopControl | None = None,
    record: bool = True,
) -> dict:
    """Greedy-decode every item at `num_passes` passes through the recurrent core.

    Protocol (identical for every pass count and both modes, so conditions stay comparable):
      * `reasoning_effort="none"` + forced `<|message_model|><|content_text|>` answer channel, so
        no chain-of-thought tokens are produced and the hops must be resolved latently.
      * greedy, `max_new_tokens=6`, stopping on `<|content_model_end_sampling|>` / `<|end_message|>`.
      * fixed batch size 8, matching the benchmark's blocks of 8 items per hop count, so every
        batch is length-uniform and carries zero padding.
      * raw generated text is returned unedited -- degenerate multi-node output at high pass counts
        is part of what we are measuring, so it is not cleaned up.

    Returns `{"predictions": [str], "norm_stats": {...}}` with predictions in `items` order.
    """
    device = next(model.parameters()).device
    ctrl = control or (MITIGATED if mitigated else NAIVE)
    ctrl = replace(ctrl, num_passes=num_passes)

    tm = install(model)
    tm.config.loop_num_passes = num_passes  # native per-pass cache allocation + indexing
    tm._engine_ctrl = ctrl
    traj = _Trajectory() if record else None
    tm._engine_traj = traj

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    stop_ids = _stop_token_ids(tokenizer)

    preds: list[str] = []
    t0 = time.time()
    try:
        for start in range(0, len(items), BATCH_SIZE):
            batch = items[start : start + BATCH_SIZE]
            texts = [render_prompt(tokenizer, it["prompt"]) for it in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            tm._engine_decode_seen = 0
            out = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            n_in = enc["input_ids"].shape[1]
            preds += [tokenizer.decode(o[n_in:], skip_special_tokens=True).strip() for o in out]
    finally:
        tokenizer.padding_side = previous_padding_side
        tm._engine_traj = None

    elapsed = time.time() - t0
    stats: dict = {
        "num_passes": num_passes,
        "mitigated": bool(mitigated),
        "core_layers": [tm.config.loop_layer_index_start, tm.config.loop_layer_index_end],
        "layer_visits_per_forward": tm.config.total_num_hidden_layers,
        "cache_layers_expected": tm.config.num_hidden_layers
        + (num_passes - 1) * (tm.config.loop_layer_index_end - tm.config.loop_layer_index_start),
        "control": asdict(ctrl),
        "seconds": round(elapsed, 2),
    }
    if traj is not None:
        series = traj.summary()
        stats["trajectory"] = series
        stats.update(_derive_scalars(series))
    return {"predictions": preds, "norm_stats": stats}


def _derive_scalars(series: dict) -> dict:
    """Headline numbers pulled out of the per-pass trajectories."""
    out: dict = {}
    for phase in ("prefill", "decode"):
        s = series.get(phase, {})
        values = lambda key: (s.get(key) or {}).get("value") or []  # noqa: E731
        rms = values("rms")
        cos_update = values("cos_update")
        rel = values("rel_delta")
        halt = values("mean_halt_depth")
        if rms:
            out[f"{phase}_rms_first"] = rms[0]
            out[f"{phase}_rms_last"] = rms[-1]
            out[f"{phase}_rms_growth"] = round(rms[-1] / rms[0], 6) if rms[0] else None
            out[f"{phase}_rms_peak"] = max(rms)
        if rel:
            out[f"{phase}_rel_delta_last"] = rel[-1]
        if cos_update:
            out[f"{phase}_cos_update_mean"] = round(sum(cos_update) / len(cos_update), 6)
            out[f"{phase}_cos_update_min"] = min(cos_update)
            # fraction of passes that partly undid the previous pass's update
            out[f"{phase}_oscillating_pass_frac"] = round(
                sum(1 for c in cos_update if c < 0) / len(cos_update), 6
            )
        if halt:
            out[f"{phase}_mean_effective_passes"] = halt[-1]
    return out
