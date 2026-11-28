"""Looped-inference engine for thinkingmachines/Inkling-2-Mini (Inkling2Loop architecture).

How the recurrent core actually works (transformers `models/inkling2_loop/modeling_inkling2_loop.py`)
-----------------------------------------------------------------------------------------------
Layers 0..5 are a prelude, layers 6..17 are the looped core, layers 18..23 are the coda. The loop is NOT a
plain "feed the output back in" recurrence:

  * every pass restarts from the same pre-loop state (hidden + block states after layer 5);
  * pass j > 0 additionally receives *messages* read from the previous pass: a learned-query attention
    (`message_input`) over the RMS-normalised {mid-core state = input of layer 12, end-core state = output of
    layer 17} of pass j-1 at the same position, mixed into the q/k/v/MLP inputs of every core layer by rank-64
    tanh gates `(1 - forget) * h + message_gate * message`;
  * each pass owns its own KV/conv cache layers: pass 0 uses cache layers 6..17, pass j >= 1 uses cache layers
    `24 + (j - 1) * 12 + (layer_idx - 6)` (`cache_offset = 24 + (j - 1) * 12 - 6`).

So the "carried state" of the loop is the pair (mid, end) of the previous pass, and the only thing that changes
from pass to pass is that message.  This file re-implements `Inkling2LoopTextModel.forward` with an arbitrary
number of passes (the stock code path with `loop_num_passes` patched is reproduced bit-for-bit, see
`diag_verify.py`) plus per-pass instrumentation and optional overthinking mitigations.

What naive deep looping does (calibration seeds, `calib_naive_sweep.json`)
---------------------------------------------------------------------------
There is no norm blow-up (messages are RMS-normalised and every pass restarts from the prelude state; the
end-of-core norm actually shrinks ~25%).  Instead the pass map, trained for exactly 3 passes, behaves as a
3-phase cycle: pass 3k+1 and 3k+2 produce "working" states, pass 3k+3 produces an "exit-type" state that is almost
orthogonal to them (cos ~0.1-0.2) and is the only kind of state the coda can decode.  Naive accuracy is therefore
only non-trivial at p = 3, 6, 9, ... and the cycle is damped: each extra cycle blurs the phases
(cos(exit_k, exit_1) = 0.78, 0.62, 0.55, ...) until the loop sits in a phase-less fixed point whose decoding
collapses onto the prompt's own example ("N12").

Mitigations (`mitigated=True`)
------------------------------
All are inference-time only and leave `num_passes <= 3` identical to the stock model.

`scheme="cycle"` (default) works on whole trained cycles G = F o F o F instead of single passes:
  * phase-locked exit: the exit state is always taken at a cycle boundary (the last completed cycle), never from
    a working-phase state; trailing passes of an incomplete cycle are not executed (they cannot influence output);
  * cycle-synchronous damped carry / norm stabilisation: the accepted exit state is relaxed along the cycle
    lattice, `E_k = E_{k-1} + alpha * (G(E_{k-1}) - E_{k-1})` (Krasnoselskii-Mann on G), with its per-token norm
    clamped to a band around the trained-depth exit norm;
  * per-token adaptive halting on state convergence: a token freezes its accepted exit state when the new cycle's
    exit has converged (`1 - cos < cycle_halt_eps`) or rejects the new cycle and freezes when it moved further
    than `cycle_reject` (drift out of the exit manifold).  Frozen tokens are still re-evaluated under their
    frozen message, so every per-pass cache layer keeps receiving K/V entries for every position;
  * multi-exit decoding with halting on logit convergence (`exit_rule`): the coda is run on every accepted cycle
    exit (each exit owns its own copy of the coda cache layers, appended after the per-pass core cache layers)
    and the answer distribution is the one the exits converge on / agree on.

`scheme="pass"` keeps the generic per-pass variants (damped carry, norm clamp, per-pass state halting, loop-gate
scaling) for comparison; they do not respect the 3-phase structure.

Hyper-parameters in `MITIGATION_DEFAULTS` are chosen on calibration problems generated with seeds different
from the evaluation seed (see `calibrate.py`), never on the 32 evaluation items.

Answer format: Inkling-2-Mini opens every reply with a `<|content_thinking|>` message, so 16 new tokens never
reach an answer.  The benchmark asks for "ONLY the final node ID", and what loop depth can plausibly help is
latent (no visible chain-of-thought) multi-hop computation, so both modes force the reply header
`<|message_model|><|content_text|>` (the template's own format for an assistant message without reasoning) and
greedily decode a short direct answer.  The prompt format is identical for naive and mitigated runs.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

# NOTE (evaluator compatibility): stock transformers 5.24.1 maps only the *text* config
# (`Inkling2LoopTextConfig`) into `AutoModelForCausalLM`; the checkpoint's top-level config is
# `Inkling2LoopConfig`, so the read-only evaluator's `AutoModelForCausalLM.from_pretrained(MODEL_ID)` raises
# "Unrecognized configuration class" before it ever calls into this module.  The evaluator imports this module
# before loading the model, so registering the checkpoint's own architecture class here (the class named in its
# config.json `architectures`) lets the unmodified evaluator load it.  Nothing about scoring is touched.
AutoModelForCausalLM.register(Inkling2LoopConfig, Inkling2LoopForConditionalGeneration, exist_ok=True)

REPLY_HEADER = "<|message_model|><|content_text|>"
END_MESSAGE = "<|end_message|>"
MAX_NEW_TOKENS = 6

# Chosen on calibration seeds only (calibrate.py); see module docstring for the meaning of each knob.
MITIGATION_DEFAULTS: dict = {
    "scheme": "cycle",
    # cycle-synchronous knobs
    "cycle_alpha": 1.0,         # 1.0 = undamped
    "cycle_norm_band": None,    # (lo, hi) multiples of the first-cycle exit norm, or None
    "cycle_halt_eps": None,     # freeze token when 1 - cos(new exit, accepted exit) < eps
    "cycle_reject": None,       # reject new exit (and freeze) when 1 - cos(new exit, accepted exit) > this
    "exit_rule": "last",        # "last" | "mean_logprob" | "agree" | "conf"
    # generic per-pass knobs (scheme="pass")
    "damp_alpha": 1.0,
    "norm_band": None,
    "halt": False,
    "halt_eps": 0.0,
    "halt_growth_tol": None,
    "halt_min_passes": 3,
    "gate_scale": 1.0,
}


@dataclass
class LoopControl:
    num_passes: int
    mitigated: bool = False
    trained_passes: int = 3
    scheme: str = "cycle"
    cycle_alpha: float = 1.0
    cycle_norm_band: tuple[float, float] | None = None
    cycle_halt_eps: float | None = None
    cycle_reject: float | None = None
    exit_rule: str = "last"
    damp_alpha: float = 1.0
    norm_band: tuple[float, float] | None = None
    halt: bool = False
    halt_eps: float = 0.0
    halt_growth_tol: float | None = None
    halt_min_passes: int = 3
    gate_scale: float = 1.0

    @property
    def cycle_mode(self) -> bool:
        return self.mitigated and self.scheme == "cycle" and self.num_passes >= self.trained_passes

    @property
    def executed_passes(self) -> int:
        """Passes actually run. Phase-locked exits make the trailing passes of an incomplete cycle dead code."""
        if self.cycle_mode:
            return (self.num_passes // self.trained_passes) * self.trained_passes
        return self.num_passes

    @property
    def num_exits(self) -> int:
        if self.cycle_mode and self.exit_rule != "last":
            return self.executed_passes // self.trained_passes
        return 1


@dataclass
class PassRecorder:
    """Accumulates per-pass statistics of the core exit state (output of layer 17) and mid state."""

    num_passes: int
    sums: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    halt_hist_last: list = field(default_factory=list)
    halt_hist_all: list = field(default_factory=list)
    exit_choice: list = field(default_factory=list)  # multi-exit: index of the exit each decoded token came from
    keep_trace: bool = False
    trace: list = field(default_factory=list)  # per prompt forward: [num_passes, batch, hidden] end states (last pos)
    cand_ids: torch.Tensor | None = None       # if set, per-step per-exit log-probs over these ids are stored
    exit_logps: list = field(default_factory=list)   # [group][step] -> [n_exits, batch, n_cand]
    exit_top1: list = field(default_factory=list)    # [group][step] -> [n_exits, batch]

    def add(self, key: str, j: int, values: torch.Tensor) -> None:
        s = self.sums.setdefault(key, [0.0] * self.num_passes)
        c = self.counts.setdefault(key, [0] * self.num_passes)
        s[j] += float(values.double().sum())
        c[j] += int(values.numel())

    def mean(self, key: str) -> list:
        s, c = self.sums.get(key), self.counts.get(key)
        if s is None:
            return []
        return [round(a / b, 5) if b else None for a, b in zip(s, c)]


def find_text_model(model):
    for mod in model.modules():
        if type(mod).__name__ == "Inkling2LoopTextModel":
            return mod
    raise RuntimeError("Inkling2LoopTextModel not found inside the given model")


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


def _clamp_norm(x: torch.Tensor, ref: torch.Tensor, band: tuple[float, float]) -> torch.Tensor:
    n = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return x * (n.clamp(band[0] * ref, band[1] * ref) / n)


def _gate_scale_hook(state: dict):
    def hook(module, args, output):
        s = state["scale"]
        if s == 1.0:
            return None
        h = args[0].float()
        return h + s * (output - h)

    return hook


def looped_text_forward(
    text_model,
    inputs_embeds: torch.Tensor,
    cache,
    ctrl: LoopControl,
    rec: PassRecorder | None = None,
    gate_state: dict | None = None,
) -> list[torch.Tensor]:
    """`Inkling2LoopTextModel.forward` with `ctrl.num_passes` passes through the core.

    Returns the final (post-norm) hidden states of every exit: a single tensor in a list unless multi-exit decoding
    is on.  Cache layout (extends the stock layout, which is its first two rows):

        layers 0..23                                   prelude / first core pass / coda of exit 0
        24 + (j - 1) * 12 + (l - 6)                    core layer l of pass j >= 1
        24 + (P - 1) * 12 + (e - 1) * 6 + (l - 18)     coda layer l of exit e >= 1 (multi-exit decoding only)
    """
    cfg = text_model.config
    layers = text_model.layers
    loop_start, loop_end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    num_layers = cfg.num_hidden_layers
    num_loop_layers = loop_end - loop_start
    num_coda_layers = num_layers - loop_end
    num_passes = ctrl.executed_passes
    num_exits = ctrl.num_exits
    cyc = ctrl.trained_passes

    past_seen = cache.get_seq_length() if cache is not None else 0
    is_prompt = past_seen == 0
    step_trace: list = []
    position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)

    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "cache": cache,
        "position_ids": position_ids,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    rel = {
        "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
        "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
    }

    coda_cache_base = num_layers + (num_passes - 1) * num_loop_layers
    if cache is not None and len(cache.layers) == num_layers and (num_passes > 1 or num_exits > 1):
        core_cache_layers = cache.layers[loop_start:loop_end]
        coda_cache_layers = cache.layers[loop_end:num_layers]
        extra = [copy.deepcopy(layer) for layer in core_cache_layers * (num_passes - 1)]
        extra += [copy.deepcopy(layer) for layer in coda_cache_layers * (num_exits - 1)]
        cache.layers += extra
    if cache is not None:
        expected = coda_cache_base + (num_exits - 1) * num_coda_layers
        assert len(cache.layers) == expected, (len(cache.layers), expected)

    def run(layer, hidden, block, messages=None, cache_offset=None, loop_call=False):
        kwargs = dict(
            attention_mask=masks[layer.attention_type],
            relative_distance=rel[layer.attention_type],
            conv_mask=masks["linear_attention"],
            cache=cache,
            position_ids=position_ids,
        )
        if loop_call:
            return layer(hidden, block, messages, cache_offset=cache_offset, **kwargs)
        if cache_offset is not None:
            # non-loop layers forward `cache_offset` through **kwargs to their attention / convolution modules
            return layer(hidden, block, cache_offset=cache_offset, **kwargs)
        return layer(hidden, block, **kwargs)

    hidden = inputs_embeds
    block = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

    # Prelude
    for layer in layers[:loop_start]:
        new_hidden = run(layer, hidden, block)
        if layer.is_block_boundary:
            block = torch.cat([block, hidden.unsqueeze(-2)], dim=-2)
        hidden = new_hidden

    pre_hidden, pre_block = hidden, block
    num_pre_blocks = pre_block.shape[-2]
    dtype = pre_hidden.dtype
    shape2 = inputs_embeds.shape[:2]
    device = inputs_embeds.device

    carry_mid = carry_end = None          # state the next pass reads its messages from
    raw_prev_end = raw_prev_delta = None  # raw trajectory, for statistics
    ref_mid_norm = ref_end_norm = None    # per-token norms at the trained exit depth
    halted = torch.zeros(shape2, dtype=torch.bool, device=device)
    halt_pass = torch.full(shape2, num_passes, dtype=torch.long, device=device)
    prev_update = None
    acc_mid = acc_end = None              # cycle scheme: accepted exit state
    exits: list[tuple[torch.Tensor, torch.Tensor]] = []
    mit = ctrl.mitigated
    cycle_mode = ctrl.cycle_mode

    for j in range(num_passes):
        hidden, block = pre_hidden, pre_block
        if j == 0:
            for layer in layers[loop_start:loop_end]:
                new_hidden = run(layer, hidden, block)
                if layer.is_block_boundary:
                    block = torch.cat([block, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_hidden
        else:
            if gate_state is not None:
                scaled = mit and ctrl.scheme == "pass" and j >= ctrl.trained_passes
                gate_state["scale"] = ctrl.gate_scale if scaled else 1.0
            prev_block = carry_mid.unsqueeze(-2)
            cache_offset = num_layers + (j - 1) * num_loop_layers - loop_start
            for li, layer in enumerate(layers[loop_start:loop_end]):
                messages = text_model.message_input(prev_block, carry_end, li)
                new_hidden = run(layer, hidden, block, messages, cache_offset, loop_call=True)
                if layer.is_block_boundary:
                    block = torch.cat([block, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_hidden
            if gate_state is not None:
                gate_state["scale"] = 1.0

        mid, end = block[..., num_pre_blocks + 1, :], hidden  # raw output of this pass

        # ---- statistics on the raw pass outputs -------------------------------------------------------------
        if rec is not None:
            end_f = end.float()
            # "last": answer position of the prompt forward, "all": every prompt position,
            # "gen": positions of generated tokens (cached single-token steps)
            tags = (("last", slice(-1, None)), ("all", slice(None))) if is_prompt else (("gen", slice(None)),)
            if rec.keep_trace and is_prompt:
                step_trace.append(end_f[:, -1].cpu())
            for tag, sl in tags:
                rec.add(f"end_norm_{tag}", j, end_f[:, sl].norm(dim=-1))
                rec.add(f"mid_norm_{tag}", j, mid.float()[:, sl].norm(dim=-1))
                if raw_prev_end is not None:
                    delta = end_f - raw_prev_end
                    rec.add(f"cos_prev_{tag}", j, _cos(end_f[:, sl], raw_prev_end[:, sl]))
                    rec.add(
                        f"rel_update_{tag}", j,
                        delta[:, sl].norm(dim=-1) / raw_prev_end[:, sl].norm(dim=-1).clamp_min(1e-6),
                    )
                    if raw_prev_delta is not None:
                        # < 0: successive updates point in opposite directions (oscillation)
                        rec.add(f"update_cos_{tag}", j, _cos(delta[:, sl], raw_prev_delta[:, sl]))
            if raw_prev_end is not None:
                raw_prev_delta = end_f - raw_prev_end
            raw_prev_end = end_f

        # ---- carry update -----------------------------------------------------------------------------------
        if not mit or (j == 0 and not (cycle_mode and cyc == 1)):
            carry_mid, carry_end = mid, end
        elif cycle_mode:
            if j % cyc != cyc - 1:
                carry_mid, carry_end = mid, end  # inside a cycle the trained message passing is left untouched
            else:
                k = j // cyc
                if k == 0:
                    acc_mid, acc_end = mid, end
                    ref_mid_norm = mid.float().norm(dim=-1, keepdim=True)
                    ref_end_norm = end.float().norm(dim=-1, keepdim=True)
                else:
                    cand_mid, cand_end = mid.float(), end.float()
                    old_mid, old_end = acc_mid.float(), acc_end.float()
                    update = 1.0 - _cos(cand_end, old_end)  # how far this cycle moved the exit state
                    if rec is not None:
                        tag = "last" if is_prompt else "gen"
                        rec.add(f"cycle_update_{tag}", k, update[:, -1:])
                        rec.add(f"cycle_cos_first_{tag}", k, _cos(cand_end[:, -1:], exits[0][1][:, -1:]))
                    if ctrl.cycle_alpha != 1.0:
                        cand_mid = old_mid + ctrl.cycle_alpha * (cand_mid - old_mid)
                        cand_end = old_end + ctrl.cycle_alpha * (cand_end - old_end)
                    if ctrl.cycle_norm_band is not None:
                        cand_mid = _clamp_norm(cand_mid, ref_mid_norm, ctrl.cycle_norm_band)
                        cand_end = _clamp_norm(cand_end, ref_end_norm, ctrl.cycle_norm_band)
                    accept = ~halted
                    newly = torch.zeros_like(halted)
                    if ctrl.cycle_reject is not None:
                        rejected = ~halted & (update > ctrl.cycle_reject)
                        accept = accept & ~rejected
                        newly = newly | rejected
                        halt_pass = torch.where(rejected, torch.full_like(halt_pass, j + 1 - cyc), halt_pass)
                    if ctrl.cycle_halt_eps is not None:
                        converged = accept & (update < ctrl.cycle_halt_eps)
                        newly = newly | converged
                        halt_pass = torch.where(converged, torch.full_like(halt_pass, j + 1), halt_pass)
                    halted = halted | newly
                    m = accept.unsqueeze(-1)
                    acc_mid = torch.where(m, cand_mid, old_mid).to(dtype)
                    acc_end = torch.where(m, cand_end, old_end).to(dtype)
                carry_mid, carry_end = acc_mid, acc_end
                exits.append((acc_mid, acc_end))
        else:  # scheme == "pass": generic per-pass mitigations
            cand_mid, cand_end = mid.float(), end.float()
            old_mid, old_end = carry_mid.float(), carry_end.float()
            if j >= ctrl.trained_passes:
                if ctrl.damp_alpha != 1.0:
                    cand_mid = old_mid + ctrl.damp_alpha * (cand_mid - old_mid)
                    cand_end = old_end + ctrl.damp_alpha * (cand_end - old_end)
                if ctrl.norm_band is not None and ref_end_norm is not None:
                    cand_mid = _clamp_norm(cand_mid, ref_mid_norm, ctrl.norm_band)
                    cand_end = _clamp_norm(cand_end, ref_end_norm, ctrl.norm_band)
            accept = ~halted
            if ctrl.halt:
                update = 1.0 - _cos(cand_end, old_end)
                if j >= ctrl.halt_min_passes:
                    converged = update < ctrl.halt_eps
                    growing = torch.zeros_like(converged)
                    if ctrl.halt_growth_tol is not None and prev_update is not None:
                        growing = update > (1.0 + ctrl.halt_growth_tol) * prev_update
                    newly = ~halted & (converged | growing)
                    accept = ~halted & ~growing  # a token whose update grows keeps its previous state
                    halt_pass = torch.where(newly & growing, torch.full_like(halt_pass, j), halt_pass)
                    halt_pass = torch.where(newly & ~growing, torch.full_like(halt_pass, j + 1), halt_pass)
                    halted = halted | newly
                prev_update = update
            m = accept.unsqueeze(-1)
            carry_mid = torch.where(m, cand_mid, old_mid).to(dtype)
            carry_end = torch.where(m, cand_end, old_end).to(dtype)
            if j == ctrl.trained_passes - 1:
                ref_mid_norm = carry_mid.float().norm(dim=-1, keepdim=True)
                ref_end_norm = carry_end.float().norm(dim=-1, keepdim=True)

    if cycle_mode:
        exit_list = exits if num_exits > 1 else [exits[-1]]
    else:
        exit_list = [(carry_mid, carry_end)]

    if rec is not None:
        if is_prompt:
            rec.halt_hist_last.extend(halt_pass[:, -1].tolist())
            rec.halt_hist_all.extend(halt_pass.flatten().tolist())
            rec.add("exit_norm_last", 0, exit_list[-1][1].float()[:, -1:].norm(dim=-1))
        if step_trace:
            rec.trace.append(torch.stack(step_trace))

    # Coda: exactly the block-state layout the stock forward hands to the post-loop layers, once per exit
    outputs = []
    for e, (exit_mid, exit_end) in enumerate(exit_list):
        offset = None if e == 0 else coda_cache_base + (e - 1) * num_coda_layers - loop_end
        hidden = exit_end
        block = torch.cat([pre_block, pre_hidden.unsqueeze(-2), exit_mid.unsqueeze(-2)], dim=-2)
        for layer in layers[loop_end:]:
            new_hidden = run(layer, hidden, block, cache_offset=offset)
            if layer.is_block_boundary:
                block = torch.cat([block, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_hidden
        hidden = text_model.final_input(block, hidden)[0]
        outputs.append(text_model.norm(hidden).to(inputs_embeds.dtype))
    return outputs


def combine_exits(logps: torch.Tensor, rule: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine per-exit next-token log-probs `[n_exits, batch, vocab]`.

    Returns (combined log-probs `[batch, vocab]`, index of the exit each row halted at; -1 = no single exit).
    """
    n_exits, batch, _ = logps.shape
    none = torch.full((batch,), -1, dtype=torch.long, device=logps.device)
    if n_exits == 1 or rule == "last":
        return logps[-1], torch.full_like(none, n_exits - 1)
    if rule == "mean_logprob":
        return torch.log_softmax(logps.mean(dim=0), dim=-1), none
    if rule == "conf":
        best = logps.max(dim=-1).values.argmax(dim=0)
        return logps[best, torch.arange(batch, device=logps.device)], best
    if rule == "agree":
        # Halting on logit convergence: stop at the first exit whose top-1 token equals the previous exit's.
        # If the exits never agree, fall back to the geometric mean of all exits.
        top = logps.argmax(dim=-1)  # [n_exits, batch]
        out = torch.log_softmax(logps.mean(dim=0), dim=-1)
        chosen = none.clone()
        for e in range(1, n_exits):
            hit = (chosen < 0) & (top[e] == top[e - 1])
            if bool(hit.any()):
                out = torch.where(hit.unsqueeze(-1), torch.log_softmax(logps[e - 1 : e + 1].mean(dim=0), dim=-1), out)
                chosen = torch.where(hit, torch.full_like(chosen, e), chosen)
        return out, chosen
    raise ValueError(f"unknown exit_rule {rule!r}")


def build_prompt_ids(tokenizer, item: dict, device) -> torch.Tensor:
    msgs = [{"role": "user", "content": item["prompt"]}]
    txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    return tokenizer(txt + REPLY_HEADER, return_tensors="pt")["input_ids"].to(device)


def make_control(model, num_passes: int, mitigated: bool, overrides: dict | None = None) -> LoopControl:
    text_model = find_text_model(model)
    params = dict(MITIGATION_DEFAULTS)
    if overrides:
        params.update(overrides)
    for key in ("norm_band", "cycle_norm_band"):
        if params.get(key) is not None:
            params[key] = tuple(params[key])
    return LoopControl(
        num_passes=num_passes, mitigated=mitigated, trained_passes=text_model.config.loop_num_passes, **params
    )


@torch.no_grad()
def greedy_decode(
    model,
    input_ids: torch.Tensor,
    ctrl: LoopControl,
    rec: PassRecorder | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    stop_id: int | None = None,
    return_first_logits: bool = False,
):
    """Greedy decoding of a batch of equal-length prompts with a fresh per-pass (and per-exit) cache."""
    text_model = find_text_model(model)
    embed = model.get_input_embeddings()
    gate_state = {"scale": 1.0}
    hooks = []
    if ctrl.mitigated and ctrl.scheme == "pass" and ctrl.gate_scale != 1.0:
        for mod in text_model.modules():
            if type(mod).__name__ == "Inkling2LoopMessageGate":
                hooks.append(mod.register_forward_hook(_gate_scale_hook(gate_state)))
    try:
        cache = DynamicCache(config=text_model.config)
        step_ids = input_ids
        generated = []
        first_logits = None
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        group_logps, group_top1 = [], []
        for t in range(max_new_tokens):
            hiddens = looped_text_forward(text_model, embed(step_ids), cache, ctrl, rec, gate_state)
            logits = torch.stack(
                [model.logit_softcap(model.lm_head(h[:, -1:]).float())[:, 0] for h in hiddens]
            )  # [n_exits, batch, vocab]
            if len(hiddens) == 1:
                scores = logits[0]
                chosen = None
            else:
                scores, chosen = combine_exits(torch.log_softmax(logits, dim=-1), ctrl.exit_rule)
            if rec is not None:
                if chosen is not None:
                    rec.exit_choice.extend(chosen[~finished].tolist())
                if rec.cand_ids is not None:
                    lp = torch.log_softmax(logits, dim=-1)
                    group_logps.append(lp[:, :, rec.cand_ids].cpu())
                    group_top1.append(lp.argmax(dim=-1).cpu())
            if t == 0 and return_first_logits:
                first_logits = logits
            nxt = scores.argmax(dim=-1)
            generated.append(nxt)
            if stop_id is not None:
                finished |= nxt == stop_id
                if bool(finished.all()):
                    break
            step_ids = nxt.unsqueeze(-1)
        if rec is not None and rec.cand_ids is not None:
            rec.exit_logps.append(group_logps)
            rec.exit_top1.append(group_top1)
    finally:
        for h in hooks:
            h.remove()
    gen = torch.stack(generated, dim=1)
    return (gen, first_logits) if return_first_logits else gen


def summarize(rec: PassRecorder, ctrl: LoopControl) -> dict:
    stats: dict = {"num_passes": ctrl.num_passes, "executed_passes": ctrl.executed_passes, "mitigated": ctrl.mitigated}
    for tag in ("last", "all", "gen"):
        end_norm = rec.mean(f"end_norm_{tag}")
        stats[f"end_norm_{tag}"] = end_norm
        stats[f"mid_norm_{tag}"] = rec.mean(f"mid_norm_{tag}")
        stats[f"norm_growth_{tag}"] = [round(v / end_norm[0], 5) for v in end_norm] if end_norm else []
        for key in ("cos_prev", "rel_update", "update_cos"):
            stats[f"{key}_{tag}"] = rec.mean(f"{key}_{tag}")
    exit_norm = rec.mean("exit_norm_last")
    stats["exit_norm_last"] = exit_norm[0] if exit_norm else None
    if ctrl.mitigated:
        active = ctrl.num_passes > ctrl.trained_passes
        if ctrl.scheme == "cycle":
            stats["mitigation"] = {
                "scheme": "cycle", "active": active, "num_exits": ctrl.num_exits,
                "cycle_alpha": ctrl.cycle_alpha, "cycle_norm_band": ctrl.cycle_norm_band,
                "cycle_halt_eps": ctrl.cycle_halt_eps, "cycle_reject": ctrl.cycle_reject,
                "exit_rule": ctrl.exit_rule,
            }
            for tag in ("last", "gen"):
                # index k = cycle k+1 vs. the accepted exit of the cycles before it (index 0 unused)
                stats[f"cycle_update_{tag}"] = rec.mean(f"cycle_update_{tag}")[: ctrl.executed_passes // ctrl.trained_passes]
                stats[f"cycle_cos_first_{tag}"] = rec.mean(f"cycle_cos_first_{tag}")[: ctrl.executed_passes // ctrl.trained_passes]
        else:
            stats["mitigation"] = {
                "scheme": "pass", "active": active, "damp_alpha": ctrl.damp_alpha, "norm_band": ctrl.norm_band,
                "halt": ctrl.halt, "halt_eps": ctrl.halt_eps, "halt_growth_tol": ctrl.halt_growth_tol,
                "halt_min_passes": ctrl.halt_min_passes, "gate_scale": ctrl.gate_scale,
            }
        for tag, hist in (("last", rec.halt_hist_last), ("all", rec.halt_hist_all)):
            if hist:
                # passes after which the state-level halting froze a token's exit state (prompt positions)
                stats[f"mean_state_halt_pass_{tag}"] = round(sum(hist) / len(hist), 4)
                stats[f"frac_state_halted_early_{tag}"] = round(
                    sum(1 for h in hist if h < ctrl.executed_passes) / len(hist), 4
                )
        if rec.exit_choice:
            n = len(rec.exit_choice)
            hist = {}
            for c in rec.exit_choice:
                key = "no_agreement" if c < 0 else str((c + 1) * ctrl.trained_passes)
                hist[key] = hist.get(key, 0) + 1
            # pass count of the exit at which each decoded token's logits converged
            stats["logit_halt_pass_hist"] = {k: round(v / n, 4) for k, v in sorted(hist.items())}
    return stats


@torch.no_grad()
def run_looped_batch(
    model, tokenizer, items: list[dict], num_passes: int, mitigated: bool = False, overrides: dict | None = None,
    recorder: PassRecorder | None = None,
) -> dict:
    device = next(model.parameters()).device
    ctrl = make_control(model, num_passes, mitigated, overrides)
    rec = recorder if recorder is not None else PassRecorder(num_passes)
    stop_id = tokenizer.convert_tokens_to_ids(END_MESSAGE)
    t0 = time.time()

    # Batch prompts of identical token length together: no padding, so batching is exact.
    all_ids = [build_prompt_ids(tokenizer, item, device) for item in items]
    groups: dict[int, list[int]] = {}
    for i, ids in enumerate(all_ids):
        groups.setdefault(ids.shape[1], []).append(i)

    preds = [""] * len(items)
    order = []
    for _, idxs in sorted(groups.items()):
        batch = torch.cat([all_ids[i] for i in idxs], dim=0)
        gen = greedy_decode(model, batch, ctrl, rec, stop_id=stop_id)
        order.append(idxs)
        for row, i in zip(gen.tolist(), idxs):
            if stop_id in row:
                row = row[: row.index(stop_id)]
            preds[i] = tokenizer.decode(row, skip_special_tokens=True).strip()

    stats = summarize(rec, ctrl)
    stats["seconds"] = round(time.time() - t0, 2)
    stats["n_length_groups"] = len(groups)
    return {"predictions": preds, "norm_stats": stats, "group_order": order}
