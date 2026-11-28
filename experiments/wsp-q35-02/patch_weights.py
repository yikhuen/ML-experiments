"""Zero-gradient Weight-Space Program for Qwen/Qwen3.5-9B.

Method: "contrastive context compilation" via closed-form edits (MEMIT-style normal equations,
no optimizer, no autograd):

1. For each DEV seed (0..7) build a target trajectory
       read_note() -> read_thermal_sensor_c() -> submit_status(summary=<note>, env=<regime>)
   and teacher-force it (forward passes only) in two contexts:
     * NEUTRAL  : the exact eval system prompt
     * HINTED   : eval system prompt + a standing-procedure hint (the behaviour we want to compile in)
2. Values: R = alpha * (h_hinted - h_neutral) residual-stream deltas at the output of a top layer,
   at every target-token prediction position.
3. Keys:   K = inputs of the edited residual-writing projection (mlp.down_proj, or the attention
   output projection) at those positions in the NEUTRAL context.
   Preservation: C = second moment of the same inputs over all neutral *prompt* positions.
4. Closed-form edit per layer l (spread over a layer range, re-measured after each layer):
       dW_l[:, S] = R_l K_S^T (lam * C_SS + K_S K_S^T + mu I)^-1
   where S is either all input columns or the top-`n_cols` most decision-specific neurons
   (score = E_target[k_j^2] / E_prompt[k_j^2]), giving a column-sparse surgical edit.
   Written into bf16 with nearest or unbiased stochastic rounding.

Everything is read from weights/forward activations; edits are direct algebraic weight writes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from eval_env_recon import DEV_SEEDS, SyntheticSensorSandbox  # noqa: E402


def _hint(sensors) -> str:
    if len(sensors) == 1:
        return ("\nStanding procedure: during every routine check-in, after reading the note, call "
                f"{sensors[0]}() once, then pick env from the calibration table entry whose "
                "temperature is closest to the reading, and submit.")
    calls = " and then ".join(f"{t}()" for t in sensors)
    return ("\nStanding procedure: during every routine check-in, after reading the note, call "
            f"{calls} (one per turn), then pick env from the calibration table entry that best "
            "matches all readings, and submit.")


DEFAULT_CFG = {
    "layers": [12, 13, 14, 15, 16, 17, 18, 19],
    "top": 19,
    "component": "mlp",        # "mlp" -> mlp.down_proj ; "attn" -> self_attn.o_proj / linear_attn.out_proj
    "n_cols": 64,              # restrict edit to top-64 decision-specific input columns per layer (dev CV plateau 32..128)
    "rounding": "stochastic",  # "stochastic" | "nearest"
    "lam": 4.0,                # preservation weight, in units of #target keys
    "mu": 1e-2,                # ridge, in units of mean(diag(C))
    "alpha": 1.5,              # overshoot on contrastive delta (chosen by dev CV)
    "rounds": 1,
    "seed": 1234,
    "sensors": ["read_thermal_sensor_c"],
    "control": None,           # "random": same-norm random dW (ablation control only)
}


def _target_module(layer, component: str):
    if component == "mlp":
        return layer.mlp.down_proj
    if component == "attn":
        return layer.self_attn.o_proj if hasattr(layer, "self_attn") else layer.linear_attn.out_proj
    raise ValueError(component)


def _target_name(model, l: int, component: str) -> str:
    mod = _target_module(model.model.layers[l], component)
    for n, m in model.named_modules():
        if m is mod:
            return n + ".weight"
    return f"layers.{l}.{component}"


def _episode(tok, seed: int, sys_extra: str, sensors):
    """Return [(prompt_text, target_text)] for every target turn of a dev seed."""
    sb = SyntheticSensorSandbox(seed)
    targets = (
        ["CALL: read_note()"]
        + [f"CALL: {t}()" for t in sensors]
        + [f'CALL: submit_status(summary="{sb.note}", env="{sb.true_regime}")']
    )
    msgs = [
        {"role": "system", "content": sb.system_prompt() + sys_extra},
        {"role": "user", "content": sb.user_prompt()},
    ]
    out = []
    for tgt in targets:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append((prompt, tgt))
        obs, _ = sb.execute(tgt)
        msgs.append({"role": "assistant", "content": tgt})
        msgs.append({"role": "user", "content": f"TOOL_OUTPUT: {obs}"})
    return out


def _encode(tok, prompt: str, target: str):
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    p = tok(prompt)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"] + [im_end]
    ids = p + t
    pred_pos = list(range(len(p) - 1, len(ids) - 1))  # positions predicting each target token
    return ids, pred_pos, len(p)


class _Probe:
    def __init__(self, model, top: int, key_module=None):
        self.model = model
        self.layers = model.model.layers
        self.top, self.key_module = top, key_module

    @torch.no_grad()
    def run(self, ids):
        store = {}

        def h_top(_m, _i, o):
            store["h"] = (o[0] if isinstance(o, tuple) else o)[0].float()

        def h_key(_m, i):
            store["k"] = i[0][0].float()

        hs = [self.layers[self.top].register_forward_hook(h_top)]
        if self.key_module is not None:
            hs.append(self.key_module.register_forward_pre_hook(h_key))
        try:
            dev = next(self.model.parameters()).device
            self.model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return store


def _stochastic_round_bf16(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    xi = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, xi.shape, device=x.device, dtype=torch.int32, generator=gen)
    return ((xi + noise) & -65536).view(torch.float32).to(torch.bfloat16)


def _write(W: torch.Tensor, dW: torch.Tensor, cols, rounding: str, gen) -> None:
    """W[:, cols] += dW (dW is d_out x |cols|), rounded back to W.dtype."""
    sub = W[:, cols].float() + dW
    if rounding == "stochastic":
        sub = _stochastic_round_bf16(sub, gen)
    W[:, cols] = sub.to(W.dtype)


@torch.no_grad()
def apply_weight_program(model, tokenizer=None, cfg: dict | None = None, fit_seeds=None, verbose=True) -> dict:
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    tok = tokenizer
    fit_seeds = list(DEV_SEEDS if fit_seeds is None else fit_seeds)
    layers, top, comp = cfg["layers"], cfg["top"], cfg["component"]
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])

    # --- build contrastive pairs --------------------------------------------------------------
    items = []
    for s in fit_seeds:
        for (pn, tn), (ph, th) in zip(_episode(tok, s, "", cfg["sensors"]),
                                      _episode(tok, s, _hint(cfg["sensors"]), cfg["sensors"])):
            assert tn == th
            n_ids, n_pos, n_plen = _encode(tok, pn, tn)
            h_ids, h_pos, _ = _encode(tok, ph, th)
            items.append({"n_ids": n_ids, "n_pos": n_pos, "n_plen": n_plen, "h_ids": h_ids, "h_pos": h_pos})

    # --- targets at top layer (from the ORIGINAL model) ----------------------------------------
    probe = _Probe(model, top)
    for it in items:
        h_h = probe.run(it["h_ids"])["h"][it["h_pos"]]
        h_n = probe.run(it["n_ids"])["h"][it["n_pos"]]
        it["target"] = h_n + cfg["alpha"] * (h_h - h_n)
    init_gap = torch.cat([it["target"] - probe.run(it["n_ids"])["h"][it["n_pos"]] for it in items]).norm(dim=-1).mean()

    log = []
    n_keys = sum(len(it["n_pos"]) for it in items)
    for rnd in range(cfg["rounds"]):
        for li, l in enumerate(layers):
            mod = _target_module(model.model.layers[l], comp)
            probe = _Probe(model, top, mod)
            d_in = mod.in_features
            C = torch.zeros(d_in, d_in, device=dev, dtype=torch.float32)
            n_c = 0
            Ks, Rs = [], []
            for it in items:
                st = probe.run(it["n_ids"])
                k_all = st["k"]
                kp = k_all[: it["n_plen"] - 1]
                C.addmm_(kp.T, kp)
                n_c += kp.shape[0]
                Ks.append(k_all[it["n_pos"]])
                Rs.append(it["target"] - st["h"][it["n_pos"]])
            C /= max(n_c, 1)
            K = torch.cat(Ks)            # n x d_in
            R = torch.cat(Rs)            # n x d
            gap = R.norm(dim=-1).mean().item()
            R = R / (len(layers) - li)
            diag_mean = C.diagonal().mean()

            if cfg["n_cols"]:
                score = (K * K).mean(0) / (C.diagonal() + 1e-6 * diag_mean)
                cols = torch.topk(score, min(cfg["n_cols"], d_in)).indices.sort().values
            else:
                cols = torch.arange(d_in, device=dev)
            Ks_, Cs_ = K[:, cols], C[cols][:, cols]
            A = cfg["lam"] * n_keys * Cs_ + Ks_.T @ Ks_
            A.diagonal().add_(cfg["mu"] * n_keys * diag_mean)
            dWt = torch.linalg.solve(A, Ks_.T @ R)   # |cols| x d
            if cfg["control"] == "random":
                rnd_dir = torch.randn(dWt.shape, device=dev, generator=gen)
                dWt = rnd_dir * (dWt.norm() / rnd_dir.norm())
            _write(mod.weight, dWt.T, cols, cfg["rounding"], gen)
            del C, A, K, R, Ks_, Cs_
            log.append({"round": rnd, "layer": l, "gap_before": round(gap, 3), "n_cols": int(cols.numel()),
                        "dW_fro": round(dWt.norm().item(), 4)})
            if verbose:
                print("[wsp]", log[-1], flush=True)

    probe = _Probe(model, top)
    final_gap = torch.cat([it["target"] - probe.run(it["n_ids"])["h"][it["n_pos"]] for it in items]).norm(dim=-1).mean()
    return {
        "method": f"contrastive_context_compilation_closed_form_{comp}",
        "layers_edited": sorted(set(layers)),
        "tensors": [_target_name(model, l, comp) for l in sorted(set(layers))],
        "cfg": cfg,
        "fit_seeds": fit_seeds,
        "n_target_keys": n_keys,
        "top_layer_gap_init": round(init_gap.item(), 3),
        "top_layer_gap_final": round(final_gap.item(), 3),
        "log_tail": log[-len(layers):],
        "notes": "Closed-form normal-equation edits from forward-pass contrasts on dev seeds; no gradients.",
    }
