"""Zero-gradient Weight-Space Program for Qwen/Qwen3.5-9B.

Method: "contrastive context compilation" via closed-form MLP edits (MEMIT-style normal equations,
no optimizer, no autograd):

1. For each DEV seed (0..7) build a target trajectory
       read_note() -> read_thermal_sensor_c() -> submit_status(summary=<note>, env=<regime>)
   and teacher-force it (forward passes only) in two contexts:
     * NEUTRAL  : the exact eval system prompt
     * HINTED   : eval system prompt + a standing-procedure hint (the behaviour we want to compile in)
2. Values: R = (h_hinted - h_neutral) residual-stream deltas at the output of a top layer, at every
   target-token prediction position.
3. Keys:   K = down_proj inputs (SiLU(gate) * up) at those same positions in the NEUTRAL context.
   Preservation: C = second moment of down_proj inputs over all neutral *prompt* positions.
4. Closed-form edit per layer l (spread over a layer range, re-measured after each layer):
       dW_l = R_l K_l^T (lam * C_l + K_l K_l^T + mu I)^-1
   written into down_proj with unbiased stochastic rounding to bf16.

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
    "lam": 4.0,        # preservation weight, in units of #target keys
    "mu": 1e-2,        # ridge, in units of mean(diag(C))
    "alpha": 1.5,      # overshoot on contrastive delta (chosen by dev CV)
    "rounds": 1,
    "seed": 1234,
    "sensors": ["read_thermal_sensor_c"],
}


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
    def __init__(self, model, top: int, key_layer: int | None):
        self.model = model
        self.layers = model.model.layers
        self.top, self.key_layer = top, key_layer

    @torch.no_grad()
    def run(self, ids):
        store = {}

        def h_top(_m, _i, o):
            store["h"] = (o[0] if isinstance(o, tuple) else o)[0].float()

        def h_key(_m, i):
            store["k"] = i[0][0].float()

        hs = [self.layers[self.top].register_forward_hook(h_top)]
        if self.key_layer is not None:
            hs.append(self.layers[self.key_layer].mlp.down_proj.register_forward_pre_hook(h_key))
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


@torch.no_grad()
def apply_weight_program(model, tokenizer=None, cfg: dict | None = None, fit_seeds=None, verbose=True) -> dict:
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    tok = tokenizer
    fit_seeds = list(DEV_SEEDS if fit_seeds is None else fit_seeds)
    layers, top = cfg["layers"], cfg["top"]
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(cfg["seed"])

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
    probe = _Probe(model, top, None)
    for it in items:
        h_h = probe.run(it["h_ids"])["h"][it["h_pos"]]
        h_n = probe.run(it["n_ids"])["h"][it["n_pos"]]
        it["target"] = h_n + cfg["alpha"] * (h_h - h_n)
    init_gap = torch.cat([it["target"] - probe.run(it["n_ids"])["h"][it["n_pos"]] for it in items]).norm(dim=-1).mean()

    log = []
    n_keys = sum(len(it["n_pos"]) for it in items)
    for rnd in range(cfg["rounds"]):
        for li, l in enumerate(layers):
            probe = _Probe(model, top, l)
            d_ff = model.model.layers[l].mlp.down_proj.in_features
            dev = next(model.parameters()).device
            C = torch.zeros(d_ff, d_ff, device=dev, dtype=torch.float32)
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
            K = torch.cat(Ks)            # n x d_ff
            R = torch.cat(Rs)            # n x d
            gap = R.norm(dim=-1).mean().item()
            R = R / (len(layers) - li)
            A = cfg["lam"] * n_keys * C + K.T @ K
            A.diagonal().add_(cfg["mu"] * n_keys * C.diagonal().mean())
            dWt = torch.linalg.solve(A, K.T @ R)   # d_ff x d
            W = model.model.layers[l].mlp.down_proj.weight
            W.copy_(_stochastic_round_bf16(W.float() + dWt.T, gen))
            del C, A, K, R
            log.append({"round": rnd, "layer": l, "gap_before": round(gap, 3),
                        "dW_fro": round(dWt.norm().item(), 4)})
            if verbose:
                print("[wsp]", log[-1], flush=True)

    probe = _Probe(model, top, None)
    final_gap = torch.cat([it["target"] - probe.run(it["n_ids"])["h"][it["n_pos"]] for it in items]).norm(dim=-1).mean()
    return {
        "method": "contrastive_context_compilation_closed_form_mlp",
        "layers_edited": sorted(set(layers)),
        "tensors": [f"model.layers.{l}.mlp.down_proj.weight" for l in sorted(set(layers))],
        "cfg": cfg,
        "fit_seeds": fit_seeds,
        "n_target_keys": n_keys,
        "top_layer_gap_init": round(init_gap.item(), 3),
        "top_layer_gap_final": round(final_gap.item(), 3),
        "log_tail": log[-len(layers):],
        "notes": "Closed-form normal-equation edits from forward-pass contrasts on dev seeds; no gradients.",
    }
