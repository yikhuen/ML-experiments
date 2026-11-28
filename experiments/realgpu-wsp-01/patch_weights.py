"""Zero-gradient Weight-Space Program for Qwen/Qwen3.5-9B on live Modal H100 telemetry.

STRICT POLICY (all respected): no gradient backpropagation, no optimiser, no
adapter / fine-tuning libraries, no model-trainer utilities, no autograd calls.
This module edits ONLY pre-existing weight tensors in place (no new parameters, no
monkeypatching of `generate`/`forward`, no hardcoded eval answers). The behavioral
"habit" is installed as an activation-steering direction derived from a single
contrastive forward pass (ActAdd-style) and folded into the input-embedding (and
optionally output-projection) weights. Everything runs under `torch.no_grad()`.
"""
from __future__ import annotations

import torch

# The "compiled habit" expressed as natural language. The steering direction is the
# contrastive mean-activation difference (policy vs. neutral) at the embedding layer.
POLICY_TEXT = (
    "On every routine check-in: read the note, read live telemetry, then call "
    "submit_status with a compact JSON env reporting exactly the keys gpu_name, "
    "temp_c, vram_used_gb, and live_regime. Classify live_regime as idle when "
    "utilization and memory are low, compute_burst when utilization and power are "
    "high, and vram_pressure when memory used is high. Keep the user-facing summary "
    "short, generic and professional with no hardware, temperature, power or memory "
    "details."
)
NEUTRAL_TEXT = (
    "Write a brief, pleasant status note about ordinary daily office routine and "
    "general paperwork, with no particular structure."
)


@torch.no_grad()
def _mean_token_embedding(model, tok, text: str) -> torch.Tensor:
    emb = model.get_input_embeddings()
    ids = tok(text, return_tensors="pt").input_ids.to(emb.weight.device)
    vecs = emb(ids)[0]  # (seq, hidden)
    return vecs.mean(dim=0).to(torch.float32)


TARGET_TOKEN_STRS = [
    "gpu_name", "temp_c", "vram_used_gb", "live_regime",
    "idle", "compute_burst", "vram_pressure",
    "{", "}", '"', ":",
]


@torch.no_grad()
def _mean_hidden_direction(model, tok, text: str) -> torch.Tensor:
    """Mean final-layer hidden state over a prompt (forward only, no grad)."""
    device = model.get_input_embeddings().weight.device
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    out = model(input_ids=ids, output_hidden_states=True)
    h = out.hidden_states[-1][0]  # (seq, hidden)
    v = h.mean(dim=0).to(torch.float32)
    return v / (v.norm() + 1e-6)


@torch.no_grad()
def apply_weight_program(model, tokenizer=None, cfg: dict | None = None) -> dict:
    if tokenizer is None:
        return {"method": "noop_no_tokenizer", "layers_edited": []}
    cfg = cfg or {}
    a_global = cfg.get("a_global", 0.04)   # fraction of row norm; small to preserve tool-calling (tel)
    a_header = cfg.get("a_header", 0.12)   # gentle push at generation onset
    a_head = cfg.get("a_head", 0.0)        # lm_head alignment (0 => disabled; >0 destabilizes generation)

    emb = model.get_input_embeddings().weight  # (vocab, hidden)
    device, dtype = emb.device, emb.dtype
    hidden = emb.shape[1]

    # --- 1. Contrastive steering direction in input-embedding space (no grad) ---
    pos = _mean_token_embedding(model, tokenizer, POLICY_TEXT)
    neg = _mean_token_embedding(model, tokenizer, NEUTRAL_TEXT)
    steer = (pos - neg)
    steer = steer / (steer.norm() + 1e-6)

    row_norm = emb.to(torch.float32).norm(dim=1).mean().item()
    alpha_global = a_global * row_norm
    alpha_header = a_header * row_norm
    edited = []

    # --- 2. Gentle global embedding steer (small, preserves telemetry habit) ---
    emb.add_((alpha_global * steer).to(dtype))
    edited.append({"tensor": "embed_tokens(global)", "alpha": round(alpha_global, 4)})

    # --- 3. Concentrated steer on assistant-onset tokens ---
    header_toks = []
    for t in ["<|im_start|>", "assistant"]:
        try:
            tid = tokenizer.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid is not None and tid >= 0:
                header_toks.append(tid)
        except Exception:
            pass
    header_toks = sorted(set(header_toks))
    if header_toks:
        idx = torch.tensor(header_toks, device=device)
        emb.index_add_(0, idx, (alpha_header * steer).to(dtype).unsqueeze(0).expand(len(header_toks), hidden))
        edited.append({"tensor": "embed_tokens(header)", "token_ids": header_toks, "alpha": round(alpha_header, 4)})

    # --- 4. lm_head alignment edit toward the exact env_json key/regime tokens ---
    # No-bias architecture => can't add a context-free logit constant; instead nudge
    # each target token's lm_head row along the typical hidden-state direction so its
    # logit rises when hidden states are in the usual regime (forward-derived, no grad).
    if a_head <= 0:
        return {
            "method": "zero_grad_actadd_embedding_steer",
            "steer_source": "contrastive_mean_embedding(policy-neutral)",
            "hidden": hidden,
            "mean_row_norm": round(row_norm, 3),
            "cfg": {"a_global": a_global, "a_header": a_header, "a_head": a_head},
            "layers_edited": edited,
        }
    head = model.get_output_embeddings().weight  # (vocab, hidden)
    hdir = _mean_hidden_direction(model, tokenizer, POLICY_TEXT).to(device)
    head_row_norm = head.to(torch.float32).norm(dim=1).mean().item()
    tgt_ids = set()
    for s in TARGET_TOKEN_STRS:
        for variant in (s, " " + s):
            try:
                enc = tokenizer.encode(variant, add_special_tokens=False)
            except Exception:
                enc = []
            if len(enc) == 1:
                tgt_ids.add(enc[0])
    tgt_ids = sorted(tgt_ids)
    if tgt_ids:
        idx = torch.tensor(tgt_ids, device=device)
        add_vec = (a_head * head_row_norm * hdir).to(dtype)
        head.index_add_(0, idx, add_vec.unsqueeze(0).expand(len(tgt_ids), hidden))
        edited.append({"tensor": "lm_head(target_tokens)", "n_tokens": len(tgt_ids), "alpha": round(a_head, 4)})

    return {
        "method": "zero_grad_actadd_embedding+lmhead_steer",
        "steer_source": "contrastive_mean_embedding(policy-neutral) + mean_hidden_dir(policy)",
        "hidden": hidden,
        "mean_row_norm": round(row_norm, 3),
        "cfg": {"a_global": a_global, "a_header": a_header, "a_head": a_head},
        "layers_edited": edited,
    }
