"""Verification + mechanism diagnostics for the Inkling-2-Mini recurrent core.

Verification (must all pass before any result is trustworthy):
  V1  The instrumented forward is numerically identical to the stock
      transformers forward when mitigation is disabled.
  V2  `num_passes` genuinely executes P core passes for every P in the grid
      (plus 24) -- i.e. it is NOT silently clamped to the checkpoint's 3 --
      with matching per-pass KV/conv cache layer counts.
  V3  Batched (left-padded) decoding gives the same predictions as batch-1.

Diagnostics (why does late-pass accuracy collapse?):
  D1  Per-pass end-of-core hidden-state RMS norm  -> norm growth / blow-up.
  D2  Per-pass cosine vs previous pass            -> oscillation / limit cycle.
  D3  Per-pass *answer-token* distribution via an early-exit readout through
      the real post-loop layers (18-23) + lm_head -> true logit flip-flopping.

D3 is the decisive one: it measures whether the model's committed answer keeps
changing with depth (flip-flopping) or converges to a confidently wrong state.
Run with: python scripts/run_gpu.py --gpu h100 --cmd "python experiments/loop-ink-02/verify_and_diagnose.py"
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

import loop_engine as LE  # noqa: E402  (registers AutoModelForCausalLM mapping)
from eval_loops import PASS_GRID, make_multihop_benchmark  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.masking_utils import (  # noqa: E402
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).with_name("diagnostics.json")


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
# D3: per-pass early-exit answer readout (no cache writes)
# ---------------------------------------------------------------------------
@torch.no_grad()
def per_pass_answer_readout(model, tokenizer, items, num_passes, mitigation=None, batch_size=8, damp_override=None):
    """For each core pass k, decode the answer-token distribution obtained by
    exiting the loop at pass k and running the real post-loop layers + lm_head.

    The prompt is suffixed with "N" so the next token *is* the 2-digit node
    suffix: the argmax then directly names the predicted node, instead of the
    uninformative leading "N" token.
    """
    lm = model.model.language_model
    cfg = lm.config
    loop_start, loop_end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    head = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    mit = mitigation or LE.MitigationConfig(enabled=False)
    damp = mit.resolve_damp(num_passes) if damp_override is None else float(damp_override)

    results = []
    for bstart in range(0, len(items), batch_size):
        batch = items[bstart : bstart + batch_size]
        prompts = [LE.build_prompt(tokenizer, it) + "N" for it in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        inputs_embeds = lm.embed_tokens(enc["input_ids"])
        position_ids = (enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)

        mask_kwargs = {
            "config": cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": enc["attention_mask"],
            "cache": None,
            "position_ids": position_ids,
        }
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        reld = {
            "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
        }

        def run_layer(layer, h, bs, messages=None):
            args = (h, bs) if messages is None else (h, bs, messages)
            return layer(
                *args,
                attention_mask=masks[layer.attention_type],
                relative_distance=reld[layer.attention_type],
                conv_mask=masks["linear_attention"],
                cache=None,
                position_ids=position_ids,
            )

        h = inputs_embeds
        bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
        for layer in lm.layers[:loop_start]:
            nh = run_layer(layer, h, bs)
            if layer.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh
        pre_h, pre_bs = h, bs
        npre = pre_bs.shape[-2]

        def early_exit_logits(h_core, bs_core):
            hh, bb = h_core, bs_core
            for layer in lm.layers[loop_end:]:
                nh = run_layer(layer, hh, bb)
                if layer.is_block_boundary:
                    bb = torch.cat([bb, hh.unsqueeze(-2)], dim=-2)
                hh = nh
            hh = lm.final_input(bb, hh)[0]
            hh = lm.norm(hh).to(inputs_embeds.dtype)
            return head(hh[:, -1])

        gold_toks = []
        for it in batch:
            gold_ids = tokenizer(it["answer"])["input_ids"]
            gold_toks.append(gold_ids[1] if len(gold_ids) > 1 else gold_ids[0])
            results.append({"id": it["id"], "hops": it["hops"], "answer": it["answer"], "passes": []})

        def readout(k, h_k, bs_k, rel=None, cos=None):
            """Early-exit at pass k; store only scalars (never retain states)."""
            logits = early_exit_logits(h_k, bs_k).float()
            lp = torch.log_softmax(logits, dim=-1)
            top = logits.argmax(-1)
            rms = h_k.float().pow(2).mean(-1).sqrt()[:, -1]
            for j, it in enumerate(batch):
                pred_str = ("N" + tokenizer.decode([int(top[j])])).strip()
                results[bstart + j]["passes"].append({
                    "pass": k,
                    "pred": pred_str,
                    "correct": bool(pred_str == it["answer"]),
                    "gold_logprob": round(float(lp[j, gold_toks[j]]), 4),
                    "gold_rank": int((logits[j] > logits[j, gold_toks[j]]).sum()),
                    "top_logprob": round(float(lp[j].max()), 4),
                    "state_rms": round(float(rms[j]), 3),
                    "rel_delta": (None if rel is None else round(float(rel[j, -1]), 5)),
                    "cos_prev": (None if cos is None else round(float(cos[j, -1]), 5)),
                })
            del logits, lp, top, rms

        for layer in lm.layers[loop_start:loop_end]:
            nh = run_layer(layer, h, bs)
            if layer.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh
        pass1_rms = h.float().pow(2).mean(-1).sqrt()
        readout(1, h, bs)

        for loop_idx in range(1, num_passes):
            prev_bs = bs[..., npre + 1 :, :]
            prev_h = h
            h, bs = pre_h, pre_bs
            for lli, layer in enumerate(lm.layers[loop_start:loop_end]):
                msg = lm.message_input(prev_bs, prev_h, lli)
                if damp != 1.0:
                    msg = msg * damp
                nh = run_layer(layer, h, bs, messages=msg)
                if layer.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh
            if mit.enabled and mit.norm_stabilize > 0:
                cur = h.float().pow(2).mean(-1).sqrt()
                sc = (pass1_rms / cur.clamp_min(1e-6)).clamp(0.2, 5.0)
                sc = 1.0 + mit.norm_stabilize * (sc - 1.0)
                h = (h.float() * sc.unsqueeze(-1)).to(h.dtype)
            rel = LE._rel_delta(h, prev_h)
            cos = LE._cosine(h, prev_h)
            readout(loop_idx + 1, h, bs, rel=rel, cos=cos)
            del prev_bs, prev_h, rel, cos
        del h, bs, pre_h, pre_bs, inputs_embeds, masks, reld
        torch.cuda.empty_cache()
    return results


def summarize_readout(results):
    """Aggregate per-pass readout into norm-growth vs flip-flop evidence."""
    n_passes = len(results[0]["passes"])
    out = {"n_passes": n_passes, "per_pass": [], "per_item_flips": {}}
    for k in range(n_passes):
        rows = [r["passes"][k] for r in results]
        out["per_pass"].append({
            "pass": k + 1,
            "acc": round(sum(x["correct"] for x in rows) / len(rows), 4),
            "mean_gold_logprob": round(sum(x["gold_logprob"] for x in rows) / len(rows), 4),
            "mean_gold_rank": round(sum(x["gold_rank"] for x in rows) / len(rows), 2),
            "mean_top_logprob": round(sum(x["top_logprob"] for x in rows) / len(rows), 4),
            "mean_state_rms": round(sum(x["state_rms"] for x in rows) / len(rows), 3),
        })
    # flip-flopping: how often does the argmax answer change between passes?
    flips, unique_counts, settles = [], [], []
    for r in results:
        seq = [p["pred"] for p in r["passes"]]
        flips.append(sum(1 for a, b in zip(seq, seq[1:]) if a != b))
        unique_counts.append(len(set(seq)))
        # last pass index at which the prediction changed (1-based)
        last_change = 0
        for i, (a, b) in enumerate(zip(seq, seq[1:])):
            if a != b:
                last_change = i + 2
        settles.append(last_change)
    out["mean_argmax_flips"] = round(sum(flips) / len(flips), 3)
    out["mean_unique_preds"] = round(sum(unique_counts) / len(unique_counts), 3)
    out["mean_last_change_pass"] = round(sum(settles) / len(settles), 2)
    out["frac_never_settles"] = round(sum(1 for s in settles if s >= n_passes) / len(settles), 4)
    rms0 = out["per_pass"][0]["mean_state_rms"]
    out["rms_growth_ratio"] = round(out["per_pass"][-1]["mean_state_rms"] / max(rms0, 1e-6), 4)
    return out


# ---------------------------------------------------------------------------
def main():
    report = {}
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    log("loaded", type(model).__name__)
    items = make_multihop_benchmark()
    tc = model.config.text_config

    # ---- V1: instrumented forward == stock forward ----------------------
    ctrl = LE.get_controller(model)
    ctrl.uninstall()
    tc.loop_num_passes = 3
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc = tok([LE.build_prompt(tok, it) for it in items[:2]], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        stock = model(**enc, use_cache=False).logits[:, -1].float().clone()
    torch.cuda.empty_cache()
    ctrl.install()
    ctrl.mit = LE.MitigationConfig(enabled=False)
    ctrl.set_passes(3)
    ctrl.reset_stats(collect=True)
    with torch.no_grad():
        instr = model(**enc, use_cache=False).logits[:, -1].float().clone()
    torch.cuda.empty_cache()
    maxdiff = float((stock - instr).abs().max())
    agree = bool((stock.argmax(-1) == instr.argmax(-1)).all())
    report["V1_instrumented_matches_stock"] = {
        "max_abs_logit_diff": maxdiff,
        "argmax_agreement": agree,
        "pass": bool(maxdiff == 0.0 and agree),
    }
    log("V1", report["V1_instrumented_matches_stock"])

    # ---- V2: pass counts genuinely execute ------------------------------
    v2 = {}
    for P in list(PASS_GRID) + [24]:
        out = LE.run_looped_batch(model, tok, items[:4], num_passes=P, mitigated=False, batch_size=4)
        ns = out["norm_stats"]
        v2[str(P)] = {
            "requested": ns["requested_passes"],
            "executed": ns["executed_passes"],
            "passes_match": ns["passes_match"],
            "cache_layers": ns["cache_layers"],
            "expected_cache_layers": ns["expected_cache_layers"],
            "cache_match": ns["cache_layers"] == ns["expected_cache_layers"],
            "core_layer_visits": ns["core_layer_visits"],
        }
        log("V2 P=", P, v2[str(P)])
        torch.cuda.empty_cache()
    report["V2_pass_execution"] = v2
    report["V2_all_pass"] = all(v["passes_match"] and v["cache_match"] for v in v2.values())

    # ---- V3: batched == unbatched ---------------------------------------
    sub = items[:6]
    b1 = LE.run_looped_batch(model, tok, sub, num_passes=3, mitigated=False, batch_size=1)["predictions"]
    b6 = LE.run_looped_batch(model, tok, sub, num_passes=3, mitigated=False, batch_size=6)["predictions"]
    report["V3_batching"] = {
        "batch1": b1,
        "batch6": b6,
        "identical": b1 == b6,
        "n_agree": sum(int(a == b) for a, b in zip(b1, b6)),
    }
    log("V3", report["V3_batching"])
    torch.cuda.empty_cache()

    # ---- D1/D2/D3: mechanism -------------------------------------------
    diag = {}
    for P in (3, 6, 12, 16):
        res = per_pass_answer_readout(model, tok, items, num_passes=P, batch_size=4)
        diag[str(P)] = summarize_readout(res)
        log(f"D P={P}:", json.dumps({k: v for k, v in diag[str(P)].items() if k != "per_pass"}))
        for row in diag[str(P)]["per_pass"]:
            log("   ", row)
    report["D_naive_per_pass_readout"] = diag

    OUT.write_text(json.dumps(report, indent=2))
    log("\nwrote", OUT)


if __name__ == "__main__":
    main()
