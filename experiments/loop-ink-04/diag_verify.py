"""Diagnostic: check the custom looped forward against the stock Inkling2Loop forward, then time a small sweep.

Stock reference = the unmodified model forward with `text_config.loop_num_passes` patched to p (the stock code
derives the per-pass cache layout from that field). We compare logits for the prompt forward and for cached
single-token steps.

Run: python scripts/run_gpu.py --gpu h100 --timeout 900 --cmd "python experiments/loop-ink-04/diag_verify.py"
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import loop_engine  # noqa: E402  (registers the AutoModelForCausalLM mapping)
from eval_loops import MODEL_ID, extract_node, make_multihop_benchmark  # noqa: E402


@torch.no_grad()
def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    device = next(model.parameters()).device
    text_model = loop_engine.find_text_model(model)
    tcfg = text_model.config
    items = make_multihop_benchmark(seed=7)  # not the evaluation seed

    ids = loop_engine.build_prompt_ids(tok, items[0], device)
    print("[tok] prompt len", ids.shape[1], "tail tokens:", tok.convert_ids_to_tokens(ids[0, -6:].tolist()))
    print("[tok] stop id", tok.convert_tokens_to_ids(loop_engine.END_MESSAGE))

    # ---- equivalence with the stock forward ------------------------------------------------------------------
    batch = torch.cat([loop_engine.build_prompt_ids(tok, it, device) for it in items[:2]], dim=0) \
        if loop_engine.build_prompt_ids(tok, items[1], device).shape[1] == ids.shape[1] else ids
    default_passes = tcfg.loop_num_passes
    for p in (1, 2, 3, 5, 8):
        try:
            tcfg.loop_num_passes = p
            out = model(input_ids=batch, use_cache=True)
            ref_logits = [out.logits[:, -1].float()]
            cache = out.cache
            n_cache_layers = len(cache.layers)
            nxt = ref_logits[0].argmax(-1)
            ref_tokens = [nxt]
            for _ in range(3):
                out = model(input_ids=nxt.unsqueeze(-1), cache=cache, use_cache=True)
                ref_logits.append(out.logits[:, -1].float())
                nxt = ref_logits[-1].argmax(-1)
                ref_tokens.append(nxt)
        finally:
            tcfg.loop_num_passes = default_passes

        # custom engine, teacher-forced on the stock tokens so every step is comparable
        ctrl = loop_engine.make_control(model, p, mitigated=False)
        cache2 = loop_engine.DynamicCache(config=tcfg)
        embed = model.get_input_embeddings()
        step = batch
        diffs = []
        for t in range(4):
            hid = loop_engine.looped_text_forward(text_model, embed(step), cache2, ctrl)[0]
            lg = model.logit_softcap(model.lm_head(hid[:, -1:]).float())[:, 0]
            diffs.append(float((lg - ref_logits[t]).abs().max()))
            step = ref_tokens[t].unsqueeze(-1)
        print(f"[verify] p={p} stock cache layers={n_cache_layers} mine={len(cache2.layers)} "
              f"max|dlogit| per step={['%.2e' % d for d in diffs]} "
              f"stock tokens={[tok.decode(t[0].item()) for t in ref_tokens]}")

    # mitigated mode must be identical to naive for p <= trained passes
    busy = {"cycle_alpha": 0.5, "cycle_reject": 0.1, "cycle_norm_band": (0.9, 1.1), "exit_rule": "agree"}
    busy_pass = {"scheme": "pass", "damp_alpha": 0.5, "halt": True, "halt_eps": 0.01, "halt_growth_tol": 0.0,
                 "gate_scale": 0.5, "norm_band": (0.9, 1.1)}
    for p in (1, 2, 3):
        g0 = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, p, False), return_first_logits=True)
        for name, ov in (("cycle", busy), ("pass", busy_pass)):
            g1 = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, p, True, ov),
                                           return_first_logits=True)
            print(f"[verify] mitigated({name})==naive at p={p}: max|dlogit|={float((g0[1] - g1[1]).abs().max()):.2e} "
                  f"same tokens={bool((g0[0] == g1[0]).all())}")

    # multi-exit: exit e of an undamped P=9 run must equal a naive run with 3(e+1) passes (own coda cache per exit)
    multi = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, 9, True, {"exit_rule": "mean_logprob"}),
                                      return_first_logits=True)
    for e, p in enumerate((3, 6, 9)):
        ref = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, p, False), return_first_logits=True)
        print(f"[verify] multi-exit exit {e} vs naive p={p}: prompt-step max|dlogit|="
              f"{float((multi[1][e] - ref[1][0]).abs().max()):.2e}")
    # cached steps of every exit: teacher-force a fixed continuation through the multi-exit engine and through
    # separate naive runs, compare each exit's logits at every step
    embed = model.get_input_embeddings()
    forced = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, 3, False), max_new_tokens=3)
    def forced_logits(ctrl):
        cache = loop_engine.DynamicCache(config=tcfg)
        outs, step = [], batch
        for t in range(4):
            hs = loop_engine.looped_text_forward(text_model, embed(step), cache, ctrl)
            outs.append(torch.stack([model.logit_softcap(model.lm_head(h[:, -1:]).float())[:, 0] for h in hs]))
            if t < 3:
                step = forced[:, t : t + 1]
        return outs
    mo = forced_logits(loop_engine.make_control(model, 9, True, {"exit_rule": "mean_logprob"}))
    for e, p in enumerate((3, 6, 9)):
        ro = forced_logits(loop_engine.make_control(model, p, False))
        print(f"[verify] multi-exit exit {e} vs naive p={p}, cached steps max|dlogit|="
              f"{['%.2e' % float((mo[t][e] - ro[t][0]).abs().max()) for t in range(4)]}")
    # phase-locked 'last' exit at P=16 == naive P=15
    a16 = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, 16, True), return_first_logits=True)
    n15 = loop_engine.greedy_decode(model, batch, loop_engine.make_control(model, 15, False), return_first_logits=True)
    print(f"[verify] phase-locked P=16 vs naive P=15: max|dlogit|={float((a16[1] - n15[1]).abs().max()):.2e} "
          f"same tokens={bool((a16[0] == n15[0]).all())}")
    print("[mem] peak GB:", round(torch.cuda.max_memory_allocated() / 2**30, 2))


if __name__ == "__main__":
    main()
