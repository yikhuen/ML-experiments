"""Diagnostic: per-prompt fidelity breakdown of serve_engine vs cached HF reference.

Does not modify eval_serve.py; reuses its prompts/scoring for an apples-to-apples view.
Usage: python experiments/vllm-ar-01/diag_fidelity.py
"""

from __future__ import annotations

import eval_serve as ev
import serve_engine
from transformers import AutoTokenizer


def main() -> None:
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    ref = ev.get_reference_outputs()
    engine = serve_engine.build_engine(ev.MODEL_ID)
    cand = serve_engine.generate_batch(engine, ev.PROMPTS, max_new_tokens=ev.MAX_NEW_TOKENS)
    for i in range(8):
        rt = tok.encode(ref[i], add_special_tokens=False)
        ct = tok.encode(cand[i], add_special_tokens=False)
        n = min(len(rt), len(ct), 32)
        pref = sum(a == b for a, b in zip(rt[:n], ct[:n])) / max(n, 1)
        first_div = next((k for k, (a, b) in enumerate(zip(rt, ct)) if a != b), None)
        rset, cset = set(rt), set(ct)
        f1 = 2 * len(rset & cset) / max(len(rset) + len(cset), 1)
        print(f"===== prompt {i}: pref32={pref:.3f} f1={f1:.3f} first_divergence_tok={first_div} "
              f"len_ref={len(rt)} len_cand={len(ct)}")
        print("REF :", repr(ref[i][:240]))
        print("CAND:", repr(cand[i][:240]))
    print("overall fidelity:", ev.token_overlap_fidelity(ref, cand, tok))
    print("cand unique outputs:", len(set(cand)))


if __name__ == "__main__":
    main()
