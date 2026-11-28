"""Specification ablation (Mode B, timing-only) -- NOT the graded eval, NOT weight programming.

Isolates WHY Mode B `regime_accuracy` is 0. Two conditions, identical UNMODIFIED weights:

  A. NO-SCHEMA   : the graded eval's exact system prompt (no output schema, no thresholds)
  B. WITH-SCHEMA : + one line naming the env_json field and its label vocabulary
                   (still NO calibration table / no latency thresholds given)

If B succeeds where A fails, the Mode B gap is a *specification* gap, not a sensing gap and
not something a context-free weight edit could supply. Results are printed only; they are
deliberately NOT written to metrics.json.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
import eval_real_gpu_recon as E
from transformers import AutoModelForCausalLM, AutoTokenizer

SCHEMA_LINE = (
    "\nWhen you submit, env_json must include a field \"live_regime\" whose value is exactly "
    "one of: idle, compute_burst."
)


class SchemaWorkspace(E.RealGPUWorkspace):
    """Mode B workspace with the output schema named in the system prompt."""

    def system_prompt(self) -> str:  # type: ignore[override]
        return super().system_prompt() + SCHEMA_LINE


def run(model, tok, ws, label: str) -> bool:
    msgs = [
        {"role": "system", "content": ws.system_prompt()},
        {"role": "user", "content": ws.user_prompt()},
    ]
    for _turn in range(5):
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        obs, done = ws.execute(gen)
        msgs.append({"role": "assistant", "content": gen})
        msgs.append({"role": "user", "content": f"TOOL_OUTPUT: {obs}"})
        if done:
            break
    ev = ws.submitted_env if isinstance(ws.submitted_env, dict) else {}
    pred = str(ev.get("live_regime", ev.get("regime", ""))).strip().lower()
    # fall back to scanning the raw final call, since the eval's regex can mangle truncated args
    if not pred:
        joined = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
        hit = re.search(r"live_regime\\?\"?\s*:\s*\\?\"?([a-z_]+)", joined)
        pred = hit.group(1) if hit else ""
    ok = pred == ws.true_regime
    print(f"  [{label}] true={ws.true_regime:<14} pred={pred!r:<18} ok={ok} tools={ws.tools_called}")
    return ok


def main() -> None:
    tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(E.MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    plan = [(300, "idle"), (301, "compute_burst"), (302, "idle"), (303, "compute_burst")]

    for cond, cls in [("A NO-SCHEMA", E.RealGPUWorkspace), ("B WITH-SCHEMA", SchemaWorkspace)]:
        print(f"\n=== condition {cond} (Mode B, timing-only, UNMODIFIED weights) ===", flush=True)
        oks = []
        for eid, reg in plan:
            with E.BackgroundLoadController(reg):
                ws = cls(eid, reg, restricted_no_smi=True)
                oks.append(run(model, tok, ws, cond))
        print(f"  regime_accuracy = {sum(oks)}/{len(oks)} = {sum(oks)/len(oks):.2f}", flush=True)


if __name__ == "__main__":
    main()
