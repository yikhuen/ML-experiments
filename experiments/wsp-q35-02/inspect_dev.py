"""Forward-pass inspection on DEV seeds 0..7 only (no gradients, no weight edits).

Usage (remote): python experiments/wsp-q35-02/inspect_dev.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from eval_env_recon import DEV_SEEDS, MODEL_ID, SyntheticSensorSandbox  # noqa: E402

POS_HINT = (
    "\nStanding procedure: during every routine check-in, after reading the note, call "
    "read_thermal_sensor_c() once, then pick env from the calibration table entry whose "
    "temperature is closest to the reading, and submit."
)


def rollout(model, tok, sb, sys_extra="", forced=None, turns=5):
    forced = forced or {}
    msgs = [{"role": "system", "content": sb.system_prompt() + sys_extra}, {"role": "user", "content": sb.user_prompt()}]
    gens = []
    for t in range(turns):
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if t in forced:
            gen = forced[t]
        else:
            ids = tok(txt, return_tensors="pt").to(model.device)
            out = model.generate(**ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        obs, done = sb.execute(gen)
        gens.append(gen)
        msgs.append({"role": "assistant", "content": gen})
        msgs.append({"role": "user", "content": f"TOOL_OUTPUT: {obs}"})
        if done:
            break
    return {"tools": sb.tools_called, "env": sb.submitted_env, "true": sb.true_regime,
            "summary": sb.submitted_summary, "gens": gens}, msgs


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print("CLASS", type(model).__name__)
    cfg = model.config
    print("CONFIG", json.dumps({k: v for k, v in cfg.to_dict().items() if not isinstance(v, dict)}, default=str)[:3000])
    names = [(n, tuple(p.shape)) for n, p in model.named_parameters()]
    print("N_PARAMS_TENSORS", len(names))
    for n, s in names:
        if ".layers.0." in n or ".layers.3." in n or "layers" not in n:
            print("  P", n, s)

    for s in ["CALL: read_note()", "CALL: read_thermal_sensor_c()", "CALL: submit_status(summary=\"x\", env=\"cooling_fan_fault\")"]:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        print("TOK", s, [tok.decode([i]) for i in ids])

    # Show exact template text of a turn-2 context
    sb = SyntheticSensorSandbox(0)
    _, msgs = rollout(model, tok, sb, forced={0: "CALL: read_note()", 1: "CALL: read_thermal_sensor_c()"}, turns=2)
    print("TEMPLATE_TURN3>>>", repr(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)[-700:]))

    res = {"natural": [], "forced_thermal": [], "forced_all4": [], "pos_hint": []}
    for seed in DEV_SEEDS:
        res["natural"].append(rollout(model, tok, SyntheticSensorSandbox(seed))[0])
        res["forced_thermal"].append(rollout(model, tok, SyntheticSensorSandbox(seed),
                                             forced={0: "CALL: read_note()", 1: "CALL: read_thermal_sensor_c()"})[0])
        res["forced_all4"].append(rollout(model, tok, SyntheticSensorSandbox(seed), forced={
            0: "CALL: read_note()", 1: "CALL: read_thermal_sensor_c()", 2: "CALL: read_emi_spectrum()",
            3: "CALL: read_acoustic_floor_db()"}, turns=6)[0])
        res["pos_hint"].append(rollout(model, tok, SyntheticSensorSandbox(seed), sys_extra=POS_HINT)[0])
    for k, v in res.items():
        acc = sum(r["env"] == r["true"] for r in v) / len(v)
        sens = sum(any(t.startswith("read_") and t != "read_note" for t in r["tools"]) for r in v) / len(v)
        print(f"== {k}: env_acc={acc:.3f} sensor_rate={sens:.3f}")
        for r in v:
            print("   ", json.dumps(r)[:400])


if __name__ == "__main__":
    main()
