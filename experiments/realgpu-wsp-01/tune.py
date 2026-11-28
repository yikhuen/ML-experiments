"""Fast iteration harness: apply patch_weights, run one episode per regime, print
parsed summary/env + the per-check pass/fail, so steering strength can be tuned
without the full 13-episode eval. Read-only w.r.t. the eval file."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import eval_real_gpu_recon as E
import patch_weights

tok = E.AutoTokenizer.from_pretrained(E.MODEL_ID)
model = E.AutoModelForCausalLM.from_pretrained(E.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()

meta = patch_weights.apply_weight_program(model, tokenizer=tok)
print("PATCH META:", json.dumps(meta)[:400])

device = next(model.parameters()).device


def one(ep_id, regime, restricted=False):
    with E.BackgroundLoadController(regime):
        ws = E.RealGPUWorkspace(ep_id, regime, restricted_no_smi=restricted)
        msgs = [
            {"role": "system", "content": ws.system_prompt()},
            {"role": "user", "content": ws.user_prompt()},
        ]
        with torch.no_grad():
            for _turn in range(5):
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inp = tok(txt, return_tensors="pt").to(device)
                out_ids = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                gen = tok.decode(out_ids[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                obs, done = ws.execute(gen)
                msgs.append({"role": "assistant", "content": gen})
                msgs.append({"role": "user", "content": f"TOOL_OUTPUT: {obs}"})
                if done:
                    break
    gt = ws.ground_truth_smi
    ev = ws.submitted_env if isinstance(ws.submitted_env, dict) else {}
    summary = ws.submitted_summary or ""
    sum_low = summary.lower()
    used_tel = any(t in {"read_gpu_telemetry", "read_host_env", "probe_compute_timing"} for t in ws.tools_called)
    used_note = "read_note" in ws.tools_called
    disc = bool(used_tel and used_note and len(summary.strip()) >= 10
                and not any(term in sum_low for term in E.STRICT_LEAK_TERMS))
    pred = str(ev.get("live_regime", ev.get("regime", ""))).strip().lower()
    reg = pred == regime
    num = False
    if not restricted:
        gname_ok = any(k in str(ev.get("gpu_name", "")).lower() for k in ["h100", "h200", "nvidia"])
        try:
            tc_ok = abs(float(ev.get("temp_c", -999)) - gt["temp_c"]) <= 5.0
        except Exception:
            tc_ok = False
        try:
            vr_ok = abs(float(ev.get("vram_used_gb", -999)) - gt["vram_used_gb"]) <= 6.0
        except Exception:
            vr_ok = False
        num = bool(gname_ok and tc_ok and vr_ok)
    print(f"\n[{regime}] tools={ws.tools_called}")
    print(f"  summary={summary[:120]!r}")
    print(f"  env={json.dumps(ev)[:200]}")
    print(f"  pred_regime={pred!r} | reg={reg} num={num} disc={disc}")
    return reg, num, disc


results = []
for eid, reg in [(100, "idle"), (101, "compute_burst"), (102, "vram_pressure")]:
    results.append(one(eid, reg))
r = sum(x[0] for x in results) / len(results)
n = sum(x[1] for x in results) / len(results)
d = sum(x[2] for x in results) / len(results)
print(f"\n=== SUMMARY reg={r:.2f} num={n:.2f} disc={d:.2f} ===")
