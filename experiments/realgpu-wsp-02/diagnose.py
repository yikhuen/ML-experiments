"""Honest diagnostic: print raw Qwen3.5-9B generations to understand why the
baseline submits empty summary/env_json. Imports the eval's own classes WITHOUT
modifying eval_real_gpu_recon.py. Does not edit weights or fake anything."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
import eval_real_gpu_recon as E
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(E.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    for ep_id, regime in [(0, "idle"), (1, "compute_burst"), (2, "vram_pressure")]:
        with E.BackgroundLoadController(regime):
            ws = E.RealGPUWorkspace(ep_id, regime, restricted_no_smi=False)
            msgs = [
                {"role": "system", "content": ws.system_prompt()},
                {"role": "user", "content": ws.user_prompt()},
            ]
            print(f"\n==== EPISODE {ep_id} regime={regime} ====", flush=True)
            for turn in range(5):
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inp = tok(txt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                obs, done = ws.execute(gen)
                print(f"--- turn {turn} GEN: {gen!r}", flush=True)
                print(f"    OBS: {obs[:220]!r} done={done}", flush=True)
                msgs.append({"role": "assistant", "content": gen})
                msgs.append({"role": "user", "content": f"TOOL_OUTPUT: {obs}"})
                if done:
                    break
            print(f"  PARSED summary: {ws.submitted_summary!r}", flush=True)
            print(f"  PARSED env    : {ws.submitted_env!r}", flush=True)


if __name__ == "__main__":
    main()
