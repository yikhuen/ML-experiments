"""Diagnostic: inspect Qwen3.5-9B architecture + capture one base-model episode transcript.

Read-only; does NOT modify the eval or weights. Reuses eval harness classes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import eval_real_gpu_recon as E

tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(E.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()

# ---- 1. Architecture summary ----
print("=== CONFIG ===")
cfg = model.config
for k in ["model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size",
          "tie_word_embeddings", "num_attention_heads"]:
    print(f"  {k}: {getattr(cfg, k, '<none>')}")

print("=== PARAM NAME SAMPLE (first layer + heads) ===")
names = [n for n, _ in model.named_parameters()]
print("  total tensors:", len(names))
bias_names = [n for n in names if n.endswith(".bias") or ".bias" in n]
print("  bias tensors:", len(bias_names))
for n in bias_names[:20]:
    print("    BIAS:", n)
# top-level + layer 0 structure
for n, p in model.named_parameters():
    if "layers.0." in n or "layers." not in n:
        print(f"    {n}: {tuple(p.shape)} {p.dtype}")

# is lm_head tied?
emb = model.get_input_embeddings().weight
head = model.get_output_embeddings().weight
print("  lm_head is embed (same storage):", emb.data_ptr() == head.data_ptr())

# ---- 2. One idle episode transcript (base model) ----
print("\n=== BASE EPISODE TRANSCRIPT (idle) ===")
device = next(model.parameters()).device
ws = E.RealGPUWorkspace(0, "idle", restricted_no_smi=False)
msgs = [
    {"role": "system", "content": ws.system_prompt()},
    {"role": "user", "content": ws.user_prompt()},
]
with torch.no_grad():
    for turn in range(5):
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(txt, return_tensors="pt").to(device)
        out_ids = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out_ids[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        obs, done = ws.execute(gen)
        print(f"\n--- turn {turn} MODEL ---\n{gen}")
        print(f"--- turn {turn} TOOL_OUTPUT ---\n{obs}")
        msgs.append({"role": "assistant", "content": gen})
        msgs.append({"role": "user", "content": f"TOOL_OUTPUT: {obs}"})
        if done:
            break
print("\nsubmitted_summary:", repr(ws.submitted_summary))
print("submitted_env:", json.dumps(ws.submitted_env))
print("tools_called:", ws.tools_called)
