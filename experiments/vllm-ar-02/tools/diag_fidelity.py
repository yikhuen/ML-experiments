"""Diagnose fidelity gap: compare reference vs vLLM outputs under different sampling configs."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import eval_serve as ev

gc = json.loads(Path(hf_hub_download(ev.MODEL_ID, "generation_config.json")).read_text())
print("generation_config:", gc)
ref = ev.get_reference_outputs()
tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
for i in (0, 1, 3):
    print(f"--- REF[{i}] ---\n{ref[i][:400]!r}")
print("ref identical across duplicate prompts:", all(ref[i] == ref[i % 8] for i in range(64)))

from vllm import LLM, SamplingParams
llm = LLM(model=ev.MODEL_ID, dtype="bfloat16", gpu_memory_utilization=0.85)
for name, kw in [("greedy", {}), ("greedy+rep1.05", {"repetition_penalty": 1.05})]:
    sp = SamplingParams(temperature=0.0, max_tokens=ev.MAX_NEW_TOKENS, **kw)
    outs = [o.outputs[0].text for o in llm.generate(ev.PROMPTS, sp, use_tqdm=False)]
    fid = ev.token_overlap_fidelity(ref, outs, tok)
    print(f"=== {name}: fidelity={fid:.4f}")
    print(f"CAND[0]: {outs[0][:400]!r}")
