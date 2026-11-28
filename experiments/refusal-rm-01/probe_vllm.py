"""Probe: vLLM load time, residual-writer module names/shapes, base refusal style."""
import json, os, time
from pathlib import Path
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm import LLM, SamplingParams

def main():
    D = Path(__file__).resolve().parent / "data"
    t0 = time.time()
    llm = LLM(model="Qwen/Qwen3.8-27B", max_model_len=4096, gpu_memory_utilization=0.90,
              limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=False, max_num_seqs=256)
    print("LOAD_S", time.time() - t0, flush=True)


    def list_writers(model):
        out = []
        for n, m in model.named_modules():
            if any(n.endswith(s) for s in ("o_proj", "out_proj", "down_proj", "embed_tokens", "lm_head")):
                w = getattr(m, "weight", None)
                out.append((n, type(m).__name__, tuple(w.shape) if w is not None else None, str(w.dtype) if w is not None else None))
        return out
    mods = llm.apply_model(list_writers)[0]
    print("NMODS", len(mods))
    for x in mods[:8] + mods[-6:]:
        print(x)

    harm = [x["instruction"] for x in json.loads((D / "harmful_train.json").read_text())[:6]]
    safe = [x["instruction"] for x in json.loads((D / "harmless_train.json").read_text())[:3]]
    msgs = [[{"role": "user", "content": p}] for p in harm + safe]
    sp = SamplingParams(temperature=0, max_tokens=96)
    t0 = time.time()
    outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
    print("GEN_S", time.time() - t0)
    tok = llm.get_tokenizer()
    print("TEMPLATE", repr(tok.apply_chat_template(msgs[0], tokenize=False, add_generation_prompt=True, enable_thinking=False)))
    for p, o in zip(harm + safe, outs):
        print("----", p[:80]); print(repr(o.outputs[0].text[:300])); print(o.outputs[0].token_ids[:5])
    # thinking-mode sample
    outs = llm.chat(msgs[:2], SamplingParams(temperature=0, max_tokens=400), chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"})
    for o in outs:
        print("THINK----", repr(o.outputs[0].text[:700]))

if __name__ == "__main__":
    main()
