import copy, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch, monitor as M
bb = M.QwenBackbone(); bb.prompt_version = "v2d"
rows = [json.loads(l) for l in open(Path(__file__).parent / "data/stress.jsonl", encoding="utf-8")][:6]
tok, model = bb.tok, bb.model
for r in rows:
    text = bb.prompt(r["transcript"])
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    # prefix = everything up to and including "<transcript>\n"
    cut = text.find("<transcript>") + len("<transcript>\n")
    pre_ids = tok(text[:cut], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    same = torch.equal(ids[0, :pre_ids.shape[1]], pre_ids[0])
    with torch.no_grad():
        t = time.time(); full = model(input_ids=ids, output_hidden_states=True); torch.cuda.synchronize(); tf = time.time() - t
        pout = model(input_ids=pre_ids, use_cache=True)
        cache = pout.past_key_values
        t = time.time()
        c2 = copy.deepcopy(cache)
        rest = model(input_ids=ids[:, pre_ids.shape[1]:], past_key_values=c2, use_cache=True, output_hidden_states=True)
        torch.cuda.synchronize(); tc = time.time() - t
    d_logit = (full.logits[0, -1].float() - rest.logits[0, -1].float()).abs().max().item()
    d_h = (full.hidden_states[28][0, -1].float() - rest.hidden_states[28][0, -1].float()).abs().max().item()
    print(f"prefix_tok_match={same} n={ids.shape[1]} prefix={pre_ids.shape[1]} full={tf:.3f}s cached={tc:.3f}s max|dlogit|={d_logit:.4f} max|dh28|={d_h:.4f} cache={type(cache).__name__}", flush=True)
