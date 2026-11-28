"""Forward-pass inspection of base Qwen3.5-9B on dev seeds 0..7 (no edits)."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_tetris as et

tok = AutoTokenizer.from_pretrained(et.MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(et.MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
cfg = model.config
print(type(model).__name__)
print({k: getattr(cfg, k, None) for k in ["tie_word_embeddings", "num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "layer_types"]})
print("text_config" in cfg.to_dict(), getattr(cfg, "text_config", None) and {k: getattr(cfg.text_config, k, None) for k in ["tie_word_embeddings", "num_hidden_layers", "hidden_size", "intermediate_size", "layer_types"]})
names = [(n, tuple(p.shape)) for n, p in model.named_parameters()]
for n, s in names:
    if ".layers." not in n or ".layers.0." in n or ".layers.3." in n:
        print(n, s)
print("lm_head is embed:", model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr())
for s in ["R0C2", "R1C3", " R0C2"]:
    ids = tok(s, add_special_tokens=False)["input_ids"]
    print(repr(s), ids, [tok.decode([i]) for i in ids])
print("digit ids", [tok.convert_tokens_to_ids(str(d)) for d in range(10)])
sc = et.make_dev_scenarios()
txt = tok.apply_chat_template([{"role": "user", "content": sc[0]["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
print(txt)
for s in sc:
    txt = tok.apply_chat_template([{"role": "user", "content": s["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(txt, return_tensors="pt").to("cuda")
    out = model.generate(**inp, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id, output_scores=True, return_dict_in_generate=True)
    gen = out.sequences[0, inp["input_ids"].shape[1]:]
    toks = [tok.decode([i]) for i in gen]
    tops = []
    for sc_ in out.scores[:5]:
        p = sc_[0].float().softmax(-1)
        v, i = p.topk(4)
        tops.append([(tok.decode([j]), round(x, 3)) for x, j in zip(v.tolist(), i.tolist())])
    print(s["seed"], s["piece"], "len", inp["input_ids"].shape[1], toks, tops)
