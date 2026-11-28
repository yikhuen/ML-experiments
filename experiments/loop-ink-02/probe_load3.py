import torch, traceback, time
from transformers import AutoTokenizer, AutoConfig
from transformers.models.inkling2_loop import modeling_inkling2_loop as M
MODEL_ID="thinkingmachines/Inkling-2-Mini"
print("exported:", [n for n in dir(M) if n.startswith("Inkling2Loop") and ("For" in n or n.endswith("Model"))])
cls = M.Inkling2LoopForConditionalGeneration
print("conv mapping:", getattr(cls, "_checkpoint_conversion_mapping", None))
t=time.time()
try:
    model = cls.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    print("LOADED", round(time.time()-t,1),"s", type(model).__name__)
    print("mem", round(torch.cuda.max_memory_allocated()/2**30,2),"GiB")
    n=sum(p.numel() for p in model.parameters()); print("params", n/1e9, "B")
    tc=model.config.text_config
    print("loop:", tc.loop_layer_index_start, tc.loop_layer_index_end, tc.loop_num_passes, tc.loop_gate_rank)
    tok=AutoTokenizer.from_pretrained(MODEL_ID)
    msgs=[{"role":"user","content":"What is 2+2? Reply with only the number."}]
    txt=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print("---chat template---"); print(repr(txt[:600]))
    enc=tok(txt, return_tensors="pt").to("cuda")
    out=model.generate(**enc, max_new_tokens=16, do_sample=False)
    print("GEN:", repr(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
except Exception as e:
    print("FAILED", round(time.time()-t,1),"s"); traceback.print_exc()
