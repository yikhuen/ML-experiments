"""Try loading the model exactly how eval_loops.py does, and report what happens."""
import torch, traceback, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
print("torch", torch.__version__, "cap", torch.cuda.get_device_capability())
try:
    import modelopt; print("modelopt", modelopt.__version__)
except Exception as e:
    print("modelopt NOT installed:", e)

t=time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
print("tokenizer ok", time.time()-t, type(tok).__name__)

t=time.time()
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    print("LOADED in", round(time.time()-t,1), "s ->", type(model).__name__)
    print("config class:", type(model.config).__name__)
    tc = getattr(model.config, "text_config", model.config)
    for k in ("loop_layer_index_start","loop_layer_index_end","loop_num_passes","loop_gate_rank","num_hidden_layers"):
        print("  ", k, "=", getattr(tc, k, "<absent>"))
    print("mem", round(torch.cuda.max_memory_allocated()/2**30,2), "GiB")
    print("dtype sample:", {n: str(p.dtype) for n,p in list(model.named_parameters())[:5]})
except Exception as e:
    print("LOAD FAILED after", round(time.time()-t,1), "s")
    traceback.print_exc()
