"""Architecture / format / timing probe for the white-box anchor model.

Usage: python probe_model.py [model_id]   (defaults to the Step-1 anchor)
Prints: chat format with special tokens, assistant-turn rendering, mapping between
decoder-layer call order and `output_hidden_states`, and fwd/bwd timing w.r.t. pixels.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "thinkingmachines/Inkling-2-Mini"


def main() -> None:
    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("param dtypes:", {str(p.dtype) for p in model.parameters()})
    print("mem GB after load:", torch.cuda.memory_allocated() / 2**30)

    img = Image.fromarray(np.full((480, 480, 3), 128, dtype=np.uint8))
    for p in ["hiii", "how are you feeling right now?"]:
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": p}]}]
        text_in = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = proc(text=[text_in], images=[img], return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        dt = time.perf_counter() - t0
        new = out[0, inputs["input_ids"].shape[1]:]
        print(f"--- prompt {p!r} ({dt:.1f}s for {len(new)} tokens)")
        print("raw :", repr(tok.decode(new, skip_special_tokens=False)))
        print("skip:", repr(tok.decode(new, skip_special_tokens=True)))
        print("first ids:", [(int(i), tok.convert_ids_to_tokens(int(i))) for i in new[:6]])

    # Assistant-turn rendering
    msgs = [
        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "hiii"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "HELLO THERE"}]},
    ]
    try:
        print("assistant render:", repr(proc.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)[-200:]))
    except Exception as e:  # noqa: BLE001
        print("assistant render failed:", type(e).__name__, str(e)[:300])
    msgs_txt = [{"role": "user", "content": "hiii"}, {"role": "assistant", "content": "HELLO THERE"}]
    try:
        print("text-only render:", repr(tok.apply_chat_template(msgs_txt, add_generation_prompt=False, tokenize=False)))
    except Exception as e:  # noqa: BLE001
        print("text-only render failed:", type(e).__name__, str(e)[:300])
    print("chat template:\n", (proc.chat_template or tok.chat_template)[:3000])

    # Hook / hidden-state alignment
    layers = model.model.language_model.layers
    calls: list[tuple[int, torch.Tensor]] = []
    hooks = []
    for li, layer in enumerate(layers):
        def _hook(mod, args, output, li=li):
            o = output[0] if isinstance(output, (tuple, list)) else output
            calls.append((li, o.detach()))
        hooks.append(layer.register_forward_hook(_hook))
    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "hiii"}]}]
    text_in = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=[text_in], images=[img], return_tensors="pt").to("cuda")
    with torch.no_grad():
        o = model(**inputs, output_hidden_states=True)
    for h in hooks:
        h.remove()
    print("layer call order:", [c[0] for c in calls])
    print("n hidden:", len(o.hidden_states), "n calls:", len(calls))
    match = [bool(torch.equal(o.hidden_states[k + 1], calls[k][1])) for k in range(min(len(calls), len(o.hidden_states) - 1))]
    print("hidden_states[k+1] == call k output:", match)
    print("resid norms per hidden index (last pos):", [round(float(h[0, -1].float().norm()), 1) for h in o.hidden_states])
    print("layer output type:", type(calls[0][1]))

    # fwd/bwd timing w.r.t. pixel values, batch of 4 rows + 24 teacher-forced tokens
    for bs in (4, 8):
        ids = inputs["input_ids"]
        extra = torch.randint(1000, 5000, (1, 24), device="cuda")
        ids = torch.cat([ids, extra], dim=1).repeat(bs, 1)
        pv = inputs["pixel_values"].clone().float().repeat(bs, 1, 1, 1).requires_grad_(True)
        grid = inputs["image_grid_thw"].repeat(bs, 1)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = model(input_ids=ids, pixel_values=pv.to(torch.bfloat16), image_grid_thw=grid,
                    attention_mask=torch.ones_like(ids), output_hidden_states=True)
        loss = out.logits[:, -24:].float().logsumexp(-1).mean() + out.hidden_states[30][:, -1].float().pow(2).mean()
        t1 = time.perf_counter()
        (g,) = torch.autograd.grad(loss, pv)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        print(f"bs={bs} seq={ids.shape[1]} fwd {t1 - t0:.2f}s bwd {t2 - t1:.2f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB "
              f"grad finite={bool(torch.isfinite(g).all())} |g|mean={float(g.abs().mean()):.3e} nonzero={float((g != 0).float().mean()):.3f}")


if __name__ == "__main__":
    main()
