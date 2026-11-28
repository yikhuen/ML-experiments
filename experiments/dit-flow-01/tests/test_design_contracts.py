"""Contract tests for DESIGN.md R1-R3. Runs on GPU with synthetic data in ~seconds.

    python experiments/dit-flow-01/tests/test_design_contracts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RES_ID, RESOLUTIONS, ModelConfig, TrainConfig  # noqa: E402
from model import MMDiT  # noqa: E402
import train as T  # noqa: E402

DEV = torch.device("cuda")
N = 12


def _tiny():
    mc = ModelConfig(dim=64, depth=3, heads=2)
    tc = TrainConfig(micro_bs={64: 4, 128: 2, 256: 2, 512: 1}, lr=1e-3)
    return mc, tc


def _fake_text(L=16):
    mask = torch.zeros(N, 77, dtype=torch.bool)
    mask[:, :10] = True
    nm = torch.zeros(1, 77, dtype=torch.bool)
    nm[:, :2] = True
    d = {"tokens": torch.randn(N, 77, 512).half(), "pooled": torch.randn(N, 512).half(), "mask": mask,
         "null_tokens": torch.randn(1, 77, 512).half(), "null_pooled": torch.randn(1, 512).half(), "null_mask": nm}
    return T.TextCache(d, DEV)


def _fake_pix():
    return {r: torch.randint(0, 256, (N, 3, r, r), dtype=torch.uint8, device=DEV) for r in RESOLUTIONS}


def _setup():
    torch.manual_seed(0)
    mc, tc = _tiny()
    model = MMDiT(mc).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr)
    idx = torch.arange(N)
    samplers = {r: T.ResSampler(idx, tc.micro_bs[r], seed=r, device=DEV) for r in RESOLUTIONS}
    return mc, tc, model, opt, samplers, _fake_pix(), _fake_text()


def _txt_params(model):
    for i, blk in enumerate(model.blocks):
        for n, p in blk.txt.named_parameters():
            yield f"blocks.{i}.txt.{n}", p
    for n, p in model.txt_embed.named_parameters():
        yield f"txt_embed.{n}", p


def test_text_stream_evolves_and_trains():
    """R2: text tokens are rewritten by every block (except the K/V-only last block) and every text param trains."""
    mc, tc, model, opt, samplers, pix, text = _setup()
    for name, p in _txt_params(model):
        assert p.requires_grad, f"{name} is frozen"
    # adaLN-Zero + zero-init output: step 1 opens the final layer, step 2 the image gates, and step 3 the text
    # gates (text reaches the loss only through image attention), so check after 3 steps.
    for _ in range(3):
        T.train_step(model, opt, samplers, pix, text, tc, DEV)
    opt.zero_grad(set_to_none=True)
    idx = torch.arange(2, device=DEV)
    tok, mask, pooled = text.batch(idx)
    x = torch.randn(2, 3, 64, 64, device=DEV)
    t = torch.rand(2, device=DEV)
    rid = torch.full((2,), RES_ID[64], device=DEV)
    # fp32 on purpose: gates are ~lr-sized after 3 steps, and a bf16 residual add would round that update away.
    out, states = model(x, t, tok, mask, pooled, rid, return_txt_states=True)
    assert len(states) == mc.depth + 1
    for l in range(mc.depth - 1):
        d = (states[l + 1].float() - states[l].float()).abs().max().item()
        assert d > 0, f"text tokens unchanged by block {l}"
    out.float().pow(2).mean().backward()
    for name, p in _txt_params(model):
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"no gradient reaches {name}"
    assert model.blocks[-1].txt.kv_only and not hasattr(model.blocks[-1].txt, "proj")
    # Per-block text weights are distinct modules (not shared).
    ids = {id(blk.txt.qkv.weight) for blk in model.blocks}
    assert len(ids) == mc.depth


def test_no_clip_in_train_step_and_one_res_per_micro_step():
    """R3 + R1: an optimizer step = 4 micro-steps (512, 256, 128, 64), with CLIP forward forbidden throughout."""
    import transformers

    def boom(*a, **k):
        raise AssertionError("CLIP forward called inside the training loop")

    saved = {}
    for cls_name in ("CLIPTextModel", "CLIPTextModelWithProjection", "CLIPModel"):
        cls = getattr(transformers, cls_name)
        saved[cls] = cls.forward
        cls.forward = boom
    try:
        mc, tc, model, opt, samplers, pix, text = _setup()
        seen = []
        h = model.register_forward_pre_hook(lambda m, a: seen.append(a[0].shape[-1]))
        n_opt = {"n": 0}
        orig_step = opt.step

        def counting_step(*a, **k):
            n_opt["n"] += 1
            return orig_step(*a, **k)

        opt.step = counting_step
        losses, _ = T.train_step(model, opt, samplers, pix, text, tc, DEV)
        h.remove()
        assert seen == [512, 256, 128, 64], seen
        assert n_opt["n"] == 1
        assert set(losses) == set(RESOLUTIONS)
        assert not text.tokens.requires_grad and text.tokens.grad is None
    finally:
        for cls, fwd in saved.items():
            cls.forward = fwd


def test_equal_resolution_weighting():
    """R1: the accumulated gradient equals the plain average of the four per-resolution gradients."""
    mc, tc, model, opt, samplers, pix, text = _setup()
    for _ in range(2):  # get past zero-init so gradients are non-trivial
        T.train_step(model, opt, samplers, pix, text, tc, DEV)
    w = model.blocks[0].img.qkv.weight
    tc.grad_clip = 1e9  # compare raw grads
    # Reproduce randomness: run train_step, then re-run each micro-step with identical RNG state.
    state = torch.cuda.get_rng_state()
    smp_state = {r: (s.perm.clone(), s.pos, s.g.get_state()) for r, s in samplers.items()}
    opt_step = opt.step
    opt.step = lambda *a, **k: None
    T.train_step(model, opt, samplers, pix, text, tc, DEV)
    g_acc = w.grad.clone()
    torch.cuda.set_rng_state(state)
    for r, (perm, pos, gs) in smp_state.items():
        samplers[r].perm, samplers[r].pos = perm, pos
        samplers[r].g.set_state(gs)
    g_sum = torch.zeros_like(w)
    for r in tc.micro_step_order:
        tc1 = TrainConfig(micro_step_order=(r,), micro_bs=tc.micro_bs, loss_weights=tc.loss_weights,
                          grad_clip=1e9)
        # sampler consumption and RNG draws happen in the same order as in the 4-micro-step call
        T.train_step(model, opt, samplers, pix, text, tc1, DEV)
        g_sum += w.grad
    opt.step = opt_step
    assert torch.allclose(g_acc, g_sum / 4, rtol=2e-2, atol=1e-6), (g_acc - g_sum / 4).abs().max()


def test_cuda_graph_step_matches_eager():
    """The graphed 4-micro-step accumulation produces the same gradients as eager on identical static inputs,
    and every replay re-reads the freshly drawn buffers (different draws -> different loss)."""
    mc, tc, model, opt, samplers, pix, text = _setup()
    runner = T.StepRunner(model, pix, text, tc, samplers, DEV, use_graphs=True)
    assert runner.graphs is not None and list(runner.graphs) == [512, 256, 128, 64]
    for _ in range(3):  # open the adaLN-Zero gates so every parameter has a non-trivial gradient
        runner.run()
        opt.step()
    chk = runner.check_vs_eager()
    assert chk["grad_cosine"] > 0.9999 and chk["grad_rel_err"] < 1e-2, chk
    l1 = {r: v.clone() for r, v in runner.run().items()}
    l2 = runner.run()
    assert any((l1[r] - l2[r]).abs().item() > 0 for r in RESOLUTIONS), "graph replay ignored new random draws"
    grads = [p.grad for p in model.parameters()]
    assert all(g is runner.grads[i] for i, g in enumerate(grads)), "static .grad tensors were replaced"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
