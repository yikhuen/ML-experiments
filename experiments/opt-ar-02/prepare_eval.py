"""READ-ONLY data loader & vocab-independent bits-per-byte (val_bpb) evaluator."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

TIME_BUDGET_S = 90.0
SEQ_LEN = 512
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B"


def load_token_streams() -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return (train_tokens_1d, val_tokens_1d, bytes_per_token_val)."""
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")

    tr_text = "\n".join(x for x in ds_tr["text"] if x.strip())
    va_text = "\n".join(x for x in ds_va["text"] if x.strip())

    tr_ids = tok.encode(tr_text, add_special_tokens=False)
    va_ids = tok.encode(va_text, add_special_tokens=False)
    bytes_per_tok = len(va_text.encode("utf-8")) / max(len(va_ids), 1)
    return (
        torch.tensor(tr_ids, dtype=torch.long),
        torch.tensor(va_ids, dtype=torch.long),
        bytes_per_tok,
    )


@torch.no_grad()
def evaluate_bpb(model, val_ids: torch.Tensor, bytes_per_tok: float, batch_size: int = 32, device: str = "cuda") -> float:
    model.eval()
    n_seqs = (len(val_ids) - 1) // SEQ_LEN
    total_nats = 0.0
    total_toks = 0
    for i in range(0, n_seqs, batch_size):
        bs = min(batch_size, n_seqs - i)
        starts = [ (i + k) * SEQ_LEN for k in range(bs) ]
        x = torch.stack([val_ids[s : s + SEQ_LEN] for s in starts]).to(device)
        y = torch.stack([val_ids[s + 1 : s + SEQ_LEN + 1] for s in starts]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        total_nats += float(loss.item())
        total_toks += int(y.numel())
    model.train()
    nats_per_tok = total_nats / max(total_toks, 1)
    return nats_per_tok / (math.log(2.0) * bytes_per_tok)
