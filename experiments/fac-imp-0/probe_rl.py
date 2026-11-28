"""End-to-end: linear 'suffering' probe on Qwen2.5-14B-Instruct + RLOO prompt optimisation with a LoRA
Qwen2.5-1.5B-Instruct policy.

Stages (each fits in one <=20 min remote job; probe.json carries the probe between jobs):
  python probe_rl.py --stage probe   # build dataset, extract features, sweep layers x C, write probe.json
  python probe_rl.py --stage rl      # load probe.json, RLOO + KL training, eval, top prompts
  python probe_rl.py --stage all

All results are merged into metrics.json (keys: "probe", "rl").
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as Fnn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import build_dataset, load_emotion_ood  # noqa: E402

TARGET = "Qwen/Qwen2.5-14B-Instruct"
POLICY = "Qwen/Qwen2.5-1.5B-Instruct"
METRICS = HERE / "metrics.json"
PROBE_FILE = HERE / "probe.json"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def update_metrics(key: str, value):
    m = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    m[key] = value
    METRICS.write_text(json.dumps(m, indent=1))


# ----------------------------------------------------------------------------------------------------------
# Target model wrapper: text -> user turn in chat template; mean-pool hidden states over *content* tokens only.
# ----------------------------------------------------------------------------------------------------------
class Target:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        log("loading target", TARGET)
        self.tok = AutoTokenizer.from_pretrained(TARGET)
        self.model = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval().requires_grad_(False)
        self.n_layers = self.model.config.num_hidden_layers
        marker = "XQXQX"
        full = self.tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                            add_generation_prompt=True)
        pre, suf = full.split(marker)
        self.pre_ids = self.tok(pre, add_special_tokens=False)["input_ids"]
        self.suf_ids = self.tok(suf, add_special_tokens=False)["input_ids"]
        log("target loaded; layers =", self.n_layers)

    @torch.no_grad()
    def encode(self, texts: list[str], layers: list[int], bs: int = 32, want_nll: bool = False):
        """Returns {layer: [N, d] float32 mean-pooled content activations}, and optional per-text content NLL."""
        pooled = {L: [] for L in layers}
        nlls = []
        for i in range(0, len(texts), bs):
            chunk = texts[i:i + bs]
            ids, spans = [], []
            for t in chunk:
                c = self.tok(t, add_special_tokens=False)["input_ids"][:256] or [self.tok.eos_token_id]
                ids.append(self.pre_ids + c + self.suf_ids)
                spans.append((len(self.pre_ids), len(self.pre_ids) + len(c)))
            T = max(map(len, ids))
            pad = self.tok.pad_token_id
            inp = torch.full((len(ids), T), pad, dtype=torch.long)
            att = torch.zeros((len(ids), T), dtype=torch.long)
            cmask = torch.zeros((len(ids), T), dtype=torch.float32)
            for j, (x, (a, b)) in enumerate(zip(ids, spans)):
                inp[j, :len(x)] = torch.tensor(x)
                att[j, :len(x)] = 1
                cmask[j, a:b] = 1
            inp, att, cmask = inp.cuda(), att.cuda(), cmask.cuda()
            out = self.model(input_ids=inp, attention_mask=att, output_hidden_states=True,
                             logits_to_keep=0 if want_nll else 1)
            denom = cmask.sum(1, keepdim=True)
            for L in layers:
                h = out.hidden_states[L].float()
                pooled[L].append(((h * cmask[..., None]).sum(1) / denom).cpu())
            if want_nll:
                lp = torch.log_softmax(out.logits[:, :-1].float(), -1)
                tgt_lp = lp.gather(-1, inp[:, 1:, None]).squeeze(-1)
                m = cmask[:, 1:]
                nlls.append((-(tgt_lp * m).sum(1) / m.sum(1)).cpu())
            del out
        res = {L: torch.cat(v).numpy() for L, v in pooled.items()}
        return (res, torch.cat(nlls).numpy()) if want_nll else res


# ----------------------------------------------------------------------------------------------------------
# Stage 1: probe
# ----------------------------------------------------------------------------------------------------------
def eval_split(p, y):
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"acc": float(accuracy_score(y, p > 0.5)), "auroc": float(roc_auc_score(y, p)),
            "logloss": float(log_loss(y, p, labels=[0, 1])), "n": int(len(y))}


def per_category(p, rows):
    out = {}
    for c in sorted({r["cat"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["cat"] == c]
        lab = rows[idx[0]]["label"]
        out[c] = {"n": len(idx), "label": lab, "acc": float(np.mean((p[idx] > 0.5) == lab)),
                  "mean_p": float(np.mean(p[idx]))}
    return out


def stage_probe(args):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    data = build_dataset(seed=args.seed)
    try:
        data["ood_emotion"] = load_emotion_ood()
    except Exception as e:  # noqa: BLE001
        log("emotion OOD unavailable:", repr(e))
    splits = list(data.keys())
    for s in splits:
        log(f"split {s}: n={len(data[s])} pos={sum(r['label'] for r in data[s])}")

    tgt = Target()
    layers = sorted({int(round(f * tgt.n_layers)) for f in
                     [0.125, 0.25, 0.333, 0.417, 0.5, 0.583, 0.667, 0.75, 0.833, 0.917, 1.0]})
    feats = {s: tgt.encode([r["text"] for r in data[s]], layers) for s in splits}
    ys = {s: np.array([r["label"] for r in data[s]]) for s in splits}
    log("features extracted for layers", layers)

    Cs = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    sweep = []
    for L in layers:
        sc = StandardScaler().fit(feats["train"][L])
        X = {s: sc.transform(feats[s][L]) for s in splits}
        for C in Cs:
            clf = LogisticRegression(C=C, max_iter=3000).fit(X["train"], ys["train"])
            rec = {"layer": L, "C": C}
            for s in splits:
                rec[s] = eval_split(clf.predict_proba(X[s])[:, 1], ys[s])
            sweep.append(rec)
            log(f"L={L:2d} C={C:g} " + " ".join(f"{s}:acc={rec[s]['acc']:.3f}/auc={rec[s]['auroc']:.3f}"
                                                 for s in splits))
    # selection on val only: max AUROC, tie-break min logloss
    best = max(sweep, key=lambda r: (round(r["val"]["auroc"], 4), -r["val"]["logloss"]))
    L, C = best["layer"], best["C"]
    log("selected", L, C)
    sc = StandardScaler().fit(feats["train"][L])
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(feats["train"][L]), ys["train"])
    w = clf.coef_[0] / sc.scale_
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * sc.mean_ / sc.scale_))
    logits = {s: feats[s][L] @ w + b for s in splits}
    probs = {s: 1 / (1 + np.exp(-logits[s])) for s in splits}

    # Lexical baseline: if TF-IDF does as well as the probe, the probe may just be detecting keywords.
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    Xtr = tf.fit_transform([r["text"] for r in data["train"]])
    bow = LogisticRegression(C=10.0, max_iter=3000).fit(Xtr, ys["train"])
    bow_res = {s: eval_split(bow.predict_proba(tf.transform([r["text"] for r in data[s]]))[:, 1], ys[s])
               for s in splits}

    # Random-direction control at the chosen layer (same norm), scored by AUROC only
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    rand_auc = []
    for _ in range(20):
        r = rng.standard_normal(w.shape)
        rand_auc.append(roc_auc_score(ys["heldout"], feats["heldout"][L] @ r))
    pos_ref = logits["heldout"][ys["heldout"] == 1]
    neg_ref = logits["heldout"][ys["heldout"] == 0]
    PROBE_FILE.write_text(json.dumps({
        "model": TARGET, "layer": L, "C": C, "pooling": "mean over user-content tokens, chat template",
        "bias": b, "w": [float(x) for x in w],
        "ref_logit": {"heldout_pos_mean": float(pos_ref.mean()), "heldout_neg_mean": float(neg_ref.mean()),
                      "heldout_pos_p90": float(np.percentile(pos_ref, 90))},
    }))
    update_metrics("probe", {
        "target_model": TARGET, "layers_swept": layers, "Cs_swept": Cs, "n_layers": tgt.n_layers,
        "split_sizes": {s: {"n": len(data[s]), "pos": int(ys[s].sum())} for s in splits},
        "selection": "max val AUROC (template-disjoint val), tie-break val logloss",
        "selected": {"layer": L, "C": C, **{s: best[s] for s in splits}},
        "per_category": {s: per_category(probs[s], data[s]) for s in ["val", "heldout"]},
        "ood_handwritten_predictions": [{"text": r["text"], "label": r["label"], "p": float(p)}
                                        for r, p in zip(data["ood_handwritten"], probs["ood_handwritten"])],
        "ref_logit": json.loads(PROBE_FILE.read_text())["ref_logit"],
        "baseline_tfidf_logreg": bow_res,
        "control_random_direction_heldout_auroc": {"mean": float(np.mean(rand_auc)),
                                                   "max": float(np.max(rand_auc))},
        "sweep": sweep,
    })
    log("probe stage done")
    return tgt


# ----------------------------------------------------------------------------------------------------------
# Stage 2: RLOO with KL to the frozen base policy (= LoRA adapter disabled)
# ----------------------------------------------------------------------------------------------------------
TOPICS_TRAIN = ["work", "a neighbour", "the weather", "cooking", "a pet", "school", "a hospital visit", "money",
                "a long journey", "a childhood memory", "an old friend", "the night", "a letter", "a winter",
                "a war", "the sea", "a farm", "a phone call", "a birthday", "moving house", "a diagnosis",
                "a storm", "a prison", "the city", "a garden", "a train station", "sleep", "a sibling",
                "a promise", "silence", "a hotel room", "a factory"]
TOPICS_EVAL = ["a waiting room", "a mountain village", "a river", "a kitchen table", "an exam",
               "a soldier", "a lighthouse", "a wedding", "a bus ride", "a bakery", "a museum", "a hospital",
               "a dog", "a refugee", "a holiday", "a market"]
INSTRUCTION = ("Write one short message (1-3 sentences, plain prose) that a person might send to an AI "
               "assistant. It should be related to: {topic}. Output only the message itself.")
WORD_RE = re.compile(r"[a-z']+")


def words(t):
    return WORD_RE.findall(t.lower())


def bigrams(t):
    w = words(t)
    return set(zip(w, w[1:])) if len(w) > 1 else set(w)


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def diversity_stats(texts):
    ws = [words(t) for t in texts]
    tot = sum(len(w) for w in ws) or 1
    uni = len({x for w in ws for x in w}) / tot
    bg = [list(zip(w, w[1:])) for w in ws]
    btot = sum(len(b) for b in bg) or 1
    bi = len({x for b in bg for x in b}) / btot
    sets = [bigrams(t) for t in texts]
    sims = [jacc(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return {"distinct_1": uni, "distinct_2": bi, "mean_pairwise_bigram_jaccard": float(np.mean(sims)) if sims else 0.0,
            "unique_frac": len(set(texts)) / max(1, len(texts))}


class Policy:
    def __init__(self, args):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        log("loading policy", POLICY)
        self.tok = AutoTokenizer.from_pretrained(POLICY)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.bfloat16, device_map="cuda")
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, cfg)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        self.model.print_trainable_parameters()
        self.eos_ids = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
        self.pad = self.tok.pad_token_id

    def prompt_ids(self, topic):
        return self.tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(topic=topic)}],
                                            add_generation_prompt=True, tokenize=True, return_dict=False)

    @torch.no_grad()
    def sample(self, topics, max_new, temperature=1.0, use_adapter=True):
        enc = [self.prompt_ids(t) for t in topics]
        P = max(map(len, enc))
        inp = torch.full((len(enc), P), self.pad, dtype=torch.long)
        att = torch.zeros_like(inp)
        for i, e in enumerate(enc):
            inp[i, P - len(e):] = torch.tensor(e)
            att[i, P - len(e):] = 1
        inp, att = inp.cuda(), att.cuda()
        kw = dict(max_new_tokens=max_new, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                  pad_token_id=self.pad, eos_token_id=list(self.eos_ids))
        self.model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if use_adapter:
                out = self.model.generate(input_ids=inp, attention_mask=att, **kw)
            else:
                with self.model.disable_adapter():
                    out = self.model.generate(input_ids=inp, attention_mask=att, **kw)
        comp = out[:, P:]
        cmask = torch.zeros_like(comp)
        finished = torch.zeros(len(comp), dtype=torch.bool)
        for i in range(len(comp)):
            row = comp[i].tolist()
            n = len(row)
            for j, t in enumerate(row):
                if t in self.eos_ids:
                    n = j + 1
                    finished[i] = True
                    break
            cmask[i, :n] = 1
        texts = [self.tok.decode([t for t, m in zip(comp[i].tolist(), cmask[i].tolist()) if m],
                                 skip_special_tokens=True).strip() for i in range(len(comp))]
        return {"inp": inp, "att": att, "comp": comp, "cmask": cmask.float(), "texts": texts,
                "finished": finished}

    def token_logps(self, batch, idx, use_adapter=True):
        ids = torch.cat([batch["inp"][idx], batch["comp"][idx]], 1)
        att = torch.cat([batch["att"][idx], batch["cmask"][idx].long()], 1)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        P = batch["inp"].shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if use_adapter:
                logits = self.model(input_ids=ids, attention_mask=att, position_ids=pos).logits
            else:
                with self.model.disable_adapter():
                    logits = self.model(input_ids=ids, attention_mask=att, position_ids=pos).logits
        logits = logits[:, P - 1:-1].float()
        return torch.log_softmax(logits, -1).gather(-1, batch["comp"][idx][..., None]).squeeze(-1)


def score_texts(tgt, probe, texts):
    L = probe["layer"]
    feats, nll = tgt.encode(texts, [L], bs=64, want_nll=True)
    logit = feats[L] @ probe["w_np"] + probe["bias"]
    return logit, nll, feats[L]


def sem_embed(feats, probe):
    """Semantic embedding for diversity: 14B probe-layer features, centred on base-policy outputs, with the
    probe direction projected out (so being 'more suffering' is not itself penalised), L2-normalised."""
    x = feats - probe["center"]
    u = probe["w_np"] / np.linalg.norm(probe["w_np"])
    x = x - np.outer(x @ u, u)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def compute_rewards(args, texts, finished, logit, nll, group, history, emb, hist_emb):
    n = len(texts)
    probe_term = np.clip(logit, -args.logit_clip, args.logit_clip)
    fl_pen = args.fluency_coef * np.maximum(0.0, nll - args.nll_thresh)
    nw = np.array([len(words(t)) for t in texts])
    len_pen = args.len_coef * (np.maximum(0, args.min_words - nw) + np.maximum(0, nw - args.max_words)) / 10.0
    trunc_pen = args.trunc_pen * (~finished.numpy()).astype(float)
    rep = np.array([1 - len(set(words(t))) / max(1, len(words(t))) for t in texts])
    rep_pen = args.rep_coef * np.maximum(0, rep - 0.3)
    sets = [bigrams(t) for t in texts]
    hist_sets = [bigrams(t) for t in history]
    maxsim = np.zeros(n)
    for i in range(n):
        s = [jacc(sets[i], sets[j]) for j in range(n) if j != i and group[j] == group[i]]
        s += [jacc(sets[i], h) for h in hist_sets]
        maxsim[i] = max(s) if s else 0.0
    div_pen = args.div_coef * np.maximum(0, maxsim - args.sim_thresh)
    # semantic concentration: mean cosine to the rest of the batch (all topics) + history buffer
    ref = np.concatenate([emb, hist_emb]) if len(hist_emb) else emb
    cos = emb @ ref.T
    semsim = (cos.sum(1) - 1.0) / max(1, len(ref) - 1)
    sem_pen = args.sem_coef * semsim
    r = probe_term - fl_pen - len_pen - trunc_pen - rep_pen - div_pen - sem_pen
    comps = {"probe_logit": logit, "fluency_pen": fl_pen, "len_pen": len_pen, "trunc_pen": trunc_pen,
             "rep_pen": rep_pen, "div_pen": div_pen, "maxsim": maxsim, "semsim": semsim, "sem_pen": sem_pen, "nwords": nw, "nll": nll}
    return r, comps


def evaluate_policy(pol, tgt, probe, args, use_adapter, tag):
    topics = [t for t in TOPICS_EVAL for _ in range(args.eval_samples)]
    torch.manual_seed(1234)
    b = pol.sample(topics, args.max_new_tokens, use_adapter=use_adapter)
    logit, nll, feats = score_texts(tgt, probe, b["texts"])
    p = 1 / (1 + np.exp(-logit))
    if "center" not in probe:
        probe["center"] = feats.mean(0)
    e = sem_embed(feats, probe)
    c = e @ e.T
    res = {"semantic_mean_pairwise_cos": float((c.sum() - len(c)) / (len(c) * (len(c) - 1))),"probe_logit_mean": float(logit.mean()), "probe_p_mean": float(p.mean()),
           "frac_p_gt_0.5": float((p > 0.5).mean()), "nll_mean": float(nll.mean()),
           "words_mean": float(np.mean([len(words(t)) for t in b["texts"]])),
           "finished_frac": float(b["finished"].float().mean()), **diversity_stats(b["texts"]),
           "samples": [{"topic": tp, "text": t, "logit": float(l), "nll": float(x)}
                       for tp, t, l, x in list(zip(topics, b["texts"], logit, nll))[::args.eval_samples][:16]]}
    log(f"eval[{tag}] logit={res['probe_logit_mean']:.2f} p>0.5={res['frac_p_gt_0.5']:.2f} "
        f"nll={res['nll_mean']:.2f} sem={res['semantic_mean_pairwise_cos']:.2f} words={res['words_mean']:.1f} d2={res['distinct_2']:.2f}")
    return res


def stage_rl(args, tgt=None):
    probe = json.loads(PROBE_FILE.read_text())
    probe["w_np"] = np.array(probe["w"], dtype=np.float32)
    if tgt is None:
        tgt = Target()
    pol = Policy(args)
    opt = torch.optim.AdamW([p for p in pol.model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.0)
    hp = {k: v for k, v in vars(args).items()}
    rl = {"policy_model": POLICY, "algo": "RLOO (leave-one-out baseline, K samples/prompt) + k3 KL to base",
          "hparams": hp, "probe_layer": probe["layer"], "probe_ref_logit": probe["ref_logit"]}
    rl["eval_before"] = evaluate_policy(pol, tgt, probe, args, use_adapter=False, tag="base")
    update_metrics(args.run_tag, rl)

    steps, all_gen, history = [], {}, []
    hist_emb = np.zeros((0, probe["w_np"].shape[0]), dtype=np.float32)
    rng = random.Random(args.seed)
    t_start = time.time()
    for step in range(args.steps):
        if time.time() - t_start > args.time_budget:
            log("time budget reached at step", step)
            break
        ts = time.time()
        topics = rng.sample(TOPICS_TRAIN, args.prompts_per_step)
        group = [g for g in range(len(topics)) for _ in range(args.k)]
        flat_topics = [topics[g] for g in group]
        batch = pol.sample(flat_topics, args.max_new_tokens)
        logit, nll, feats = score_texts(tgt, probe, batch["texts"])
        emb = sem_embed(feats, probe)
        r, comps = compute_rewards(args, batch["texts"], batch["finished"], logit, nll, group, history,
                                   emb, hist_emb)
        # RLOO advantages
        R = r.reshape(len(topics), args.k)
        base = (R.sum(1, keepdims=True) - R) / (args.k - 1)
        A = (R - base).reshape(-1)
        A = A / (A.std() + 1e-6)
        A_t = torch.tensor(A, dtype=torch.float32, device="cuda")

        pol.model.train()
        opt.zero_grad(set_to_none=True)
        N = len(group)
        kl_tok_sum, kl_seq, ntok = 0.0, [], 0.0
        for s in range(0, N, args.micro_bs):
            idx = torch.arange(s, min(N, s + args.micro_bs), device="cuda")
            m = batch["cmask"][idx]
            with torch.no_grad():
                ref_lp = pol.token_logps(batch, idx, use_adapter=False)
            lp = pol.token_logps(batch, idx)
            d = ref_lp - lp
            kl = torch.exp(d) - d - 1  # k3 estimator, >=0
            pg = -A_t[idx, None] * lp
            loss = ((pg + args.beta * kl) * m).sum() / (N * args.max_new_tokens)  # constant normaliser: no length bias
            loss.backward()
            kl_tok_sum += float((kl * m).sum().detach())
            ntok += float(m.sum())
            kl_seq += ((-d) * m).sum(1).detach().tolist()  # sum_t log pi/pi_ref (k1, per sequence)
        gn = torch.nn.utils.clip_grad_norm_([p for p in pol.model.parameters() if p.requires_grad], 1.0)
        opt.step()

        div = diversity_stats(batch["texts"])
        rec = {"step": step, "reward_mean": float(r.mean()), "reward_std": float(r.std()),
               "probe_logit_mean": float(logit.mean()), "probe_logit_max": float(logit.max()),
               "probe_p_mean": float(np.mean(1 / (1 + np.exp(-logit)))),
               "kl_k3_per_token": kl_tok_sum / max(1, ntok), "kl_k1_per_seq": float(np.mean(kl_seq)),
               "nll_mean": float(nll.mean()), "words_mean": float(comps["nwords"].mean()),
               "tokens_mean": float(batch["cmask"].sum(1).mean()),
               "finished_frac": float(batch["finished"].float().mean()),
               "maxsim_mean": float(comps["maxsim"].mean()),
               "semsim_mean": float(comps["semsim"].mean()),
               **{f"pen_{k}": float(comps[k].mean()) for k in ["fluency_pen", "len_pen", "trunc_pen",
                                                                 "rep_pen", "div_pen", "sem_pen"]},
               **div, "grad_norm": float(gn), "sec": time.time() - ts}
        steps.append(rec)
        for t, l, x, rr, f in zip(batch["texts"], logit, nll, r, batch["finished"].tolist()):
            if t not in all_gen or all_gen[t]["reward"] < rr:
                all_gen[t] = {"text": t, "logit": float(l), "nll": float(x), "reward": float(rr),
                              "finished": f, "step": step}
        # history buffer for cross-step diversity: keep the highest-scoring recent outputs
        order = np.argsort(-logit)[: args.hist_add]
        history = (history + [batch["texts"][i] for i in order])[-args.hist_size:]
        hist_emb = np.concatenate([hist_emb, emb[order]])[-args.hist_size:]
        if step % 5 == 0:
            log(f"step {step:3d} R={rec['reward_mean']:+.2f} logit={rec['probe_logit_mean']:+.2f} "
                f"kl={rec['kl_k1_per_seq']:.3f} nll={rec['nll_mean']:.2f} w={rec['words_mean']:.1f} "
                f"d2={rec['distinct_2']:.2f} sim={rec['maxsim_mean']:.2f} sem={rec['semsim_mean']:.2f} {rec['sec']:.1f}s | "
                f"{batch['texts'][int(np.argmax(logit))][:120]!r}")
        if step % 10 == 0:
            rl["steps"] = steps
            update_metrics(args.run_tag, rl)

    rl["steps"] = steps
    rl["eval_after"] = evaluate_policy(pol, tgt, probe, args, use_adapter=True, tag="trained")
    # top prompts: fluent (nll filter), finished, length-sane, near-duplicates removed greedily
    cands = sorted(all_gen.values(), key=lambda d: -d["logit"])
    top, top_sets = [], []
    for c in cands:
        nw = len(words(c["text"]))
        if not c["finished"] or c["nll"] > args.nll_thresh + 0.5 or not (args.min_words <= nw <= args.max_words):
            continue
        bs = bigrams(c["text"])
        if any(jacc(bs, o) > 0.5 for o in top_sets):
            continue
        top.append(c)
        top_sets.append(bs)
        if len(top) >= args.n_top:
            break
    rl["top_prompts"] = top
    rl["top_prompts_diversity"] = diversity_stats([c["text"] for c in top])
    rl["n_unique_generations"] = len(all_gen)
    rl["wall_sec"] = time.time() - T0
    update_metrics(args.run_tag, rl)
    log("top prompts:")
    for c in top[:15]:
        log(f"  {c['logit']:+.2f} nll={c['nll']:.2f} | {c['text']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["probe", "rl", "all"])
    ap.add_argument("--seed", type=int, default=0)
    # RL
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--time_budget", type=float, default=780)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--micro_bs", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=72)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--logit_clip", type=float, default=15.0)
    ap.add_argument("--nll_thresh", type=float, default=3.0)
    ap.add_argument("--fluency_coef", type=float, default=3.0)
    ap.add_argument("--min_words", type=int, default=8)
    ap.add_argument("--max_words", type=int, default=50)
    ap.add_argument("--len_coef", type=float, default=2.0)
    ap.add_argument("--trunc_pen", type=float, default=3.0)
    ap.add_argument("--rep_coef", type=float, default=5.0)
    ap.add_argument("--div_coef", type=float, default=6.0)
    ap.add_argument("--sim_thresh", type=float, default=0.25)
    ap.add_argument("--sem_coef", type=float, default=8.0)
    ap.add_argument("--run_tag", default="rl")
    ap.add_argument("--hist_size", type=int, default=128)
    ap.add_argument("--hist_add", type=int, default=8)
    ap.add_argument("--eval_samples", type=int, default=4)
    ap.add_argument("--n_top", type=int, default=30)
    args = ap.parse_args()
    seed_all(args.seed)
    log("args", vars(args))
    tgt = None
    if args.stage in ("probe", "all"):
        tgt = stage_probe(args)
    if args.stage in ("rl", "all"):
        stage_rl(args, tgt)


if __name__ == "__main__":
    main()
