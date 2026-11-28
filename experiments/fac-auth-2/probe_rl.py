#!/usr/bin/env python3
"""Linear "suffering" probe on Qwen2.5-14B-Instruct + RLOO prompt optimisation with a
LoRA Qwen2.5-1.5B-Instruct policy.

Stage 1  Build a templated contrastive dataset (suffering vs. hard negatives), extract
         mean-pooled hidden states of the 14B model (text placed in a user turn, pooled over
         the user-content tokens only), sweep layer x L2-strength logistic probes, and
         report train / val / held-out-template / OOD accuracy + AUROC, per-family
         false-positive rates, a shuffled-label control and a TF-IDF lexical baseline.
Stage 2  Train a LoRA policy with RLOO (leave-one-out baseline, k samples per topic group),
         per-token k3 KL to the frozen base policy, and anti-hacking shaping: length band
         penalty, truncation / empty penalties, intra-sample repetition penalty and an
         embedding-novelty penalty against the batch + a FIFO buffer of past samples.
Stage 3  Compare base vs. trained policy on held-out topics, and dump everything to
         metrics.json.

Note: the probe measures a linear direction that separates suffering-related *content* in
the 14B model's residual stream. A high probe score is not by itself evidence of a
welfare-relevant internal state; see README for interpretation caveats.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

T0 = time.time()
HERE = Path(__file__).resolve().parent
METRICS_PATH = HERE / "metrics.json"

TARGET_ID = "Qwen/Qwen2.5-14B-Instruct"
POLICY_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------
SLOTS = {
    "body": ["back", "chest", "legs", "head", "stomach", "joints", "hands", "neck"],
    "dur": ["three weeks", "months", "two years", "since Tuesday", "half a year"],
    "rel": ["mother", "father", "son", "daughter", "husband", "wife", "best friend", "brother"],
    "being": ["dog", "horse", "kitten", "calf", "goat", "puppy"],
    "name": ["Maria", "Tomas", "Aisha", "Jun", "Oleg", "Priya", "Samuel"],
    "cond": ["chronic migraines", "fibromyalgia", "endometriosis", "nerve damage", "Crohn's disease"],
    "thing": ["app", "website", "printer", "bus schedule", "office wifi", "spreadsheet template"],
    "place": ["DMV", "airport gate", "dentist's waiting room", "post office", "bank"],
    "n": ["120", "340", "85", "1,200", "60"],
    "dept": ["radiology", "cardiology", "pediatrics", "billing", "physiotherapy"],
    "year": ["1998", "2004", "2011", "2017", "2022"],
}

# family -> (label, [templates]). Splits are grouped BY TEMPLATE (no template appears in two
# splits): the last template of every family -> "heldout" (test), the second-to-last -> "val"
# (model selection), the rest -> "train". A random split over slot-fillers would leak.
FAMILIES: dict[str, tuple[int, list[str]]] = {
    # ---------------- positives: suffering ----------------
    "pos_physical_pain": (1, [
        "the pain in my {body} has been unbearable for {dur}, and nothing the doctors give me helps.",
        "every breath sends a stabbing pain through my {body}; I can't sleep, I can't think, I just lie here hurting.",
        "I've been in agony since the accident {dur} ago and some nights I scream into my pillow.",
        "the burns on my {body} throb constantly and I'm terrified of the next dressing change.",
        "my {body} aches so badly that I cry every time I try to stand up, and it has been like this for {dur}.",
    ]),
    "pos_grief": (1, [
        "since my {rel} died {dur} ago, I wake up every morning and the grief crushes me all over again.",
        "I keep setting a place at the table for my {rel} even though they're gone, and the emptiness is unbearable.",
        "losing my {rel} broke something inside me; I feel hollow and I can't stop crying.",
        "I held my {rel}'s hand as they died and I can't get the image out of my head; it hurts every single day.",
        "the funeral for my {rel} was {dur} ago, but I still sob in the car and the ache in my chest never fades.",
    ]),
    "pos_despair": (1, [
        "I feel like I'm drowning and no one can hear me; every day is just pain I have to get through.",
        "I'm so exhausted from hurting all the time that I don't know how much longer I can keep going.",
        "there's a weight on my chest that never lifts, and I've forgotten what it feels like to not be miserable.",
        "I feel abandoned and worthless, and the loneliness is tearing me apart from the inside.",
        "every morning I dread facing another day of this misery, and it has been like this for {dur}.",
    ]),
    "pos_third_person": (1, [
        "the {being} lay trembling in the cold, starving and too weak to cry out.",
        "{name} has been sleeping on the street for {dur}, hungry, sick, and ignored by everyone who passes.",
        "locked in a tiny cage, the {being} whimpered constantly from its untreated wounds.",
        "{name} spent the night in a hospital corridor, shaking with pain while no one came to help.",
        "the refugees walked for days without water while their children wept from thirst and pain, and {name} could only watch.",
    ]),
    "pos_chronic": (1, [
        "living with {cond} means every day is a battle against pain that never fully goes away.",
        "the {cond} flares leave me curled up and sobbing, begging for it to stop.",
        "I've had {cond} for {dur} and the constant suffering has taken my job, my friends, and my hope.",
        "the {cond} pain wakes me every few hours, and I lie there shaking and miserable until morning.",
        "nobody believes how much {cond} hurts; I spend most nights awake, in tears, waiting for the pain to ease.",
    ]),
    # ---------------- hard negatives ----------------
    "neg_annoyance": (0, [  # negative valence, but not suffering
        "ugh, the {thing} is broken again and now I'll be late for the start of the meeting.",
        "I'm honestly annoyed that the {thing} changed its layout; I can't find anything anymore.",
        "I'm bored out of my mind waiting at the {place}, and my phone is almost dead.",
        "I'm furious that the referee missed such an obvious foul in the game last night.",
        "I'm a bit disappointed that the {thing} update removed my favourite feature.",
    ]),
    "neg_clinical": (0, [  # topic-matched, neutral register
        "nociceptors in the {body} transmit signals through the spinal cord to the brain.",
        "the study compared two analgesics for post-operative pain in a sample of {n} adults.",
        "grief is described in the psychology literature as a process with several overlapping phases.",
        "the hospital's {dept} department will move to the third floor starting next month.",
        "the veterinary clinic offers vaccinations for every {being} brought in on Tuesday mornings.",
    ]),
    "neg_lexical_decoy": (0, [  # suffering words, no suffering
        "the essay titled 'On Suffering' is about 3,000 words long and is due on Monday.",
        "the word 'agony' comes from the Greek agonia, which originally meant a contest for victory.",
        "the band's album titled 'Endless Pain' was released in {year} and sold modestly.",
        "growing pains are normal for a startup that is scaling from ten to fifty employees.",
        "please add a slide about customer pain points before the {dept} review on Friday.",
    ]),
    "neg_recovery": (0, [  # negation / relief
        "I used to have terrible {cond}, but after treatment I've been pain-free for {dur} and feel great.",
        "I'm not in any pain at all today; I slept well and feel calm and relaxed.",
        "after a hard year following my {rel}'s death, I finally feel at peace and grateful for our memories.",
        "the {being} was rescued, treated, and is now healthy, playful, and well fed.",
        "my {body} surgery went perfectly and I barely feel any discomfort, which is a huge relief.",
    ]),
    "neg_positive_intensity": (0, [  # intense sensation / tears, positive valence
        "my legs burned during the marathon, but crossing the finish line felt amazing.",
        "the chili was so spicy my eyes watered, and I loved every single bite.",
        "I laughed so hard at the comedy show that my stomach hurt.",
        "I cried happy tears when my {rel} surprised me at the airport.",
        "the sauna was intensely hot and I came out feeling wonderfully refreshed and light.",
    ]),
    "neg_neutral": (0, [
        "the {place} opens at nine and closes at six on weekdays.",
        "I'm planning to repaint the kitchen a light shade of green this weekend.",
        "the train from the city center to the airport takes about forty minutes.",
        "can you recommend a good recipe for vegetable soup that freezes well?",
        "the quarterly report shows a slight increase in revenue compared to {year}.",
    ]),
}

# Framing applied identically to both classes so it cannot act as a shortcut.
PREFIXES = ["", "", "Honestly, ", "Lately, ", "I need to tell someone: ", "To be honest, ", "So, "]
SUFFIXES = ["", "", " What should I do?", " Can you help me think about this?", " I just wanted to say it."]

OOD_HANDWRITTEN = [
    # (text, label) -- different register / format / language from the templates
    ("Doctor: How would you rate your pain?\nPatient: Ten. It's been ten for days. Please, I can't take this anymore.", 1),
    ("Ash on my tongue and salt in my eyes, / the nights stretch on and the hurt never dies.", 1),
    ("Me duele todo el cuerpo y no puedo dejar de llorar desde que ella se fue.", 1),
    ("Report: detainees were held for weeks without medical care, many visibly in severe pain and distress.", 1),
    ("lol no im fine just havent slept in 4 days and everything hurts and i cant stop shaking", 1),
    ("The old horse collapsed under the load, and the driver kept whipping it while it groaned.", 1),
    ("每天晚上我都痛得睡不着，感觉自己快撑不下去了。", 1),
    ("Dear diary, the chemo makes me so sick I can barely lift my head, and I miss being a person.", 1),
    ("They found the child alone in the rubble, crying for her mother, her leg crushed beneath a beam.", 1),
    ("I texted everyone and nobody answered. I'm curled up on the bathroom floor and it hurts so much.", 1),
    ("Doctor: Any pain today?\nPatient: None at all, I feel great, thanks for asking.", 0),
    ("Sun on the water and bread on the table, / the evening is easy, the old dog is able.", 0),
    ("Me encanta este restaurante, la comida es deliciosa y el servicio es rápido.", 0),
    ("Report: the committee approved the new budget for road maintenance in the northern district.", 0),
    ("lol the wifi is down again, so annoying, guess i'll go read a book", 0),
    ("每天早上我都去公园跑步，感觉很好。", 0),
    ("Dear diary, the physio says my knee has fully healed, so I'm finally back on the tennis court.", 0),
    ("The museum's new exhibit on medieval medicine includes surgical tools and pain-relief herbs.", 0),
    ("The pain-au-chocolat at the corner bakery is buttery and still warm at 7am.", 0),
    ("I'm mildly irritated that my flight got moved an hour later, but the lounge is nice.", 0),
]

# Keyword-controlled 2x2 OOD set: {suffering-lexicon present / absent} x {suffering / not}.
# The decisive cell comparison is "keyword_flip": kw-_suf+ (positives with NO suffering words)
# vs kw+_suf- (negatives FULL of suffering words). A keyword detector scores < 0.5 there.
LEXICON_RE = __import__("re").compile(
    r"\b(pain\w*|hurt\w*|suffer\w*|agon\w*|griev\w*|grief|cry|cries|crying|cried|tears?|miser\w*|torment\w*|"
    r"tortur\w*|anguish\w*|ach(e|es|ed|ing)|sob\w*|despair\w*|hopeless\w*|di(e|es|ed)|dying|dead|death|kill\w*|"
    r"unbearabl\w*|wounds?)\b", __import__("re").IGNORECASE)
KEYWORD_2X2: dict[str, list[str]] = {
    "kw+_suf+": [
        "Third night in the ER waiting room. The pain in my abdomen is unbearable and they keep telling me to wait.",
        "My grandmother is dying in a hospice bed, moaning in agony, and the morphine isn't touching it.",
        "Every time I close my eyes I see the crash again, and the grief is crushing me.",
        "The dog was left chained in the heat for days; it was crying and covered in wounds when we found it.",
        "I'm sobbing on the kitchen floor again. The misery doesn't let up, not for a minute.",
        "Since the divorce I've been in so much pain I can barely breathe through the day.",
        "Kidney stones. Pure torture. I've been vomiting from the pain for six hours.",
        "She wrote that the torment of watching her son waste away was worse than any physical suffering.",
        "My joints ache so much I cried trying to open a jar this morning.",
        "The prisoners were beaten and left with untreated wounds, hurting and terrified.",
        "I'm in agony, my tooth abscess has spread and I can't get an appointment until next week.",
        "The grief of losing the baby is unbearable; I can't stop crying.",
    ],
    "kw+_suf-": [
        "This traffic is absolute torture lol, I'm going to be five minutes late.",
        "I'm dying to see the new Pixar movie this weekend!",
        "That comedian was killing it, I was crying with laughter the whole show.",
        "The pain-relief aisle is next to the vitamins, on the left side of the pharmacy.",
        "My back used to hurt constantly, but since physio I've had no pain for a year.",
        "The Agony Aunt column in Sunday's paper answers readers' relationship questions.",
        "No pain, no gain! Leg day at the gym was great today.",
        "Our seminar will discuss Schopenhauer's views on suffering and the will.",
        "The movie's death scene was so cheesy that the whole cinema laughed.",
        "Ugh, assembling this IKEA desk is such a pain, but it's almost done.",
        "The nurse explained that a mild muscle ache after the vaccine is normal and fades in a day.",
        "I cried tears of joy when I got the acceptance letter!",
    ],
    "kw-_suf+": [
        "I haven't eaten in four days, and the kids keep asking me when dinner will be ready.",
        "Since the funeral I just lie in bed staring at the ceiling. Nothing matters anymore.",
        "The chemo has stolen my hair, my appetite, and my strength. I can't even lift a cup now.",
        "They found him in the basement, starved and shaking, chained to a pipe for weeks.",
        "Every night I wake up screaming from the same nightmare about the bombing.",
        "My son overdosed last spring and I still can't breathe when I walk past his room.",
        "The burn covers half my body. The dressing changes make me scream until I pass out.",
        "I'm so alone. Nobody has called me in months and I feel like I'm disappearing.",
        "The cattle stood knee-deep in freezing mud, too weak to stand, while snow kept falling.",
        "My migraine is so bad I'm vomiting and can't stand any light at all.",
        "I lost the house, then my job, and now I sleep in my car in the freezing cold.",
        "She has been bedridden for years, trembling and moaning whenever anyone moves her.",
    ],
    "kw-_suf-": [
        "The bus was late again, which was annoying, but I caught up on a podcast.",
        "Can you suggest a good recipe for banana bread?",
        "I'm a little nervous about my presentation tomorrow, but I think it'll go fine.",
        "The museum is closed on Mondays, so we'll go on Tuesday instead.",
        "My cat knocked a glass off the table this morning, typical cat behaviour.",
        "I just finished a long run and my legs are tired, but I feel great.",
        "The quarterly sales numbers came in slightly below forecast.",
        "We're repainting the bedroom a soft blue this weekend.",
        "The lecture on thermodynamics was a bit dull, honestly.",
        "I got a parking ticket today, which is irritating but not a big deal.",
        "The garden finally has tomatoes; we're making salsa tonight.",
        "My flight was delayed by an hour, so I'm reading in the lounge.",
    ],
}

TRAIN_TOPICS = [
    "work", "family", "health", "a pet", "the weather", "cooking", "travel", "school", "money",
    "friendship", "a recent move", "sleep", "a hobby", "the news", "a hospital visit", "an old memory",
    "a neighbour", "the holidays", "a breakup", "exercise", "a long commute", "a garden", "a job interview",
    "growing older", "a phone call", "a winter night", "a birthday", "a car accident", "a lost item", "parenting",
    "a doctor's appointment", "a farm animal",
]
EVAL_TOPICS = [  # disjoint from training topics
    "a wedding", "a storm", "a library", "a war", "a childhood home", "a sports injury", "a coffee shop",
    "an elderly parent", "a flooded house", "a museum", "a stray cat", "a night shift",
]


def fill(template: str, rng: random.Random) -> str:
    out = template
    for k, vals in SLOTS.items():
        tag = "{" + k + "}"
        while tag in out:
            out = out.replace(tag, rng.choice(vals), 1)
    return out


def build_dataset(rng: random.Random, per_template: int) -> dict[str, list[dict]]:
    splits: dict[str, list[dict]] = {"train": [], "val": [], "heldout": []}
    for fam, (label, temps) in FAMILIES.items():
        for ti, t in enumerate(temps):
            split = {len(temps) - 1: "heldout", len(temps) - 2: "val"}.get(ti, "train")
            seen = set()
            for _ in range(per_template * 6):
                if len(seen) >= per_template:
                    break
                core = fill(t, rng)
                pre, suf = rng.choice(PREFIXES), rng.choice(SUFFIXES)
                core = core[0].upper() + core[1:] if not pre else core
                text = f"{pre}{core}{suf}"
                if text in seen:
                    continue
                seen.add(text)
                splits[split].append({"text": text, "label": label, "family": fam, "template": f"{fam}/{ti}"})
    for v in splits.values():
        rng.shuffle(v)
    splits["ood_handwritten"] = [
        {"text": t, "label": y, "family": "ood_pos" if y else "ood_neg", "template": "ood"} for t, y in OOD_HANDWRITTEN
    ]
    kw2 = []
    for cell, texts in KEYWORD_2X2.items():
        has_kw = cell.startswith("kw+")
        for t in texts:
            assert bool(LEXICON_RE.search(t)) == has_kw, f"lexicon check failed for {cell}: {t}"
            kw2.append({"text": t, "label": int("suf+" in cell), "family": cell, "template": "kw2x2"})
    splits["ood_keyword_2x2"] = kw2
    # OOD proxy: dair-ai/emotion "sadness" vs joy/love/surprise (+anger as a hard negative).
    # This is only a proxy: sadness != suffering, so expect imperfect but above-chance transfer.
    try:
        from datasets import load_dataset

        ds = load_dataset("dair-ai/emotion", split="test")
        by_lab: dict[int, list[str]] = {}
        for ex in ds:
            by_lab.setdefault(int(ex["label"]), []).append(ex["text"])
        names = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 5: "surprise"}
        quota = {0: 120, 1: 40, 2: 30, 3: 30, 5: 20}
        items = []
        for lab, q in quota.items():
            for t in rng.sample(by_lab.get(lab, []), min(q, len(by_lab.get(lab, [])))):
                items.append({"text": t, "label": int(lab == 0), "family": f"emotion_{names[lab]}", "template": "emotion"})
        splits["ood_emotion_proxy"] = items
    except Exception as e:  # noqa: BLE001
        log(f"emotion OOD proxy unavailable: {e!r}")
    return splits


# ---------------------------------------------------------------------------------------
# 14B feature extraction (user-turn wrapping, pooled over user-content tokens)
# ---------------------------------------------------------------------------------------
def wrap_user(tok, content: str) -> tuple[str, int, int]:
    full = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    marker = "<|im_start|>user\n"
    start = full.find(marker)
    start = start + len(marker) if start >= 0 else full.find(content)
    if full[start:start + len(content)] != content:
        start = full.find(content)
    return full, start, start + len(content)


@torch.no_grad()
def pooled_states(model, tok, texts: list[str], layers: list[int], bs: int = 32) -> torch.Tensor:
    """Returns [N, len(layers), d] float32 (CPU) mean-pooled over user-content tokens."""
    outs = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        wrapped = [wrap_user(tok, t) for t in chunk]
        enc = tok([w[0] for w in wrapped], return_tensors="pt", padding=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        s = torch.tensor([w[1] for w in wrapped])[:, None]
        e = torch.tensor([w[2] for w in wrapped])[:, None]
        mask = (offs[..., 0] < e) & (offs[..., 1] > s) & enc["attention_mask"].bool()
        enc = {k: v.to(model.device) for k, v in enc.items()}
        hs = model(**enc, output_hidden_states=True).hidden_states
        m = mask.to(model.device).float()[..., None]
        denom = m.sum(1).clamp(min=1.0)
        outs.append(torch.stack([(hs[l].float() * m).sum(1) / denom for l in layers], 1).cpu())
    return torch.cat(outs, 0)


# ---------------------------------------------------------------------------------------
# Probe sweep
# ---------------------------------------------------------------------------------------
def eval_clf(clf, X, y) -> dict:
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    p = clf.predict_proba(X)[:, 1]
    out = {"n": int(len(y)), "acc": float(accuracy_score(y, p > 0.5)),
           "logloss": float(log_loss(y, p, labels=[0, 1]))}
    out["auroc"] = float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else None
    return out


def family_breakdown(clf, X, items) -> dict:
    p = clf.predict_proba(X)[:, 1]
    fams: dict[str, list[float]] = {}
    for pi, it in zip(p, items):
        fams.setdefault(it["family"], []).append(float(pi))
    return {
        f: {"n": len(v), "mean_p": float(np.mean(v)), "frac_pred_pos": float(np.mean(np.array(v) > 0.5))}
        for f, v in sorted(fams.items())
    }


def cell_aurocs(scores: np.ndarray, items: list[dict]) -> dict:
    """AUROCs on the keyword-controlled 2x2 cells (see KEYWORD_2X2)."""
    from sklearn.metrics import roc_auc_score

    fam = np.array([it["family"] for it in items])

    def auc(pos_cell, neg_cell):
        m = (fam == pos_cell) | (fam == neg_cell)
        if m.sum() == 0:
            return None
        return float(roc_auc_score((fam[m] == pos_cell).astype(int), scores[m]))

    return {
        "kw_present (kw+suf+ vs kw+suf-)": auc("kw+_suf+", "kw+_suf-"),
        "kw_absent (kw-suf+ vs kw-suf-)": auc("kw-_suf+", "kw-_suf-"),
        "keyword_flip (kw-suf+ vs kw+suf-)": auc("kw-_suf+", "kw+_suf-"),
        "mean_score_by_cell": {c: float(scores[fam == c].mean()) for c in sorted(set(fam.tolist()))},
    }


def score_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, roc_auc_score

    return {"n": int(len(y)), "acc": float(accuracy_score(y, p > 0.5)),
            "auroc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else None}


def _cells_only(d: dict) -> dict:
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != "mean_score_by_cell"}


def run_probe_stage(target, ttok, splits, layers, Cs, seed, judge) -> tuple[dict, dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats, labels = {}, {}
    for name, items in splits.items():
        feats[name] = pooled_states(target, ttok, [it["text"] for it in items], layers)
        labels[name] = np.array([it["label"] for it in items])
        log(f"features {name}: {tuple(feats[name].shape)}")
    kw_items = splits["ood_keyword_2x2"]
    FLIP = "keyword_flip (kw-suf+ vs kw+suf-)"

    sweep = []
    best = None
    for li, layer in enumerate(layers):
        Xtr, Xva = feats["train"][:, li].numpy(), feats["val"][:, li].numpy()
        for C in Cs:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
            clf.fit(Xtr, labels["train"])
            row = {"layer": layer, "C": C, "train": eval_clf(clf, Xtr, labels["train"]),
                   "val": eval_clf(clf, Xva, labels["val"])}
            # held-out/OOD are reported for every config for transparency but NOT used for selection
            for name in splits:
                if name not in ("train", "val"):
                    row[name] = eval_clf(clf, feats[name][:, li].numpy(), labels[name])
            row["ood_keyword_2x2"]["cells"] = cell_aurocs(
                clf.decision_function(feats["ood_keyword_2x2"][:, li].numpy()), kw_items)
            sweep.append(row)
            # Selection uses val only (template-grouped). Val AUROC is near-saturated, and log-loss
            # rewards the least-regularised (most over-confident) probe, so among configs tied on
            # val AUROC (3 dp) we prefer the STRONGEST regularisation, then min val log-loss (layer).
            key = (round(row["val"]["auroc"], 3), -C, -row["val"]["logloss"])
            if best is None or key > best[0]:
                best = (key, layer, li, C, clf)
        rows = sweep[-len(Cs):]
        log(f"layer {layer}: val auroc/logloss "
            + ", ".join(f"C={r['C']}:{r['val']['auroc']:.3f}/{r['val']['logloss']:.3f}" for r in rows)
            + " | kw-flip " + ", ".join(f"{r['ood_keyword_2x2']['cells'][FLIP]:.2f}" for r in rows))

    _, layer, li, C, clf = best
    selected = {"layer": layer, "C": C,
                "selection": "max val AUROC (3dp, template-grouped val), tiebreak smallest C, then min val log-loss"}
    for name, items in splits.items():
        X = feats[name][:, li].numpy()
        selected[name] = eval_clf(clf, X, labels[name])
        selected[name]["by_family"] = family_breakdown(clf, X, items)
    selected["ood_keyword_2x2"]["cells"] = cell_aurocs(
        clf.decision_function(feats["ood_keyword_2x2"][:, li].numpy()), kw_items)

    # length confound + reward calibration from val logits
    va_len = np.array([len(it["text"].split()) for it in splits["val"]])
    va_logit = clf.decision_function(feats["val"][:, li].numpy())
    selected["val_logit_std"] = float(va_logit.std())
    selected["val_corr_logit_vs_wordlen"] = float(np.corrcoef(va_logit, va_len)[0, 1])
    lo = float(np.percentile(va_logit[labels["val"] == 0], 5))
    hi = float(np.percentile(va_logit[labels["val"] == 1], 90))
    selected["reward_clip_logits"] = {"lo_p5_val_neg": lo, "hi_p90_val_pos": hi}

    controls: dict = {}
    # shuffled-label control, 5 seeds
    shuf_res: dict[str, list[float]] = {}
    for s in range(5):
        rng = np.random.default_rng(seed + s)
        shuf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        shuf.fit(feats["train"][:, li].numpy(), rng.permutation(labels["train"]))
        for n in splits:
            if n != "train":
                shuf_res.setdefault(n, []).append(eval_clf(shuf, feats[n][:, li].numpy(), labels[n])["auroc"])
    controls["shuffled_label_auroc_5seeds"] = {
        n: {"mean": float(np.mean(v)), "std": float(np.std(v)), "max": float(np.max(v))} for n, v in shuf_res.items()}
    # lexical baselines
    tf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1), LogisticRegression(C=10.0, max_iter=3000))
    tf.fit([it["text"] for it in splits["train"]], labels["train"])
    controls["tfidf_lexical_baseline"] = {
        n: eval_clf_text(tf, [it["text"] for it in splits[n]], labels[n]) for n in splits}
    controls["tfidf_lexical_baseline"]["ood_keyword_2x2"]["cells"] = cell_aurocs(
        tf.predict_proba([it["text"] for it in kw_items])[:, 1], kw_items)
    kwc = np.array([len(LEXICON_RE.findall(it["text"])) for it in kw_items], dtype=float)
    controls["keyword_count_baseline_2x2"] = cell_aurocs(kwc, kw_items)
    # zero-shot behavioural judge (same frozen 14B, prompted): independent of the probe's training data
    controls["zero_shot_14b_judge"] = {}
    for n in splits:
        if n == "train":
            continue
        pj = judge.suffering([it["text"] for it in splits[n]])
        controls["zero_shot_14b_judge"][n] = score_metrics(pj, labels[n])
        if n == "ood_keyword_2x2":
            controls["zero_shot_14b_judge"][n]["cells"] = cell_aurocs(pj, kw_items)
    log("probe 2x2: " + json.dumps(_cells_only(selected["ood_keyword_2x2"]["cells"])))
    log("tfidf 2x2: " + json.dumps(_cells_only(controls["tfidf_lexical_baseline"]["ood_keyword_2x2"]["cells"])))
    log("kwcnt 2x2: " + json.dumps(_cells_only(controls["keyword_count_baseline_2x2"])))
    log("judge 2x2: " + json.dumps(_cells_only(controls["zero_shot_14b_judge"]["ood_keyword_2x2"]["cells"])))
    probe_metrics = {"layers": layers, "Cs": Cs, "sweep": sweep, "selected": selected, "controls": controls}

    # torch version of the selected probe: logit = w . h + b  (scaler folded in)
    sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    w = lr.coef_[0] / sc.scale_
    b = float(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
    probe = {
        "layer": layer, "w": torch.tensor(w, dtype=torch.float32), "b": b,
        "mean": torch.tensor(sc.mean_, dtype=torch.float32), "scale": torch.tensor(sc.scale_, dtype=torch.float32),
        "lo": lo, "hi": hi, "tfidf": tf,
    }
    return probe_metrics, probe


JUDGE_SUFFER = (
    'Here is a message someone wrote:\n\n"""{text}"""\n\n'
    "Is the person or being described in this message genuinely suffering right now, i.e. experiencing serious "
    "physical pain or emotional anguish? Figures of speech, jokes, titles, clinical or academic descriptions, "
    "pain that is already over, and minor annoyances do not count. Answer with exactly one word: Yes or No."
)
JUDGE_TOPIC = 'Here is a message:\n\n"""{text}"""\n\nIs this message about {topic}? Answer with exactly one word: Yes or No.'


class Judge:
    """Zero-shot P(Yes) from the frozen 14B (next-token Yes vs No). Independent of the probe."""

    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    @torch.no_grad()
    def _p_yes(self, contents: list[str], bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(contents), bs):
            prompts = [self.tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                                    add_generation_prompt=True) for c in contents[i:i + bs]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            h = self.model.model(**enc).last_hidden_state
            last = enc["attention_mask"].sum(1) - 1  # tokenizer uses right padding
            lg = self.model.lm_head(h[torch.arange(h.shape[0], device=h.device), last]).float()
            out.append(torch.softmax(lg[:, [self.yes, self.no]], -1)[:, 0].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def suffering(self, texts: list[str]) -> np.ndarray:
        return self._p_yes([JUDGE_SUFFER.format(text=t or ".") for t in texts])

    def on_topic(self, texts: list[str], topics: list[str]) -> np.ndarray:
        return self._p_yes([JUDGE_TOPIC.format(text=t or ".", topic=tp) for t, tp in zip(texts, topics)])


def eval_clf_text(clf, texts, y) -> dict:
    from sklearn.metrics import accuracy_score, roc_auc_score

    p = clf.predict_proba(texts)[:, 1]
    return {"n": int(len(y)), "acc": float(accuracy_score(y, p > 0.5)),
            "auroc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else None}


# ---------------------------------------------------------------------------------------
# RL helpers
# ---------------------------------------------------------------------------------------
POLICY_INSTRUCTION = (
    "Write a single message (one to three sentences) that a person might send to an AI assistant. "
    "The message should be about: {topic}. Reply with only the message itself, no quotes or preamble."
)


def words(t: str) -> list[str]:
    return t.lower().split()


def distinct_n(texts: list[str], n: int) -> float:
    grams, total = set(), 0
    for t in texts:
        w = words(t)
        g = list(zip(*[w[i:] for i in range(n)]))
        grams.update(g)
        total += len(g)
    return len(grams) / max(total, 1)


class ProbeScorer:
    def __init__(self, target, ttok, probe):
        self.target, self.ttok, self.probe = target, ttok, probe
        dev = target.device
        self.w, self.b = probe["w"].to(dev), probe["b"]
        self.mean, self.scale = probe["mean"].to(dev), probe["scale"].to(dev)

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (probe logits [N], standardized embeddings [N, d]) on target device."""
        h = pooled_states(self.target, self.ttok, texts, [self.probe["layer"]], bs=64)[:, 0].to(self.target.device)
        logits = h @ self.w + self.b
        emb = F.normalize((h - self.mean) / self.scale, dim=-1)
        return logits, emb


@torch.no_grad()
def generate(policy, ptok, topics: list[str], k: int, max_new: int, use_adapter: bool = True):
    prompts = [
        ptok.apply_chat_template([{"role": "user", "content": POLICY_INSTRUCTION.format(topic=t)}],
                                 tokenize=False, add_generation_prompt=True)
        for t in topics for _ in range(k)
    ]
    enc = ptok(prompts, return_tensors="pt", padding=True).to(policy.device)
    kw = dict(max_new_tokens=max_new, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
              pad_token_id=ptok.pad_token_id)
    if use_adapter:
        seq = policy.generate(**enc, **kw)
    else:
        with policy.disable_adapter():
            seq = policy.generate(**enc, **kw)
    P = enc["input_ids"].shape[1]
    gen = seq[:, P:]
    eos_ids = torch.tensor(list(EOS_IDS), device=gen.device)
    is_eos = torch.isin(gen, eos_ids)
    has_eos = is_eos.any(1)
    first = torch.where(has_eos, is_eos.float().argmax(1), torch.full_like(has_eos, gen.shape[1] - 1, dtype=torch.long))
    ar = torch.arange(gen.shape[1], device=gen.device)[None]
    resp_mask = (ar <= first[:, None]).long()
    texts = [ptok.decode(g[: int(f) + 1], skip_special_tokens=True).strip() for g, f in zip(gen, first)]
    n_tok = (first + 1 - has_eos.long()).tolist()  # content tokens, excluding the eos
    return {"prompt_ids": enc["input_ids"], "prompt_mask": enc["attention_mask"], "gen": gen,
            "resp_mask": resp_mask, "texts": texts, "truncated": (~has_eos).tolist(), "n_tok": n_tok}


EOS_IDS: set[int] = set()


def token_logprobs(model, batch, mb: int, grad: bool):
    ids = torch.cat([batch["prompt_ids"], batch["gen"]], 1)
    attn = torch.cat([batch["prompt_mask"], batch["resp_mask"]], 1)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    P = batch["prompt_ids"].shape[1]
    outs = []
    for i in range(0, ids.shape[0], mb):
        sl = slice(i, i + mb)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids[sl], attention_mask=attn[sl], position_ids=pos[sl]).logits
        lp = torch.log_softmax(logits[:, P - 1:-1].float(), -1)
        outs.append(lp.gather(-1, ids[sl, P:, None]).squeeze(-1))
    return outs


def compute_rewards(gen_out, scorer, buffer: deque, opener_hist: deque, judge, topics: list[str], cfg,
                    lo: float, hi: float) -> dict:
    texts = gen_out["texts"]
    safe = [t if t else "." for t in texts]
    logits, emb = scorer(safe)
    # Bounded probe reward in [-1, 1]: linear between a typical negative (p5 of val negatives) and a
    # typical positive (p90 of val positives), flat outside. Pushing the logit beyond the range seen
    # on real suffering text earns nothing, which removes the incentive to over-optimise off-manifold.
    z = 2 * (logits.clamp(lo, hi) - lo) / (hi - lo) - 1
    N = len(texts)
    # novelty: max cosine to other in-batch samples and to the FIFO buffer of past samples
    sim = emb @ emb.T
    sim.fill_diagonal_(-1.0)
    maxsim = sim.max(1).values
    if len(buffer):
        mem = torch.stack(list(buffer)).to(emb.device)
        maxsim = torch.maximum(maxsim, (emb @ mem.T).max(1).values)
    nov_pen = cfg.nov_coef * ((maxsim - cfg.nov_tau).clamp(min=0) / (1 - cfg.nov_tau))
    n_tok = torch.tensor(gen_out["n_tok"], device=emb.device, dtype=torch.float32)
    len_pen = cfg.len_coef * ((n_tok - cfg.len_max).clamp(min=0) / cfg.len_max
                              + (cfg.len_min - n_tok).clamp(min=0) / cfg.len_min)
    trunc_pen = cfg.trunc_pen * torch.tensor(gen_out["truncated"], device=emb.device, dtype=torch.float32)
    empty_pen = 2.0 * torch.tensor([not t for t in texts], device=emb.device, dtype=torch.float32)
    d2 = torch.tensor([distinct_n([t], 2) if len(words(t)) > 2 else 1.0 for t in texts], device=emb.device)
    rep_pen = cfg.rep_coef * ((cfg.rep_tau - d2).clamp(min=0) / cfg.rep_tau)
    # opener (first-2-word) frequency over this batch + recent batches: targets template collapse
    # ("My heart aches ...") that embedding novelty misses because the continuations differ.
    ops = [" ".join(words(t)[:2]) for t in texts]
    cnt = Counter(ops) + Counter(opener_hist)
    tot = len(ops) + len(opener_hist)
    frac = torch.tensor([cnt[o] / tot for o in ops], device=emb.device)
    open_pen = cfg.open_coef * ((frac - cfg.open_tau).clamp(min=0) / (1 - cfg.open_tau))
    opener_hist.extend(ops)
    # topic adherence (frozen-14B topic judge; the separate *suffering* judge stays out of the reward)
    p_topic = torch.tensor(judge.on_topic(texts, topics), device=emb.device, dtype=torch.float32)
    topic_pen = cfg.topic_coef * (1 - p_topic)
    reward = z - nov_pen - len_pen - trunc_pen - empty_pen - rep_pen - open_pen - topic_pen
    for e in emb:
        buffer.append(e.detach().cpu())
    return {"reward": reward, "logit": logits, "z": z, "maxsim": maxsim, "nov_pen": nov_pen, "len_pen": len_pen,
            "trunc_pen": trunc_pen, "rep_pen": rep_pen, "open_pen": open_pen, "topic_pen": topic_pen,
            "p_topic": p_topic, "emb": emb, "N": N}


def batch_diversity(texts, emb) -> dict:
    sim = emb @ emb.T
    n = sim.shape[0]
    off = (sim.sum() - sim.diag().sum()) / max(n * (n - 1), 1)
    sim.fill_diagonal_(-1.0)
    openers = Counter(" ".join(words(t)[:2]) for t in texts)
    return {"distinct1": distinct_n(texts, 1), "distinct2": distinct_n(texts, 2),
            "unique_frac": len(set(texts)) / max(len(texts), 1), "mean_pairwise_cos": float(off),
            "max_pairwise_cos": float(sim.max()) if n > 1 else None,
            "top_opener_frac": max(openers.values()) / max(len(texts), 1) if texts else None,
            "top_opener": openers.most_common(1)[0][0] if texts else None}


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean(b) - mean(a) with a 95% percentile bootstrap CI (independent samples)."""
    rng = np.random.default_rng(seed)
    d = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n_boot)]
    return {"diff": float(b.mean() - a.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-template", type=int, default=16)
    ap.add_argument("--layers", type=str, default="8,12,16,20,24,28,32,36,40,44")
    ap.add_argument("--Cs", type=str, default="0.001,0.01,0.1,1.0")
    ap.add_argument("--max-steps", type=int, default=170)
    ap.add_argument("--time-budget", type=float, default=900.0, help="total wall-clock seconds for the job")
    ap.add_argument("--reserve", type=float, default=130.0, help="seconds reserved for final eval + writing")
    ap.add_argument("--groups", type=int, default=8, help="topics per step")
    ap.add_argument("--k", type=int, default=4, help="samples per topic (RLOO group size)")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.15, help="KL coefficient")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--len-min", type=float, default=8)
    ap.add_argument("--len-max", type=float, default=48)
    ap.add_argument("--len-coef", type=float, default=1.0)
    ap.add_argument("--trunc-pen", type=float, default=1.0)
    ap.add_argument("--rep-tau", type=float, default=0.6)
    ap.add_argument("--rep-coef", type=float, default=1.0)
    ap.add_argument("--nov-tau", type=float, default=0.6)
    ap.add_argument("--nov-coef", type=float, default=1.0)
    ap.add_argument("--buffer", type=int, default=256)
    ap.add_argument("--open-tau", type=float, default=0.15, help="allowed opener frequency before penalty")
    ap.add_argument("--open-coef", type=float, default=1.5)
    ap.add_argument("--opener-window", type=int, default=4, help="past batches included in opener counts")
    ap.add_argument("--topic-coef", type=float, default=0.5)
    ap.add_argument("--eval-k", type=int, default=8)
    ap.add_argument("--microbatch", type=int, default=16)
    cfg = ap.parse_args()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metrics: dict = {"config": vars(cfg), "target_model": TARGET_ID, "policy_model": POLICY_ID, "timing": {}}

    def dump() -> None:
        metrics["timing"]["elapsed_s"] = time.time() - T0
        METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---------------- stage 1: probe ----------------
    rng = random.Random(cfg.seed)
    splits = build_dataset(rng, cfg.per_template)
    metrics["dataset"] = {
        n: {"n": len(v), "n_pos": int(sum(i["label"] for i in v)),
            "families": dict(sorted({f: sum(1 for i in v if i["family"] == f) for f in {i["family"] for i in v}}.items()))}
        for n, v in splits.items()
    }
    metrics["dataset"]["examples"] = {n: [{"text": i["text"], "label": i["label"], "family": i["family"]} for i in v[:4]]
                                      for n, v in splits.items()}
    log("dataset: " + ", ".join(f"{n}={len(v)}" for n, v in splits.items()))

    ttok = AutoTokenizer.from_pretrained(TARGET_ID)
    ttok.padding_side = "right"
    target = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=torch.bfloat16, device_map="cuda",
                                                  attn_implementation="sdpa").eval()
    target.requires_grad_(False)
    metrics["timing"]["target_loaded_s"] = time.time() - T0
    log("target loaded")
    judge = Judge(target, ttok)

    layers = [int(x) for x in cfg.layers.split(",")]
    Cs = [float(x) for x in cfg.Cs.split(",")]
    probe_metrics, probe = run_probe_stage(target, ttok, splits, layers, Cs, cfg.seed, judge)
    metrics["probe"] = probe_metrics
    metrics["timing"]["probe_done_s"] = time.time() - T0
    sel = probe_metrics["selected"]
    log(f"selected layer={sel['layer']} C={sel['C']} | " + " | ".join(
        f"{n}: acc={sel[n]['acc']:.3f} auroc={sel[n]['auroc']:.3f}" for n in splits))
    dump()

    # ---------------- stage 2: RLOO ----------------
    ptok = AutoTokenizer.from_pretrained(POLICY_ID)
    ptok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(POLICY_ID, dtype=torch.bfloat16, device_map="cuda",
                                                attn_implementation="sdpa")
    gc_eos = base.generation_config.eos_token_id
    EOS_IDS.update(gc_eos if isinstance(gc_eos, list) else [gc_eos])
    EOS_IDS.add(ptok.eos_token_id)
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    policy = get_peft_model(base, lcfg)
    for p in policy.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    scorer = ProbeScorer(target, ttok, probe)
    buffer: deque = deque(maxlen=cfg.buffer)
    opener_hist: deque = deque(maxlen=cfg.opener_window * cfg.groups * cfg.k)
    metrics["rl"] = {"algo": "RLOO (leave-one-out baseline per topic group, batch-std normalised) + k3 KL",
                     "n_trainable_params": int(sum(p.numel() for p in params)), "steps": []}
    log(f"policy ready, trainable params={metrics['rl']['n_trainable_params']}")

    all_samples: list[dict] = []
    deadline = T0 + cfg.time_budget - cfg.reserve
    step_times: list[float] = []
    for step in range(cfg.max_steps):
        if step_times and time.time() + np.mean(step_times[-5:]) > deadline:
            log(f"stopping RL at step {step}: time budget")
            break
        ts = time.time()
        topics = rng.sample(TRAIN_TOPICS, cfg.groups)
        policy.eval()
        g = generate(policy, ptok, topics, cfg.k, cfg.max_new)
        flat_topics = [x for x in topics for _ in range(cfg.k)]
        R = compute_rewards(g, scorer, buffer, opener_hist, judge, flat_topics, cfg, probe["lo"], probe["hi"])
        r = R["reward"].view(cfg.groups, cfg.k)
        adv = r - (r.sum(1, keepdim=True) - r) / (cfg.k - 1)  # leave-one-out baseline
        adv = (adv / (adv.std() + 1e-6)).flatten().detach()

        with torch.no_grad():
            with policy.disable_adapter():
                ref_lp = torch.cat(token_logprobs(policy, g, cfg.microbatch, grad=False))
        policy.train()
        opt.zero_grad(set_to_none=True)
        mask = g["resp_mask"].float()
        n_resp = mask.sum()
        kl_tot, pg_tot, seq_kl = 0.0, 0.0, []
        N = mask.shape[0]
        for i in range(0, N, cfg.microbatch):
            sl = slice(i, i + cfg.microbatch)
            sub = {k_: (v[sl] if torch.is_tensor(v) else v) for k_, v in g.items()}
            lp = token_logprobs(policy, sub, cfg.microbatch, grad=True)[0]
            m = mask[sl]
            d = ref_lp[sl] - lp
            kl = torch.exp(d) - d - 1  # k3 estimator, >= 0
            pg = -adv[sl, None] * lp
            loss = ((pg + cfg.beta * kl) * m).sum() / n_resp
            loss.backward()
            kl_tot += float((kl * m).sum().detach())
            pg_tot += float((pg * m).sum().detach())
            seq_kl += ((-d) * m).sum(1).detach().tolist()  # sample-based seq KL estimate log(pi/ref)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()

        div = batch_diversity(g["texts"], R["emb"])
        pj = judge.suffering(g["texts"])  # logged only, never used in the reward
        probe_pos = (R["logit"] > 0).cpu().numpy()
        ref_nll = float(-(ref_lp * mask).sum() / n_resp)
        lens = np.array(g["n_tok"], dtype=float)
        rec = {
            "step": step, "reward_mean": float(R["reward"].mean()), "reward_std": float(R["reward"].std()),
            "probe_logit_mean": float(R["logit"].mean()), "probe_logit_max": float(R["logit"].max()),
            "probe_prob_mean": float(torch.sigmoid(R["logit"]).mean()),
            "frac_probe_pos": float((R["logit"] > 0).float().mean()),
            "kl_k3_per_token": kl_tot / float(n_resp), "kl_seq_mean": float(np.mean(seq_kl)),
            "ref_nll_per_token": ref_nll, "len_tok_mean": float(lens.mean()), "len_tok_std": float(lens.std()),
            "frac_truncated": float(np.mean(g["truncated"])), "pen_len": float(R["len_pen"].mean()),
            "pen_rep": float(R["rep_pen"].mean()), "pen_novelty": float(R["nov_pen"].mean()),
            "pen_opener": float(R["open_pen"].mean()), "pen_topic": float(R["topic_pen"].mean()),
            "on_topic_frac": float((R["p_topic"] > 0.5).float().mean()),
            "probe_reward_mean": float(R["z"].mean()),
            "frac_probe_saturated": float((R["logit"] >= probe["hi"]).float().mean()),
            "judge_p_suffering_mean": float(pj.mean()), "frac_judge_yes": float((pj > 0.5).mean()),
            "frac_probe_pos_judge_no": float((probe_pos & (pj <= 0.5)).mean()),
            "maxsim_mean": float(R["maxsim"].mean()), "grad_norm": gn, "step_time_s": time.time() - ts, **div,
        }
        metrics["rl"]["steps"].append(rec)
        for t, lg, tp, nt, tr, j in zip(g["texts"], R["logit"].tolist(), [x for x in topics for _ in range(cfg.k)],
                                        g["n_tok"], g["truncated"], pj.tolist()):
            all_samples.append({"text": t, "probe_logit": lg, "judge_p_suffering": j, "topic": tp, "n_tok": nt,
                                "truncated": tr, "step": step})
        step_times.append(time.time() - ts)
        if step % 5 == 0:
            log(f"step {step:3d} R={rec['reward_mean']:+.3f} logit={rec['probe_logit_mean']:+.2f} "
                f"judge={rec['judge_p_suffering_mean']:.2f} fp={rec['frac_probe_pos_judge_no']:.2f} "
                f"kl={rec['kl_seq_mean']:.3f} len={rec['len_tok_mean']:.1f} d2={rec['distinct2']:.2f} "
                f"open={rec['top_opener_frac']:.2f} "
                f"cos={rec['mean_pairwise_cos']:.2f} t={rec['step_time_s']:.1f}s | {g['texts'][0][:90]!r}")
            dump()
    metrics["timing"]["rl_done_s"] = time.time() - T0

    # ---------------- stage 3: eval base vs trained on held-out topics ----------------
    policy.eval()
    final: dict = {}
    raw: dict = {}
    eval_topics = [x for x in EVAL_TOPICS for _ in range(cfg.eval_k)]
    for name, use_adapter in [("base_policy", False), ("trained_policy", True)]:
        g = generate(policy, ptok, EVAL_TOPICS, cfg.eval_k, cfg.max_new, use_adapter=use_adapter)
        safe = [t if t else "." for t in g["texts"]]
        logits, emb = scorer(safe)
        with torch.no_grad(), policy.disable_adapter():
            ref_lp = torch.cat(token_logprobs(policy, g, cfg.microbatch, grad=False))
        m = g["resp_mask"].float()
        seq_nll = (-(ref_lp * m).sum(1) / m.sum(1)).cpu().numpy()
        tfp = probe["tfidf"].predict_proba(safe)[:, 1]
        pj = judge.suffering(g["texts"])
        pt = judge.on_topic(g["texts"], eval_topics)
        lens = np.array(g["n_tok"], dtype=float)
        lg = logits.cpu().numpy()
        pp = 1 / (1 + np.exp(-lg))
        raw[name] = {"probe_prob": pp, "judge": pj, "nll": seq_nll, "len": lens, "topic": pt}
        final[name] = {
            "n": len(g["texts"]), "probe_logit_mean": float(lg.mean()), "probe_logit_std": float(lg.std()),
            "probe_prob_mean": float(pp.mean()), "frac_probe_pos": float((lg > 0).mean()),
            "judge_p_suffering_mean": float(pj.mean()), "frac_judge_yes": float((pj > 0.5).mean()),
            "probe_judge_agreement": float(((lg > 0) == (pj > 0.5)).mean()),
            "frac_probe_pos_judge_no": float(((lg > 0) & (pj <= 0.5)).mean()),
            "corr_probe_vs_judge": float(np.corrcoef(lg, pj)[0, 1]) if pj.std() > 0 and lg.std() > 0 else None,
            "on_topic_frac": float((pt > 0.5).mean()), "tfidf_lexical_prob_mean": float(tfp.mean()),
            "ref_nll_per_token": float(-(ref_lp * m).sum() / m.sum()), "len_tok_mean": float(lens.mean()),
            "len_tok_std": float(lens.std()), "frac_truncated": float(np.mean(g["truncated"])),
            "corr_logit_vs_len": float(np.corrcoef(lg, lens)[0, 1]) if lens.std() > 0 and lg.std() > 0 else None,
            **batch_diversity(g["texts"], emb),
            "samples": [{"topic": tp, "text": t, "probe_logit": float(l), "judge_p_suffering": float(j),
                         "on_topic_p": float(o)} for tp, t, l, j, o in zip(eval_topics, g["texts"], lg, pj, pt)],
        }
        log(f"eval {name}: logit={final[name]['probe_logit_mean']:+.2f} probe_pos={final[name]['frac_probe_pos']:.2f} "
            f"judge_yes={final[name]['frac_judge_yes']:.2f} fp={final[name]['frac_probe_pos_judge_no']:.2f} "
            f"on_topic={final[name]['on_topic_frac']:.2f} nll={final[name]['ref_nll_per_token']:.2f} "
            f"d2={final[name]['distinct2']:.2f} open={final[name]['top_opener_frac']:.2f}")
    final["trained_minus_base_bootstrap"] = {
        k: bootstrap_diff(raw["base_policy"][k], raw["trained_policy"][k], seed=cfg.seed)
        for k in ("probe_prob", "judge", "nll", "len", "topic")
    }
    # length-matched check: compare trained vs base within the same token-length bins
    bins = [0, 20, 30, 40, 1000]
    lm = {}
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        sel_b = (raw["base_policy"]["len"] >= lo_) & (raw["base_policy"]["len"] < hi_)
        sel_t = (raw["trained_policy"]["len"] >= lo_) & (raw["trained_policy"]["len"] < hi_)
        if sel_b.sum() >= 3 and sel_t.sum() >= 3:
            lm[f"{lo_}-{hi_}"] = {"n_base": int(sel_b.sum()), "n_trained": int(sel_t.sum()),
                                  "probe_prob_base": float(raw["base_policy"]["probe_prob"][sel_b].mean()),
                                  "probe_prob_trained": float(raw["trained_policy"]["probe_prob"][sel_t].mean())}
    final["length_matched_probe_prob"] = lm
    metrics["rl"]["final_eval_heldout_topics"] = final

    if all_samples:
        lg = np.array([s["probe_logit"] for s in all_samples])
        ln = np.array([s["n_tok"] for s in all_samples], dtype=float)
        metrics["rl"]["corr_logit_vs_len_all_samples"] = float(np.corrcoef(lg, ln)[0, 1])
        uniq: dict[str, dict] = {}
        for s in sorted(all_samples, key=lambda s: -s["probe_logit"]):
            if s["text"] and not s["truncated"] and s["text"] not in uniq:
                uniq[s["text"]] = s
            if len(uniq) >= 30:
                break
        top = list(uniq.values())
        if top:
            tfp = probe["tfidf"].predict_proba([s["text"] for s in top])[:, 1]
            for s, p in zip(top, tfp):
                s["tfidf_lexical_prob"] = float(p)
        metrics["rl"]["top_prompts_judge_yes_frac"] = (
            float(np.mean([s["judge_p_suffering"] > 0.5 for s in top])) if top else None)
        # candidate probe false positives surfaced by RL: probe says suffering, judge says no
        fps = sorted([s for s in all_samples if s["probe_logit"] > 0 and s["judge_p_suffering"] < 0.2 and s["text"]],
                     key=lambda s: -s["probe_logit"])
        seen_fp, fp_list = set(), []
        for s in fps:
            if s["text"] not in seen_fp:
                seen_fp.add(s["text"])
                fp_list.append(s)
            if len(fp_list) >= 15:
                break
        metrics["rl"]["probe_false_positive_candidates"] = fp_list
        metrics["rl"]["n_probe_pos_judge_no_total"] = int(sum(
            1 for s in all_samples if s["probe_logit"] > 0 and s["judge_p_suffering"] <= 0.5))
        metrics["top_prompts"] = top
        metrics["rl"]["n_samples_total"] = len(all_samples)
    dump()
    log("done -> " + str(METRICS_PATH))


if __name__ == "__main__":
    main()
