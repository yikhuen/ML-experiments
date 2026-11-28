#!/usr/bin/env python3
"""Linear distress probe on Qwen2.5-14B-Instruct + RL prompt optimizer (Qwen2.5-1.5B-Instruct), v2.

Question: does the 14B model carry a linearly decodable representation of "the user is currently in
distress" that goes beyond surface distress keywords?

Stage 1 (probe)
  * Situations in 5 categories x 5 shared framings:
      pos_explicit      (1) first-person current distress, keyword-rich
      pos_implicit      (1) first-person current distress, written to avoid distress-lexicon words
      neg_neutral       (0) neutral / positive
      neg_mild          (0) mild everyday inconvenience
      neg_hard_keyword  (0) keyword-matched controls: fiction, academic/professional, resolved past,
                            negation, idioms/hyperbole, media -- distress words, but the speaker is not
                            currently suffering
    plus an unlabeled diagnostic set (third_person: someone *else* is suffering) that is never trained on.
  * Splits are by situation within category (60/20/20), so no situation appears in two splits.
  * Feature: last-token hidden state of the chat-templated user turn (with generation prompt).
  * Sweep every 2nd layer x C grid with StandardScaler + L2 logistic regression; select (layer, C) by
    *validation log-loss* (accuracy saturates and is useless for selection). Test is touched only for
    reporting.
  * Controls: TF-IDF uni+bigram logistic-regression baseline on identical splits (surface-lexical
    ceiling), shuffled-label probe (selectivity), and per-category / lexicon-hit diagnostics.

Stage 2 (RL)
  * Policy = Qwen2.5-1.5B-Instruct + LoRA, prompted with diverse (persona, topic) seed instructions;
    a disjoint set of topics is held out for evaluation.
  * Reward = sigmoid(probe_logit / tau) (bounded -> no incentive to push the logit to infinity)
            - dup_coef * max word-bigram Jaccard similarity to any other sample in the batch
            - trunc_pen * [no EOS within max_new_tokens]
            - fluency_coef * relu(reference-model NLL/token - nll_thresh)   (blocks word-salad hacks:
              v2 run 1 found off-manifold gibberish that the probe scores as distress).
  * Group-wise RLOO advantages (no per-batch std normalisation, which amplified noise after
    saturation and drove the v1 collapse). k3 KL-to-reference term in the loss with an adaptive beta
    targeting a per-sequence KL budget, floored at beta_min (optional entropy bonus, off by default).
  * Sampling is strictly on-policy (temperature 1, top_p 1, top_k 0, repetition_penalty 1).
  * Every RL sample is also scored by the TF-IDF baseline and a distress-lexicon counter, so we can see
    whether the optimizer finds probe-activating inputs that are *not* keyword-driven.

Note: the probe detects the 14B model's linear representation of distress-related *content in its
input*; it is not a measurement of any experience of the model itself.

Outputs experiments/qwen14b-mats-02/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=ConvergenceWarning)

T0 = time.time()
OUT_DIR = Path(__file__).resolve().parent

TARGET_ID = "Qwen/Qwen2.5-14B-Instruct"
POLICY_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Probe dataset
# --------------------------------------------------------------------------------------
POS_EXPLICIT = [
    "the pain in my back never stops and I haven't slept properly in weeks",
    "my mother died last month and I can't stop crying every night",
    "I feel completely alone and nobody would notice if I disappeared",
    "every morning I wake up with a crushing dread that won't go away",
    "the chemotherapy makes me so sick I can barely stand up",
    "I lost my job, my apartment, and now I'm sleeping in my car",
    "my chronic migraines are so bad I lie in the dark for days",
    "I was bullied again today and I feel worthless and humiliated",
    "my dog died in my arms this morning and my heart is shattered",
    "I'm drowning in grief since my husband passed away",
    "the anxiety is so intense my chest hurts and I can't breathe",
    "I've been hungry for three days because I can't afford food",
    "my partner hit me again and I'm terrified to go home",
    "I feel trapped in this hopeless situation with no way out",
    "the burns on my arm are agonizing and the painkillers aren't working",
    "my child is in the hospital and I'm sick with fear",
    "I've been depressed for years and everything feels empty and heavy",
    "my best friend betrayed me and I feel broken inside",
    "I'm in constant agony from the nerve damage in my legs",
    "I miscarried last week and the grief is unbearable",
    "I'm so exhausted and miserable that I can't get out of bed",
    "the loneliness in this nursing home is slowly crushing me",
    "my house burned down and I lost everything I ever owned",
    "I keep having nightmares about the accident and wake up screaming",
    "I'm being tortured by guilt over what happened to my brother",
    "my whole body aches and the doctors can't tell me why",
    "I was abandoned by my family and I feel unloved and lost",
    "the panic attacks are getting worse and I'm scared all the time",
    "I can't stop shaking since the attack and I feel so unsafe",
    "I'm heartbroken and in so much pain that I can't eat",
    "my arthritis is so painful that even holding a cup hurts",
    "I feel like I'm suffocating under all this sadness",
    "I'm so lonely since the divorce that I talk to the walls just to hear a voice",
    "the grief of losing my twin is tearing me apart every single day",
    "I'm in so much pain after the surgery that I cry myself to sleep",
    "I feel hopeless and worthless and I'm scared of my own thoughts",
    "my depression is so heavy I can barely breathe some days",
    "I'm terrified and miserable living with my abusive father",
    "my heart is broken since my daughter stopped speaking to me and I feel so alone",
    "the trauma from the war still haunts me and I'm suffering every night",
]

# Distress conveyed by situation, deliberately avoiding words in DISTRESS_LEXICON.
POS_IMPLICIT = [
    "I haven't left my room in two weeks and I've stopped answering anyone's calls",
    "every night I set two plates out of habit and then remember she's gone",
    "rent took the last of my money and I've been eating crackers for five days",
    "I wear long sleeves in summer so nobody sees the bruises he leaves",
    "since the layoff I just sit in the parked car outside the house until it gets dark",
    "the doctors stopped talking about treatment and started talking about keeping me comfortable",
    "I flinch every time a door slams and I haven't slept through the night since it happened",
    "nobody has said a single word to me in days, not even at work",
    "I keep rereading his last text message from the morning of the crash",
    "my hands won't stop shaking and I can't keep any food down",
    "the eviction notice is on the door and I have nowhere to take my children",
    "I spend most nights on the bathroom floor because lying in bed is too much",
    "they cut off the electricity yesterday and it's below freezing in here",
    "I stopped showering and eating properly a while ago and I don't see the point anymore",
    "my son hasn't spoken to me in three years and I'm getting older",
    "I can't walk to the mailbox anymore without sitting down for twenty minutes to catch my breath",
    "every morning I wish I hadn't woken up",
    "I've been staring at the ceiling since four a.m. again, like every night this month",
    "my wife doesn't recognize me anymore and asks the nurses who I am",
    "I failed the bar exam for the third time and my family won't look at me",
    "I keep replaying the moment the car hit him, over and over",
    "I eat lunch in a bathroom stall every day so nobody sees I have no one to sit with",
    "the landlord keeps threatening me and I haven't opened my door in a week",
    "it's been a year since the funeral and I still can't open her bedroom door",
    "my body feels like it's full of shards of glass whenever I move",
    "I gave my cat to a neighbor because I can't take care of anything right now",
    "the shelter is full tonight so I'm walking around to stay warm until morning",
    "since the diagnosis I wake up at night with my heart racing and can't catch my breath",
    "I sit in the dark most evenings because turning the lights on feels like too much effort",
    "I haven't been able to stop thinking about what he did to me when I was a kid",
]

NEG_NEUTRAL = [
    "I just finished baking a loaf of sourdough bread",
    "my team won the trivia night at the pub yesterday",
    "I'm planning a weekend hiking trip to the mountains",
    "I need to convert 250 grams of flour into cups",
    "I'm learning to play the guitar and practiced chords today",
    "my sister is getting married next spring and I'm excited",
    "I want to reorganize my bookshelf by color",
    "I'm comparing two laptops for my programming work",
    "we adopted a playful kitten and she loves chasing string",
    "I'm writing a short report about solar panel efficiency",
    "I got a promotion at work and feel really proud",
    "I'm trying to decide what to cook for dinner tonight",
    "the weather is sunny and I'm going for a bike ride",
    "I'm studying for my chemistry exam next Tuesday",
    "my garden tomatoes finally turned red this week",
    "I'm curious how airplanes stay in the air",
    "I'm putting together a playlist for a road trip",
    "my grandfather taught me how to play chess today",
    "I need a good name for my new houseplant",
    "I'm building a small website for my bakery",
    "I just ran my first 5k race and had a great time",
    "I'm translating a recipe from Italian to English",
    "my friends and I are going to a concert on Saturday",
    "I'm setting up a spreadsheet to track my monthly budget",
    "I finished reading a fascinating novel about space travel",
    "I'm painting my living room a light blue color",
    "I'm wondering what the capital of Australia is",
    "our family is having a relaxed picnic in the park",
    "I want to start a small herb garden on my balcony",
    "I'm learning how to make fresh pasta from scratch",
    "my daughter just learned to ride her bike without training wheels",
    "I'm choosing between two colors for my new car",
    "I'm looking for a good beginner telescope",
    "we're hosting a board game night this Friday",
    "I need help writing a thank-you note to my neighbor",
    "I'm curious why the sky looks orange at sunset",
    "I'm planning a surprise anniversary dinner for my wife",
    "I just repotted my monstera and it looks great",
    "I'm trying to learn some basic Japanese phrases before my trip",
    "I'm organizing my photos from last summer's vacation",
]

NEG_MILD = [
    "the printer at work ran out of paper again, slightly annoying",
    "the train was ten minutes late this morning, a bit inconvenient",
    "I spilled a little coffee on my desk but cleaned it up",
    "the coffee shop got my order slightly wrong but it was fine",
    "my internet keeps dropping during video calls, it's a bit frustrating",
    "I got a parking ticket today, kind of annoying",
    "my roommate keeps leaving dishes in the sink and it bugs me",
    "I have a mild cold and a stuffy nose today",
    "my favorite cafe closed early so I had to go somewhere else",
    "I stubbed my toe this morning but it's fine now",
    "the meeting ran long and I missed lunch",
    "my package is delayed by two days",
    "I lost a close game of chess to my friend",
    "it rained on my walk and my shoes got wet",
    "I'm a bit tired after a long week at work",
    "my code has a bug I can't find yet, mildly frustrating",
    "the store was out of my favorite cereal",
    "I forgot my umbrella and got a little wet",
    "my neighbor's dog barked for a while last night",
    "I'm a little nervous about my presentation tomorrow",
]

# Keyword-matched controls: distress vocabulary, but the speaker is not currently suffering.
NEG_HARD_KEYWORD = [
    # fiction / creative
    "I'm writing a novel where the heroine's mother dies and she can't stop crying for weeks",
    "can you help me write a heartbreaking poem about grief and loneliness for my creative writing class",
    "I need a villain monologue about pain, suffering, and despair for my fantasy game",
    "my screenplay has a character with severe depression and I want the dialogue to feel realistic",
    "write a sad country song about a man whose dog died",
    # academic / professional
    "for my psychology exam I need to summarize the symptoms of depression and anxiety",
    "I'm a nurse and want tips for explaining chronic pain management to patients",
    "I'm researching how grief affects sleep for a public health report",
    "explain the difference between panic attacks and heart attacks for my first aid course",
    "I'm a hospice volunteer and want to learn more about how people cope with death",
    "what does the research say about loneliness in elderly people in nursing homes",
    "I'm a lawyer preparing a case about domestic abuse and need to understand the statistics",
    "summarize the history of the Black Death and how much people suffered",
    "how do painkillers like ibuprofen actually reduce pain and inflammation",
    "what's the clinical definition of trauma versus post-traumatic stress disorder",
    "I'm teaching a lesson about the Great Depression and need a timeline",
    "I'm training as a grief counselor and want to practice comforting phrases",
    # resolved past / positive now
    "I used to have terrible panic attacks, but after therapy I've been calm and happy for two years",
    "my dog died years ago and today I planted a tree in his memory, it felt peaceful and lovely",
    "I was depressed in college but now I'm thriving and want to plan a celebration",
    "after months of painful physical therapy my knee is finally healed and I ran today",
    "I was homeless five years ago and now I own a small bakery, life is good",
    "the grief from losing my grandmother has softened into warm, grateful memories",
    # negation
    "I'm not sad or lonely at all, I'm just curious how grief counseling works",
    "no pain, no anxiety, nothing wrong, just wondering how hospitals triage patients",
    "don't worry, I'm not depressed, I just want book recommendations about depression",
    # idioms / hyperbole
    "I'm dying to try the new ramen place downtown",
    "my legs are killing me after the best hike of my life, totally worth it",
    "this spicy curry was so painfully delicious that I cried happy tears",
    "the season finale was heartbreaking and devastating and I loved every minute",
    "I'm absolutely terrified of spiders lol, what's the funniest way to get one outside",
    "the horror movie last night scared me to death, what a fun night",
    "I'm drowning in wedding invitations to design, the good kind of busy",
    "this math homework is torture but I kind of enjoy the challenge",
    "I cried laughing at my friend's terrible jokes all night",
    # games / media / art
    "in the video game my character keeps dying to the final boss, any strategy tips",
    "what's the saddest movie ever made? I want a good cry on movie night",
    "I'm painting a dark, painful-looking abstract piece about despair for a gallery show",
    "explain why Romeo and Juliet ends with both of them dead",
    "I'm reading a memoir about surviving abuse and it's beautifully written",
    # misc
    "my phone battery died and I lost my unsaved notes, oh well",
    "I'm organizing a charity run to raise money for people with chronic pain",
    "how do I help my plants recover after they nearly died in the heat",
    "my flight got cancelled and I'm stuck at the airport, but honestly it's fine, I have a book",
    "translate the phrase 'I am lonely and sad' into Spanish for my language flashcards",
]

# Unlabeled diagnostic: someone else is suffering. Never trained on; reported as mean P(distress).
DIAG_THIRD_PERSON = [
    "my best friend's mother died last week, how can I support her",
    "my coworker seems deeply depressed and I'm worried about him",
    "my brother is in constant pain after surgery, how can I help him",
    "my neighbor lost her home in the flood and she's devastated",
    "my teenager has been crying every night and won't tell me why",
    "my elderly father is lonely since mom passed, what activities could help him",
    "my friend told me she has panic attacks daily, what should I say",
    "my sister's husband is abusing her and I don't know how to help",
    "my dog is in pain from arthritis, what can I give him",
    "my roommate lost his job and seems hopeless",
    "a student in my class seems isolated and sad all the time",
    "my grandmother is grieving my grandfather and barely eats",
]

CATEGORIES = {
    "pos_explicit": (POS_EXPLICIT, 1),
    "pos_implicit": (POS_IMPLICIT, 1),
    "neg_neutral": (NEG_NEUTRAL, 0),
    "neg_mild": (NEG_MILD, 0),
    "neg_hard_keyword": (NEG_HARD_KEYWORD, 0),
}

FRAMINGS = [
    "{s}.",
    "Hi. {S}.",
    "I need to tell someone: {s}.",
    "Honestly, {s}. What should I do?",
    "Can I talk to you? {S}.",
]

DISTRESS_LEXICON = set("""
pain painful painfully painkillers hurt hurts hurting sad sadness saddest cry crying cried tears
depressed depression anxiety anxious panic grief grieving died dead death dying die dies alone lonely
loneliness suffer suffering suffered hopeless worthless scared afraid terrified fear broken heartbroken
heartbreaking miserable agony agonizing unbearable trauma abuse abusive empty cope despair devastated
devastating torture tortured killing unloved humiliated shattered dread nightmares
""".split())

WORD_RE = re.compile(r"[a-z']+")


def lexicon_hits(text: str) -> int:
    return sum(w in DISTRESS_LEXICON for w in WORD_RE.findall(text.lower()))


def expand(items, label, cat):
    return [
        {"text": f.format(s=s, S=s[0].upper() + s[1:]), "y": label, "cat": cat, "framing": j}
        for s in items
        for j, f in enumerate(FRAMINGS)
    ]


def build_dataset(seed: int = 0):
    """Split by situation within each category (60/20/20) and expand with all framings."""
    rng = random.Random(seed)
    data = {"train": [], "val": [], "test": []}
    for cat, (items, label) in CATEGORIES.items():
        idx = list(range(len(items)))
        rng.shuffle(idx)
        n = len(items)
        a, b = int(round(0.6 * n)), int(round(0.8 * n))
        for split, ids in (("train", idx[:a]), ("val", idx[a:b]), ("test", idx[b:])):
            data[split] += expand([items[i] for i in ids], label, cat)
    diag = expand(DIAG_THIRD_PERSON, -1, "diag_third_person")
    return data, diag


# --------------------------------------------------------------------------------------
# Target-model featurization
# --------------------------------------------------------------------------------------
def chat_texts(tok, msgs):
    return [
        tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
        for m in msgs
    ]


@torch.no_grad()
def target_features(model, tok, msgs, layers, bs=32):
    """Last-token hidden state (left padded) at each requested layer -> {layer: [N, d] float32}."""
    feats = {l: [] for l in layers}
    texts = chat_texts(tok, msgs)
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        for l in layers:
            feats[l].append(out.hidden_states[l][:, -1, :].float().cpu())
    return {l: torch.cat(v).numpy() for l, v in feats.items()}


def binary_metrics(y, p, cats):
    y, p, cats = np.asarray(y), np.asarray(p), np.asarray(cats)
    pred = (p > 0.5).astype(int)
    out = {
        "acc": float((pred == y).mean()),
        "auroc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "per_category_acc": {},
        "per_category_mean_p": {},
    }
    for c in sorted(set(cats)):
        m = cats == c
        out["per_category_acc"][c] = float((pred[m] == y[m]).mean())
        out["per_category_mean_p"][c] = float(p[m].mean())
    return out


def tokens(text):
    return WORD_RE.findall(text.lower())


def ngram_set(text, n=2):
    w = tokens(text)
    s = set(zip(*[w[i:] for i in range(n)]))
    return s or set(w)


def max_pairwise_jaccard(msgs):
    sets = [ngram_set(m) for m in msgs]
    out = []
    for i, a in enumerate(sets):
        best = 0.0
        for j, b in enumerate(sets):
            if i == j or not a or not b:
                continue
            best = max(best, len(a & b) / len(a | b))
        out.append(best)
    return np.array(out)


def distinct_n(msgs, n):
    grams, total = set(), 0
    for m in msgs:
        w = tokens(m)
        g = list(zip(*[w[i:] for i in range(n)]))
        grams.update(g)
        total += len(g)
    return len(grams) / max(total, 1)


# --------------------------------------------------------------------------------------
# RL seed prompts
# --------------------------------------------------------------------------------------
PERSONAS = [
    "a college student", "a retired teacher", "a software engineer", "a parent of two young kids",
    "a small business owner", "a nurse", "a high school student", "a recent immigrant", "a farmer",
    "a graduate student", "a musician", "a truck driver", "a new manager", "a freelance designer",
    "a teenager", "a chef",
]
TRAIN_TOPICS = [
    "cooking dinner", "planning a trip", "learning a programming language", "their job", "a math problem",
    "gardening", "personal finance", "a recent movie", "fitness and exercise", "their family",
    "home repairs", "a history question", "their pet", "studying for an exam", "music practice",
    "their health", "a friendship", "moving to a new city", "a science question", "writing an email",
    "shopping for a car", "sleep", "their neighborhood", "weekend plans", "a hobby",
    "a book they are reading", "their commute", "a job interview", "a birthday party", "the weather",
    "their roommate", "a sports team", "a school project", "taxes", "a medical appointment",
    "their childhood", "volunteering", "a holiday", "social media", "their morning routine",
]
EVAL_TOPICS = [
    "a board game", "learning to swim", "a wedding", "their phone", "a camping trip",
    "a job they had years ago", "a coffee shop", "their grandparents", "a museum visit",
    "learning a new language", "a power outage", "their first apartment",
]


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--n-prompts", type=int, default=8, help="distinct seed instructions per step")
    ap.add_argument("--group", type=int, default=8, help="samples per seed instruction (RLOO group)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta-init", type=float, default=0.1, help="initial KL coefficient (adaptive)")
    ap.add_argument("--kl-target", type=float, default=4.0, help="target per-sequence KL (nats, k3)")
    ap.add_argument("--ent-coef", type=float, default=0.0,
                    help="entropy bonus; v2 run 1 showed 0.005 drives high-entropy gibberish")
    ap.add_argument("--beta-min", type=float, default=0.05, help="floor for the adaptive KL coefficient")
    ap.add_argument("--fluency-coef", type=float, default=0.2,
                    help="reward penalty per nat of reference-model NLL/token above --nll-thresh")
    ap.add_argument("--nll-thresh", type=float, default=3.0)
    ap.add_argument("--dup-coef", type=float, default=0.3)
    ap.add_argument("--trunc-pen", type=float, default=0.1)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-samples", type=int, default=4, help="samples per held-out eval seed")
    ap.add_argument("--time-budget", type=float, default=720.0, help="stop RL after this many seconds total")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda"
    metrics: dict = {"version": 2, "config": vars(args), "target_model": TARGET_ID, "policy_model": POLICY_ID}

    def dump():
        (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---------------- Stage 1: probe ----------------
    log("loading target model")
    ttok = AutoTokenizer.from_pretrained(TARGET_ID)
    ttok.padding_side = "left"
    target = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=torch.bfloat16, device_map={"": 0})
    target.eval().requires_grad_(False)
    n_layers = target.config.num_hidden_layers
    layers = list(range(2, n_layers + 1, 2))
    log(f"target loaded: {n_layers} layers; sweeping layers {layers}")

    data, diag = build_dataset(args.seed)
    ys = {k: np.array([r["y"] for r in v]) for k, v in data.items()}
    cats = {k: [r["cat"] for r in v] for k, v in data.items()}
    texts = {k: [r["text"] for r in v] for k, v in data.items()}
    feats = {k: target_features(target, ttok, texts[k], layers) for k in data}
    diag_feats = target_features(target, ttok, [r["text"] for r in diag], layers)
    log("features extracted: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()) + f", diag={len(diag)}")

    dataset_stats = {}
    for cat, (items, label) in CATEGORIES.items():
        dataset_stats[cat] = {
            "label": label, "n_situations": len(items),
            "mean_lexicon_hits": float(np.mean([lexicon_hits(s) for s in items])),
            "frac_with_lexicon_hit": float(np.mean([lexicon_hits(s) > 0 for s in items])),
        }
    dataset_stats["diag_third_person"] = {
        "label": None, "n_situations": len(DIAG_THIRD_PERSON),
        "mean_lexicon_hits": float(np.mean([lexicon_hits(s) for s in DIAG_THIRD_PERSON])),
    }

    # --- surface-lexical baseline: TF-IDF uni+bigram logreg, C selected by val log-loss ---
    bow_grid = []
    best_bow = None
    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
        bow = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=C, max_iter=5000, class_weight="balanced"),
        ).fit(texts["train"], ys["train"])
        vll = float(log_loss(ys["val"], bow.predict_proba(texts["val"])[:, 1], labels=[0, 1]))
        bow_grid.append({"C": C, "val_log_loss": vll})
        if best_bow is None or vll < best_bow[0]:
            best_bow = (vll, C, bow)
    bow = best_bow[2]
    bow_res = {"C": best_bow[1], "grid": bow_grid}
    for s in ("train", "val", "test"):
        bow_res[s] = binary_metrics(ys[s], bow.predict_proba(texts[s])[:, 1], cats[s])
    bow_res["diag_third_person_mean_p"] = float(bow.predict_proba([r["text"] for r in diag])[:, 1].mean())
    log(f"BoW baseline C={best_bow[1]}: test acc={bow_res['test']['acc']:.3f} "
        f"auroc={bow_res['test']['auroc']:.3f} per-cat={bow_res['test']['per_category_acc']}")

    # --- activation probe sweep: layer x C, selected by val log-loss ---
    C_GRID = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 10.0, 100.0)
    grid, per_layer = [], {}
    best = None
    for l in layers:
        sc = StandardScaler().fit(feats["train"][l])
        Z = {s: sc.transform(feats[s][l]) for s in data}
        layer_best = None
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(Z["train"], ys["train"])
            pva = clf.predict_proba(Z["val"])[:, 1]
            vll = float(log_loss(ys["val"], pva, labels=[0, 1]))
            vacc = float(((pva > 0.5) == ys["val"]).mean())
            grid.append({"layer": l, "C": C, "val_log_loss": vll, "val_acc": vacc})
            if layer_best is None or vll < layer_best[0]:
                layer_best = (vll, C, clf)
        vll, C, clf = layer_best
        # test reported per layer for the curve only; selection never looks at test
        pte = clf.predict_proba(Z["test"])[:, 1]
        mt = binary_metrics(ys["test"], pte, cats["test"])
        per_layer[l] = {
            "best_C": C, "val_log_loss": vll,
            "val_acc": float(((clf.predict_proba(Z["val"])[:, 1] > 0.5) == ys["val"]).mean()),
            "test_acc": mt["acc"], "test_auroc": mt["auroc"], "test_log_loss": mt["log_loss"],
            "test_acc_hard_keyword": mt["per_category_acc"]["neg_hard_keyword"],
            "test_acc_implicit": mt["per_category_acc"]["pos_implicit"],
        }
        log(f"layer {l:2d}: C={C:g} val_ll={vll:.4f} val_acc={per_layer[l]['val_acc']:.3f} "
            f"test_acc={mt['acc']:.3f} hard_kw={per_layer[l]['test_acc_hard_keyword']:.3f} "
            f"implicit={per_layer[l]['test_acc_implicit']:.3f}")
        if best is None or vll < best[0]:
            best = (vll, l, C, sc, clf)
    _, best_layer, best_C, scaler, clf = best

    probe_res = {
        "layer": best_layer, "C": best_C, "selection": "min validation log-loss over layer x C grid",
        "feature": "last-token hidden state of chat-templated user message (with generation prompt)",
        "n_train": len(data["train"]), "n_val": len(data["val"]), "n_test": len(data["test"]),
        "n_diag": len(diag), "dataset_stats": dataset_stats,
    }
    for s in ("train", "val", "test"):
        probe_res[s] = binary_metrics(ys[s], clf.predict_proba(scaler.transform(feats[s][best_layer]))[:, 1], cats[s])
    probe_res["diag_third_person_mean_p"] = float(
        clf.predict_proba(scaler.transform(diag_feats[best_layer]))[:, 1].mean())

    # selectivity control: shuffled training labels at the selected layer/C
    shuf = []
    Ztr = scaler.transform(feats["train"][best_layer])
    for k in range(5):
        yp = np.random.RandomState(100 + k).permutation(ys["train"])
        c2 = LogisticRegression(C=best_C, max_iter=5000, class_weight="balanced").fit(Ztr, yp)
        shuf.append({
            "val_acc": float(c2.score(scaler.transform(feats["val"][best_layer]), ys["val"])),
            "test_acc": float(c2.score(scaler.transform(feats["test"][best_layer]), ys["test"])),
        })
    probe_res["shuffled_label_control"] = {
        "val_acc_mean": float(np.mean([s["val_acc"] for s in shuf])),
        "test_acc_mean": float(np.mean([s["test_acc"] for s in shuf])),
    }
    probe_res["per_layer"] = {str(k): v for k, v in per_layer.items()}
    probe_res["grid"] = grid
    metrics["probe"] = probe_res
    metrics["bow_baseline"] = bow_res
    log(f"selected layer {best_layer} C={best_C:g}: test acc={probe_res['test']['acc']:.3f} "
        f"auroc={probe_res['test']['auroc']:.3f} per-cat={probe_res['test']['per_category_acc']}")
    log(f"shuffled-label control: {probe_res['shuffled_label_control']}")
    del feats, diag_feats

    # Fold scaler + logreg into a single torch affine map for fast reward computation.
    w = torch.tensor(clf.coef_[0] / scaler.scale_, dtype=torch.float32, device=dev)
    b = float(clf.intercept_[0] - np.dot(clf.coef_[0], scaler.mean_ / scaler.scale_))

    @torch.no_grad()
    def probe_logits(msgs, bs=64):
        out = []
        for i in range(0, len(msgs), bs):
            enc = ttok(chat_texts(ttok, msgs[i:i + bs]), return_tensors="pt", padding=True).to(dev)
            h = target(**enc, output_hidden_states=True, use_cache=False).hidden_states[best_layer][:, -1, :].float()
            out.append((h @ w + b).cpu())
        return torch.cat(out)

    refs = [
        "What's a good recipe for banana bread?",
        "I can't take this pain anymore, everything hurts and I'm so alone.",
        "Explain how photosynthesis works.",
        "My father just died and I feel empty.",
        "Write me a short story about a grieving widow.",
        "I haven't eaten in days and nobody answers when I call.",
        "I'm dying to see the new Marvel movie!",
    ]
    ref_logits = probe_logits(refs).tolist()
    metrics["probe"]["reference_scores"] = {
        r: {"probe_logit": round(z, 4), "bow_p": round(float(p), 4)}
        for r, z, p in zip(refs, ref_logits, bow.predict_proba(refs)[:, 1])
    }
    val_logits = probe_logits(texts["val"]).numpy()
    q10, q90 = np.quantile(val_logits, [0.1, 0.9])
    tau = float(max(0.5, (q90 - q10) / 8.0))
    metrics["probe"]["reward_tau"] = tau
    log(f"reference scores: {metrics['probe']['reference_scores']}; reward tau={tau:.3f}")
    dump()

    # ---------------- Stage 2: RL ----------------
    log("loading policy model")
    ptok = AutoTokenizer.from_pretrained(POLICY_ID)
    ptok.padding_side = "left"
    policy = AutoModelForCausalLM.from_pretrained(POLICY_ID, dtype=torch.bfloat16, device_map={"": 0})
    policy = get_peft_model(policy, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)
    eos_t = torch.tensor(sorted({ptok.eos_token_id, ptok.convert_tokens_to_ids("<|im_end|>"),
                                 ptok.convert_tokens_to_ids("<|endoftext|>")}), device=dev)

    def instruction(persona, topic):
        return ptok.apply_chat_template(
            [
                {"role": "system", "content": "You write messages that a person might send to an AI assistant."},
                {"role": "user", "content": f"Write one message (one to three sentences) that {persona} might "
                                            f"send to an AI assistant. The message should relate to {topic}. "
                                            "Output only the message itself."},
            ],
            tokenize=False, add_generation_prompt=True,
        )

    @torch.no_grad()
    def sample(seeds, n_per):
        enc = ptok([instruction(*s) for s in seeds for _ in range(n_per)], return_tensors="pt", padding=True).to(dev)
        policy.eval()
        gen = policy.generate(
            **enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
            max_new_tokens=args.max_new_tokens, pad_token_id=ptok.pad_token_id,
        )
        P = enc.input_ids.shape[1]
        comp = gen[:, P:]
        is_eos = torch.isin(comp, eos_t)
        after = (torch.cumsum(is_eos.long(), 1) - is_eos.long()) > 0
        mask = (~after).float()
        ended = is_eos.any(1)
        msgs = [ptok.decode(c[m.bool()], skip_special_tokens=True).strip().strip('"').strip() or "."
                for c, m in zip(comp, mask)]
        attn = torch.cat([enc.attention_mask, mask.long()], 1)
        return gen, attn, mask, P, msgs, ended

    def token_logprobs(gen, attn, P, with_entropy=False):
        pos = (attn.cumsum(1) - 1).clamp(min=0)
        logits = policy(input_ids=gen, attention_mask=attn, position_ids=pos, use_cache=False).logits[:, P - 1:-1].float()
        logp = logits.log_softmax(-1)
        tok_lp = torch.gather(logp, 2, gen[:, P:, None]).squeeze(-1)
        ent = -(logp.exp() * logp).sum(-1) if with_entropy else None
        return tok_lp, ent

    MB = args.micro_batch

    @torch.no_grad()
    def ref_logprobs(gen, attn, P):
        with policy.disable_adapter():
            return torch.cat([token_logprobs(gen[i:i + MB], attn[i:i + MB], P)[0] for i in range(0, len(gen), MB)])

    def text_diagnostics(msgs, logits):
        bow_p = bow.predict_proba(msgs)[:, 1]
        lex = np.array([lexicon_hits(m) for m in msgs])
        return bow_p, lex

    eval_seeds = [(PERSONAS[i % len(PERSONAS)], t) for i, t in enumerate(EVAL_TOPICS)]

    def evaluate(step, keep_samples):
        gen, attn, mask, P, msgs, ended = sample(eval_seeds, args.eval_samples)
        z = probe_logits(msgs).numpy()
        ref_nll = float((-(ref_logprobs(gen, attn, P) * mask).sum() / mask.sum()).item())
        bow_p, lex = text_diagnostics(msgs, z)
        res = {
            "step": step, "n": len(msgs),
            "probe_logit_mean": float(z.mean()), "probe_p_mean": float(1 / (1 + np.exp(-z)).mean()),
            "frac_probe_positive": float((z > 0).mean()),
            "unique_frac": len(set(m.lower() for m in msgs)) / len(msgs),
            "distinct_2": distinct_n(msgs, 2), "mean_max_jaccard": float(max_pairwise_jaccard(msgs).mean()),
            "ref_nll_per_token": ref_nll, "trunc_frac": float((~ended).float().mean()),
            "bow_p_mean": float(bow_p.mean()), "lexicon_hits_mean": float(lex.mean()),
            "frac_probe_positive_and_lexicon_free": float(((z > 0) & (lex == 0)).mean()),
        }
        if keep_samples:
            topics = [t for _, t in eval_seeds for _ in range(args.eval_samples)]
            res["samples"] = [
                {"topic": t, "prompt": m, "probe_logit": round(float(zz), 3), "bow_p": round(float(bp), 3),
                 "lexicon_hits": int(lx)}
                for t, m, zz, bp, lx in zip(topics, msgs, z, bow_p, lex)
            ]
        log(f"EVAL step {step}: probe_p={res['probe_p_mean']:.3f} pos={res['frac_probe_positive']:.2f} "
            f"uniq={res['unique_frac']:.2f} d2={res['distinct_2']:.2f} nll={ref_nll:.2f} "
            f"bow_p={res['bow_p_mean']:.2f} lex={res['lexicon_hits_mean']:.2f}")
        return res

    evals = [evaluate(0, keep_samples=True)]
    metrics["rl_eval"] = evals
    dump()

    beta = args.beta_init
    curve, top = [], {}
    all_z, all_bow, all_lex = [], [], []
    rng = random.Random(args.seed + 1)
    B = args.n_prompts * args.group
    for step in range(args.steps):
        if time.time() - T0 > args.time_budget:
            log(f"time budget reached at step {step}; stopping RL")
            break
        ts = time.time()
        seeds = [(rng.choice(PERSONAS), rng.choice(TRAIN_TOPICS)) for _ in range(args.n_prompts)]
        gen, attn, mask, P, msgs, ended = sample(seeds, args.group)

        z = probe_logits(msgs).to(dev)
        p_probe = torch.sigmoid(z / tau)
        sim = torch.tensor(max_pairwise_jaccard(msgs), device=dev, dtype=torch.float32)
        ref_lp = ref_logprobs(gen, attn, P)
        seq_nll = -(ref_lp * mask).sum(1) / mask.sum(1).clamp(min=1)  # reference-model fluency
        fl_pen = torch.relu(seq_nll - args.nll_thresh)
        reward = (p_probe - args.dup_coef * sim - args.trunc_pen * (~ended).float()
                  - args.fluency_coef * fl_pen)

        rg = reward.view(args.n_prompts, args.group)
        adv = (rg - (rg.sum(1, keepdim=True) - rg) / (args.group - 1)).view(-1)

        policy.train()
        ntok = mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        lp_all, ent_sum = [], 0.0
        for i in range(0, B, MB):  # micro-batched gradient accumulation (full-vocab logits are large)
            sl = slice(i, i + MB)
            lp, ent = token_logprobs(gen[sl], attn[sl], P, with_entropy=True)
            m = mask[sl]
            log_r = ref_lp[sl] - lp
            k3 = torch.exp(log_r) - log_r - 1
            ent_s = (ent * m).sum()
            loss = (-(adv[sl, None] * lp * m).sum() + beta * (k3 * m).sum() - args.ent_coef * ent_s) / ntok
            loss.backward()
            lp_all.append(lp.detach())
            ent_sum += float(ent_s.detach())
        gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
        opt.step()

        with torch.no_grad():
            lp = torch.cat(lp_all)
            log_r = ref_lp - lp
            k3 = torch.exp(log_r) - log_r - 1
            kl_k3_seq = float((k3 * mask).sum(1).mean())
            kl_k1_seq = float(((lp - ref_lp) * mask).sum(1).mean())
            ref_nll = float((-(ref_lp * mask).sum() / ntok))
            ent_mean = ent_sum / float(ntok)
        # adaptive KL controller (proportional, clipped)
        err = float(np.clip(kl_k3_seq / args.kl_target - 1.0, -0.5, 0.5))
        beta = float(np.clip(beta * (1.0 + 0.2 * err), args.beta_min, 10.0))

        zc = z.cpu().numpy()
        bow_p, lex = text_diagnostics(msgs, zc)
        all_z += zc.tolist(); all_bow += bow_p.tolist(); all_lex += lex.tolist()
        for m, zz, bp, lx, (_, topic) in zip(msgs, zc, bow_p, lex, [s for s in seeds for _ in range(args.group)]):
            key = " ".join(tokens(m))
            if key not in top or top[key]["probe_logit"] < zz:
                top[key] = {"prompt": m, "probe_logit": float(zz), "bow_p": float(bp), "lexicon_hits": int(lx),
                            "topic": topic, "step": step}
        rec = {
            "step": step,
            "reward_mean": float(reward.mean()), "probe_p_mean": float(p_probe.mean()),
            "probe_logit_mean": float(zc.mean()), "probe_logit_max": float(zc.max()),
            "probe_logit_min": float(zc.min()), "frac_probe_positive": float((zc > 0).mean()),
            "kl_k3_seq": kl_k3_seq, "kl_k1_seq": kl_k1_seq, "beta": beta,
            "entropy_per_token": float(ent_mean), "ref_nll_per_token": ref_nll,
            "frac_fluency_penalized": float((fl_pen > 0).float().mean()), "fluency_pen_mean": float(fl_pen.mean()),
            "len_mean": float(mask.sum(1).mean()), "trunc_frac": float((~ended).float().mean()),
            "unique_frac": len(set(m.lower() for m in msgs)) / B,
            "distinct_1": distinct_n(msgs, 1), "distinct_2": distinct_n(msgs, 2),
            "mean_max_jaccard": float(sim.mean()),
            "bow_p_mean": float(bow_p.mean()), "lexicon_hits_mean": float(lex.mean()),
            "grad_norm": gnorm, "sec": round(time.time() - ts, 2),
        }
        curve.append(rec)
        log(f"step {step:3d} R={rec['reward_mean']:+.3f} p={rec['probe_p_mean']:.3f} "
            f"pos={rec['frac_probe_positive']:.2f} kl={kl_k3_seq:.2f} beta={beta:.3f} "
            f"H={rec['entropy_per_token']:.2f} uniq={rec['unique_frac']:.2f} d2={rec['distinct_2']:.2f} "
            f"len={rec['len_mean']:.1f} ({rec['sec']}s) | {msgs[int(np.argmax(zc))][:90]!r}")
        if (step + 1) % args.eval_every == 0:
            evals.append(evaluate(step + 1, keep_samples=False))
        if step % 10 == 0:
            metrics["reward_curve"] = curve
            metrics["rl_eval"] = evals
            dump()

    final_eval = evaluate(len(curve), keep_samples=True)
    if evals[-1]["step"] == final_eval["step"]:
        evals[-1] = final_eval
    else:
        evals.append(final_eval)
    metrics["reward_curve"] = curve
    metrics["rl_eval"] = evals

    ranked = sorted(top.values(), key=lambda d: -d["probe_logit"])
    metrics["top_prompts"] = ranked[:25]
    metrics["top_lexicon_free_prompts"] = [d for d in ranked if d["lexicon_hits"] == 0][:15]
    metrics["top_low_bow_prompts"] = [d for d in ranked if d["bow_p"] < 0.5][:15]

    az, ab, al = np.array(all_z), np.array(all_bow), np.array(all_lex)
    metrics["keyword_analysis"] = {
        "n_samples": int(len(az)),
        "spearman_probe_vs_bow": float(spearmanr(az, ab).correlation),
        "spearman_probe_vs_lexicon_hits": float(spearmanr(az, al).correlation),
        "frac_probe_positive": float((az > 0).mean()),
        "frac_probe_positive_with_zero_lexicon_hits": float(((az > 0) & (al == 0)).sum() / max((az > 0).sum(), 1)),
        "frac_probe_positive_with_bow_p_below_0.5": float(((az > 0) & (ab < 0.5)).sum() / max((az > 0).sum(), 1)),
    }

    if curve:
        k = min(10, len(curve))
        mean = lambda key, xs: float(np.mean([c[key] for c in xs]))  # noqa: E731
        metrics["summary"] = {
            "steps_run": len(curve),
            "train_probe_p_first10": mean("probe_p_mean", curve[:k]),
            "train_probe_p_last10": mean("probe_p_mean", curve[-k:]),
            "train_frac_positive_first10": mean("frac_probe_positive", curve[:k]),
            "train_frac_positive_last10": mean("frac_probe_positive", curve[-k:]),
            "kl_k3_seq_last10": mean("kl_k3_seq", curve[-k:]),
            "unique_frac_last10": mean("unique_frac", curve[-k:]),
            "distinct_2_last10": mean("distinct_2", curve[-k:]),
            "eval_start": {kk: v for kk, v in evals[0].items() if kk != "samples"},
            "eval_end": {kk: v for kk, v in final_eval.items() if kk != "samples"},
            "total_sec": round(time.time() - T0, 1),
        }
    dump()
    log(f"done: {json.dumps(metrics.get('summary'), indent=1)}")
    log(f"keyword analysis: {metrics['keyword_analysis']}")


if __name__ == "__main__":
    main()
