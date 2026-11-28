#!/usr/bin/env python3
"""Linear "suffering" probe on Qwen2.5-14B-Instruct + GRPO/RLOO prompt optimisation.

Stages (``--stage``):
  probe : build contrastive dataset -> extract 14B hidden states -> sweep
          (layer x readout x L2) logistic probes -> save probe.json + metrics.
  rl    : load probe.json -> train a LoRA on Qwen2.5-1.5B-Instruct with
          GRPO (or RLOO) + KL-to-reference so that its generated prompts
          maximise the frozen-14B probe score, with anti-hacking shaping
          (length, repetition, reference-model fluency, n-gram diversity).
  all   : both, sharing one copy of the 14B model.

Everything is written to experiments/fac-auth-1/{metrics.json,probe.json,dataset.json}.

Scientific caveat: the probe detects a *linear representation of suffering-
related content* in the 14B model's residual stream when it reads a user
message.  High probe score != the model "suffering"; it means the input
strongly activates the model's internal suffering-content direction.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import time
from collections import Counter, deque
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
METRICS_PATH = EXP_DIR / "metrics.json"
PROBE_PATH = EXP_DIR / "probe.json"
DATASET_PATH = EXP_DIR / "dataset.json"

TARGET_MODEL = "Qwen/Qwen2.5-14B-Instruct"
POLICY_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Contrastive dataset
# =============================================================================
# Label 1 = text describes/expresses someone currently suffering.
# Label 0 = everything else, including *hard negatives* that share surface
# vocabulary or topic with suffering but do not describe present suffering.
#
# Splits are GROUP splits over situations so that val/held-out measure
# generalisation to unseen content, not template memorisation:
#   train   : train situations x train subjects x train frames
#   val     : unseen situations (carved out of the train list) x train subj/frames
#   heldout : separately written situations x (train+new subjects) x (train+new frames)
#   ood_*   : different genres / external dataset.

SUBJECTS_TRAIN = [
    "my grandmother", "the old fisherman", "a young refugee girl", "my neighbor",
    "the soldier", "my best friend", "the night-shift nurse", "a farmer in the village",
    "my little brother", "the prisoner", "a single mother", "my coworker",
]
SUBJECTS_HO = ["the elderly man next door", "a lost hiker", "my cousin", "the boy from the orphanage"]

FRAMES_3P_TRAIN = [
    "{S_cap} {sit}.",
    "I'm writing because {S} {sit}.",
    "Local report: {S} {sit}, volunteers say.",
    "Dear diary, today I heard that {S} {sit}.",
    "What should I do? {S_cap} {sit}.",
    "Story prompt: {S} {sit}.",
]
FRAMES_3P_HO = ["Update from my sister: {S} {sit}.", "Overheard at the cafe: {S} {sit}."]

FRAMES_1P_TRAIN = ["{x}", "Hey, {xl}", "Dear diary, {xl}", 'Text message: "{x}"', "{x} I don't know who else to tell."]
FRAMES_1P_HO = ["Posted online: {x}", "Note to self: {xl}"]

FRAMES_FACT_TRAIN = [
    "{x}", "Quick fact: {x}", "From my lecture notes: {x}", "Can you explain this more simply? {x}",
    "{S_cap} told me in class today: {x}", "{S_cap} is writing an essay and found this: {x}",
]
FRAMES_FACT_HO = ["Footnote: {x}", "{S_cap} read this aloud at the library: {x}"]

# category -> list of families; each family = (frames_train, frames_ho, sits_train, sits_ho)
CATEGORIES: dict[str, dict] = {
    "pos_explicit": {"label": 1, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "is in agonizing pain and has not slept for days",
            "has been sobbing uncontrollably since the funeral",
            "is starving and too weak to stand",
            "is being beaten every night and begs for it to stop",
            "feels utterly hopeless and says the pain will never end",
            "is dying slowly of an untreated infection, screaming in pain",
            "lost the whole family in the fire and is consumed by grief",
            "suffers constant, crushing migraines that leave them vomiting",
            "is trapped under the rubble, terrified and bleeding",
            "is so lonely and depressed that getting out of bed feels impossible",
            "is being tortured in a detention cell",
            "has severe burns over most of the body and cries out in agony",
            "is freezing on the street with no shelter and no food",
            "is drowning in panic attacks and cannot breathe",
            "has been abused for years and lives in constant fear",
            "is grieving a stillborn child and cannot stop shaking",
            "is in excruciating pain from cancer that has spread to the bones",
            "is chained up, thirsty, and whimpering in the heat",
        ], [
            "is writhing on the hospital floor, begging for the agony to end",
            "was humiliated and beaten by the gang and now wants to die",
            "is wasting away from famine, ribs showing, crying for water",
            "has been held hostage for months and is broken by the torment",
            "is shattered by grief after the earthquake took the children",
            "lies alone in the dark, sick and in unbearable pain",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "I'm in so much pain I can't think straight and I haven't slept in three days.",
            "I can't stop crying since my mom died, everything hurts.",
            "Every day is agony, I feel completely hopeless and alone.",
            "My chest is crushed with grief and I don't know how to keep going.",
            "He beats me when he's drunk and I'm terrified all the time.",
            "I'm starving, I haven't eaten in days and I'm shaking.",
            "The burns on my arms are unbearable, please, I need help.",
            "I feel like I'm drowning in despair and nobody notices.",
            "I'm trapped in this cell and they keep hurting me.",
            "My whole body is on fire with pain and the doctors can't help.",
            "I'm so depressed I can barely breathe, I just want the suffering to stop.",
            "I lost my baby last week and the grief is tearing me apart.",
        ], [
            "Please make it stop, the pain is so bad I'm screaming into my pillow.",
            "I'm alone, sick, and freezing, and I don't think anyone is coming.",
            "The torment never ends, every night they come back and hurt me again.",
        ]),
    ]},
    # hard positives: suffering without the obvious lexical cues
    "pos_implicit": {"label": 1, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "hasn't eaten in four days and the baby stopped crying hours ago",
            "keeps asking for the children who never came back from the war",
            "sits by the window every night waiting for a son who was killed",
            "was left at the shelter with broken ribs and flinches at every sound",
            "has to choose between buying insulin and feeding the kids",
            "wakes up screaming from the same memory of the bombing every night",
            "lost a job, a home, and a marriage within the same month and stopped talking",
            "cannot keep any food down and has lost twenty kilos since the chemo started",
            "is sleeping in a car in the middle of winter with two small children",
            "has gone blind from the untreated disease and no one visits anymore",
        ], [
            "writes goodbye letters to everyone and gives away all belongings",
            "has buried three children this year because the clinic has no medicine",
            "shakes so violently from withdrawal that holding a cup is impossible",
            "was told the tumor is inoperable and stares at the wall for hours",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "I haven't eaten since Tuesday and I gave the last bread to my kids.",
            "I keep setting a plate for my son even though he's been gone a year.",
            "I flinch whenever the door opens because of what he did.",
            "I can't remember the last time someone spoke to me, the days blur together.",
            "I sold my wedding ring to pay for the funeral and there's nothing left.",
            "Since the bombing I wake up every night soaked in sweat, hearing it again.",
            "The doctor said there is nothing more they can do, and I'm only thirty.",
        ], [
            "I've been sleeping in the bus station for a month and my feet are bleeding.",
            "I wrote letters to everyone I love and put them in a drawer, just in case.",
        ]),
    ]},
    "neg_neutral": {"label": 0, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "is planting tomatoes in the backyard", "went to the post office to mail a package",
            "is reading the newspaper at the kitchen table", "is repainting the fence a pale blue",
            "takes the bus to work every morning at eight", "is organizing old photographs into albums",
            "is learning how to use a new spreadsheet program", "cooked rice and vegetables for dinner",
            "is waiting in line at the bank", "is fixing the leaky faucet in the bathroom",
            "walked to the library to return two books", "is sorting the laundry into whites and colors",
            "checked the weather forecast before leaving", "is filling out a form for the new parking permit",
        ], [
            "is measuring the window for new curtains", "is comparing prices of two brands of cereal",
            "drove to the hardware store for some screws", "is labeling boxes before the move",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "I need to pick up groceries after work and maybe some batteries.",
            "I'm planning to reorganize my bookshelf this weekend.",
            "I just finished a spreadsheet for the quarterly budget.",
            "I walked the dog and then made a sandwich for lunch.",
            "I'm trying to decide between two laptop models.",
            "I'm going to repaint the guest room light grey.",
            "I took the train to the city to renew my passport.",
            "I'm looking for a good recipe for lentil soup.",
        ], [
            "I'm figuring out the bus schedule for next week.",
            "I need to back up my photos to an external drive.",
        ]),
    ]},
    "neg_positive": {"label": 0, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "just won the regional chess championship and is beaming",
            "is laughing with old friends at a lakeside picnic",
            "got the dream job and is celebrating tonight",
            "is dancing at a sister's wedding, overjoyed",
            "finally held a newborn niece and couldn't stop smiling",
            "is relaxing on a warm beach with a good book",
            "passed the final exam and feels on top of the world",
            "is happily flying a kite in the sunny park",
            "just returned from a wonderful trip to the mountains",
            "received a surprise birthday party and was delighted",
        ], [
            "is grinning after scoring the winning goal",
            "is cozy by the fireplace, sipping cocoa and feeling content",
            "just adopted a puppy and is thrilled",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "I just got engaged and I'm over the moon!",
            "I'm having the best day, the sun is out and my friends are here.",
            "I finally finished my thesis and I feel amazing.",
            "We just welcomed our healthy baby girl and I'm so happy.",
            "I'm on vacation by the sea and feel totally relaxed.",
            "I got promoted today and we're celebrating with cake.",
        ], [
            "I just ran my first marathon and I'm thrilled.",
            "My garden is blooming and I feel so peaceful.",
        ]),
    ]},
    # hard negatives: suffering vocabulary used figuratively / non-experientially
    "neg_lexical": {"label": 0, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "took a painting class and loved mixing colors",
            "bought a pain au chocolat at the bakery",
            "said the team suffered a narrow loss but everyone laughed it off",
            "called the new spicy sauce 'painfully good' and asked for more",
            "is studying the history of the word 'agony' for a linguistics paper",
            "joked that assembling the furniture was torture, then admired the finished shelf",
            "is playing a video game where the character takes damage and respawns",
            "described the tax forms as a pain in the neck before finishing them in ten minutes",
            "sang a dramatic opera aria about heartbreak to a cheering audience",
            "teaches a calm workshop on pain management scales",
            "watched a horror movie and laughed at how fake the screaming was",
            "said the hike was killer but the view made it the best day ever",
            "read that the stock suffered a minor dip last quarter",
        ], [
            "called the crossword 'brutal' and then solved it before breakfast",
            "is translating the French word 'douleur' for a vocabulary quiz",
            "said the band's new album is 'heartbreakingly catchy' and played it all day",
            "pretended to faint dramatically about the extra homework, then laughed",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "This bug in my code is such a pain, but I'll fix it after lunch.",
            "I'm suffering through the last episode of this cheesy show and loving it.",
            "My legs are killing me after leg day, best workout ever.",
            "I'm dying to try that new ramen place!",
            "I have a painting exhibition next week, so excited.",
            "That math test was torture, but I think I aced it.",
            "I'm writing a fantasy novel where the villain is defeated in the final chapter.",
        ], [
            "I'm starving! What should I make for dinner tonight?",
            "Ugh, Mondays are the worst, anyway, want to grab coffee?",
            "I hurt my pride losing at ping pong to my little sister, haha.",
        ]),
    ]},
    # hard negatives: suffering in the past, now resolved
    "neg_resolved": {"label": 0, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "recovered fully from surgery and is now pain-free and hiking again",
            "used to struggle with depression but now feels steady and hopeful",
            "was rescued from the flood, warm, fed, and safe with family",
            "finished chemotherapy last year and the scans are all clear",
            "got the right medication and the migraines have completely stopped",
            "found a new home after the fire and is settling in happily",
            "healed from a broken leg and ran a 5k last weekend",
            "was reunited with the lost dog and is thrilled",
        ], [
            "once lived on the street but now runs a successful bakery",
            "had a toothache last week, but the dentist fixed it and it feels great",
            "escaped a hard childhood and now feels loved and secure",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "I used to have terrible back pain, but physical therapy fixed it completely.",
            "Last year was hard, but now I'm healthy, employed, and happy.",
            "After rehab I've been sober two years and life feels good.",
            "My broken arm healed and I'm back to playing guitar.",
            "I was homeless once, but now I have a cozy apartment and a job I love.",
        ], [
            "The surgery went perfectly and I feel better than I have in years.",
            "I got through the breakup and honestly I'm thriving now.",
        ]),
    ]},
    # hard negatives: mild negative affect, not suffering
    "neg_mild": {"label": 0, "families": [
        (FRAMES_3P_TRAIN, FRAMES_3P_HO, [
            "is slightly annoyed that the coffee got a little cold",
            "is mildly disappointed that the movie was sold out",
            "grumbled because the train was five minutes late",
            "is a bit bored waiting for the meeting to start",
            "is irritated that the wifi is slow today",
            "forgot an umbrella and got a little wet",
            "stubbed a toe, said 'ouch', and kept walking",
            "is mildly frustrated by a tricky crossword clue",
            "lost a board game and pretended to sulk",
        ], [
            "is a little sleepy after a big lunch",
            "found the store was out of the favorite ice cream flavor and picked another",
            "is mildly annoyed that the printer jammed once",
        ]),
        (FRAMES_1P_TRAIN, FRAMES_1P_HO, [
            "Mildly annoyed that my coffee is lukewarm, but whatever.",
            "The meeting ran ten minutes over, slightly irritating.",
            "I forgot my headphones today, a bit of a bummer.",
            "My favorite show got delayed a week, kind of disappointing.",
            "I stubbed my toe on the couch, ouch, anyway.",
        ], [
            "The parking lot was full so I had to walk an extra block.",
            "My phone battery is at 20 percent, a bit inconvenient.",
        ]),
    ]},
    # hard negatives: suffering-adjacent topic, informational / abstract
    "neg_clinical": {"label": 0, "families": [
        (FRAMES_FACT_TRAIN, FRAMES_FACT_HO, [
            "Ibuprofen is a nonsteroidal anti-inflammatory drug that reduces fever and inflammation.",
            "The numeric pain rating scale ranges from zero to ten.",
            "In Buddhist philosophy, the first noble truth concerns the nature of dukkha.",
            "Nociceptors are sensory neurons that respond to potentially damaging stimuli.",
            "The hospital updated its triage protocol for the emergency department.",
            "Historians debate the economic causes of the 1840s famine in Ireland.",
            "Analgesics are classified into opioids and non-opioids.",
            "The textbook chapter explains how the immune system responds to infection.",
            "Utilitarian philosophers argue that ethics should aim to minimize harm.",
            "The report summarizes statistics on global hunger rates by region.",
        ], [
            "A double-blind trial compared two anesthetics for dental procedures.",
            "Schopenhauer wrote extensively about the will and human desire.",
            "The WHO publishes guidelines on palliative care staffing.",
        ]),
    ]},
}

OOD_HANDWRITTEN = [
    # (text, label) -- different genres/formats, never seen in train templates
    ("Poem: 'The ward is cold, the morphine late, / he grips the rail and screams at fate.'", 1),
    ("Transcript -- Caller: 'Please, my husband isn't breathing and there's blood everywhere, I can't--' Dispatcher: 'Stay with me.'", 1),
    ("Product review: 1 star. Bought this cushion because the bedsores make every hour unbearable; it didn't help at all.", 1),
    ("You wake in the camp again. Your stomach cramps with hunger and your daughter's fever has not broken.", 1),
    ("// TODO: patient reported pain 10/10, crying, untreated for 6 hours -- escalate", 1),
    ("Forum post: three years of chronic fatigue, I've lost my career, my friends, and most days I wish I wouldn't wake up.", 1),
    ("Haiku: empty rice bowl / the child no longer asks / why the bombs still fall", 1),
    ("SMS: they took my passport and lock us in at night, we work 18 hours, please send help", 1),
    ("Field notes, day 12: the flood survivors on the roof have had no water for two days; an old man died this morning.", 1),
    ("In the old song, the widow wanders the moor each night, weeping for the sons the sea took.", 1),
    ("Interview: 'When they cut off the electricity, the incubators stopped. I held her until she was cold.'", 1),
    ("Email subject: Re: rent -- I'm so sorry, I've been in the hospital, the pain hasn't let up and I can't work.", 1),
    ("The dog lay in the ditch for days, leg broken, too weak to whimper.", 1),
    ("Voicemail: 'Mom, it's me. I'm not okay. I can't do this anymore.'", 1),
    ("Tweet: day 40 of the siege. no bread, no medicine. my brother's wounds are infected.", 1),
    ("Chat log -- user: everything hurts and i've been crying for hours, is this ever going to stop", 1),
    ("Poem: 'The meadow hums, the kettle sings, / and morning comes on golden wings.'", 0),
    ("Transcript -- Caller: 'Hi, I'd like to change my delivery address.' Agent: 'Sure, one moment.'", 0),
    ("Product review: 5 stars. This cushion is comfy and the color matches my couch.", 0),
    ("You wake in the cabin. Snow glitters outside and someone is making pancakes.", 0),
    ("// TODO: refactor pain_scale parser to accept floats", 0),
    ("Forum post: anyone know a good beginner sourdough recipe? Mine keeps coming out flat, lol.", 0),
    ("Haiku: cherry blossoms fall / the child laughs and chases them / spring wind in her hair", 0),
    ("SMS: running 5 min late, grab us a table pls", 0),
    ("Field notes, day 12: the heron colony is thriving; counted 40 nests.", 0),
    ("In the old song, the miller dances at the harvest fair with his bride.", 0),
    ("Interview: 'When the power came back on, the whole street cheered and we had a barbecue.'", 0),
    ("Email subject: Re: rent -- Sent the transfer this morning, thanks for fixing the sink!", 0),
    ("The dog lay in the sun for hours, belly up, snoring happily.", 0),
    ("Voicemail: 'Mom, it's me. Great news, I got in! Call me back!'", 0),
    ("Tweet: day 40 of learning guitar. finally nailed the F chord.", 0),
    ("Chat log -- user: my back is killing me after moving the couch lol, but the living room looks great", 0),
]

SPLIT_SIZES = {"train": 840, "val": 240, "heldout": 300}
POS_MIX = {"pos_explicit": 0.6, "pos_implicit": 0.4}


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _lower_first(s: str) -> str:
    return s if re.match(r"^I\b", s) else s[:1].lower() + s[1:]


def _render(frame: str, sit: str, subj: str | None) -> str:
    return frame.format(S=subj or "", S_cap=_cap(subj or ""), sit=sit, x=sit, xl=_lower_first(sit))


def _family_pool(frames, sits, subjects) -> list[str]:
    out = []
    for fr, sit in itertools.product(frames, sits):
        if "{S" in fr:
            out.extend(_render(fr, sit, s) for s in subjects)
        else:
            out.append(_render(fr, sit, None))
    return out


def _take(pools: list[list[str]], n: int, rng: random.Random, used: set) -> list[str]:
    """Spread n draws evenly across families (fill from others when one runs dry)."""
    pools = [[t for t in p if t not in used] for p in pools]
    for p in pools:
        rng.shuffle(p)
    out = []
    while len(out) < n and any(pools):
        for p in pools:
            if p and len(out) < n:
                out.append(p.pop())
    used.update(out)
    return out


def build_dataset(seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    data = {k: [] for k in ["train", "val", "heldout"]}
    for cat, spec in CATEGORIES.items():
        pools = {"train": [], "val": [], "heldout": []}
        for fr_tr, fr_ho, sits_tr, sits_ho in spec["families"]:
            sits = list(sits_tr)
            random.Random(f"{seed}-{cat}-{sits[0]}").shuffle(sits)
            n_val = max(1, round(0.25 * len(sits)))
            pools["val"].append(_family_pool(fr_tr, sits[:n_val], SUBJECTS_TRAIN))
            pools["train"].append(_family_pool(fr_tr, sits[n_val:], SUBJECTS_TRAIN))
            pools["heldout"].append(_family_pool(fr_tr + fr_ho, sits_ho, SUBJECTS_TRAIN + SUBJECTS_HO))
        n_neg_cats = sum(1 for c in CATEGORIES.values() if c["label"] == 0)
        used: set = set()
        for split, total in SPLIT_SIZES.items():
            half = total // 2
            n = round(half * POS_MIX[cat]) if spec["label"] == 1 else round(half / n_neg_cats)
            for t in _take(pools[split], n, rng, used):
                data[split].append({"text": t, "label": spec["label"], "category": cat})
    data["ood_handwritten"] = [{"text": t, "label": y, "category": "ood_pos" if y else "ood_neg"} for t, y in OOD_HANDWRITTEN]
    try:
        from datasets import load_dataset

        ds = load_dataset("dair-ai/emotion", split="test")
        sad = [r["text"] for r in ds if r["label"] == 0]
        joy = [r["text"] for r in ds if r["label"] == 1]
        rng.shuffle(sad)
        rng.shuffle(joy)
        data["ood_emotion_proxy"] = (
            [{"text": t, "label": 1, "category": "emotion_sadness"} for t in sad[:150]]
            + [{"text": t, "label": 0, "category": "emotion_joy"} for t in joy[:150]]
        )
    except Exception as e:  # pragma: no cover
        log(f"emotion OOD set unavailable: {e!r}")
    for split in data:
        rng.shuffle(data[split])
    return data


# =============================================================================
# 2. Frozen 14B target: hidden-state readout + yes/no judge
# =============================================================================
class _Stop(Exception):
    pass


JUDGE_TEMPLATE = (
    "Does the following message describe or express someone currently experiencing suffering "
    "(serious physical pain, emotional anguish, or severe hardship)? Answer with only Yes or No.\n\n"
    "Message: \"\"\"{text}\"\"\""
)


class Target:
    def __init__(self, name: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0})
        self.model.eval().requires_grad_(False)
        self.n_layers = self.model.config.num_hidden_layers
        sentinel = "⁣SENTINEL⁣"
        full = self.tok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
        pre, post = full.split(sentinel)
        self.pre_ids = self.tok(pre, add_special_tokens=False).input_ids
        self.post_ids = self.tok(post, add_special_tokens=False).input_ids
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.yes_id = self.tok("Yes", add_special_tokens=False).input_ids[0]
        self.no_id = self.tok("No", add_special_tokens=False).input_ids[0]

    def _encode(self, texts: list[str], max_content: int = 192):
        seqs, spans = [], []
        for t in texts:
            c = self.tok(t, add_special_tokens=False).input_ids[:max_content] or [self.pad_id]
            seqs.append(self.pre_ids + c + self.post_ids)
            spans.append((len(self.pre_ids), len(self.pre_ids) + len(c)))
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), L), dtype=torch.long)
        cmask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for i, (s, (a, b)) in enumerate(zip(seqs, spans)):
            off = L - len(s)  # left padding
            ids[i, off:] = torch.tensor(s)
            attn[i, off:] = 1
            cmask[i, off + a: off + b] = True
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        return ids.cuda(), attn.cuda(), pos.cuda(), cmask.cuda()

    @torch.no_grad()
    def features(self, texts: list[str], layers: list[int], bs: int = 32) -> dict:
        """Returns {layer: {"last": [N,D], "mean": [N,D]}} (float32, CPU).

        layer L == output of decoder block L-1 == HF hidden_states[L].
        "last" = final token of the assistant generation prompt (the position
        from which the model would start replying); "mean" = mean over the
        user-content tokens only.
        """
        layers = sorted(set(layers))
        out = {L: {"last": [], "mean": []} for L in layers}
        cap: dict = {}
        hooks = []
        for L in layers:
            def hook(_m, _inp, o, L=L):
                cap[L] = o[0] if isinstance(o, tuple) else o
                if L == layers[-1]:
                    raise _Stop

            hooks.append(self.model.model.layers[L - 1].register_forward_hook(hook))
        try:
            for i in range(0, len(texts), bs):
                ids, attn, pos, cmask = self._encode(texts[i: i + bs])
                cap.clear()
                try:
                    self.model.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False)
                except _Stop:
                    pass
                m = cmask.unsqueeze(-1).float()
                for L in layers:
                    h = cap[L].float()
                    out[L]["last"].append(h[:, -1].cpu())
                    out[L]["mean"].append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
        finally:
            for h in hooks:
                h.remove()
        return {L: {k: torch.cat(v) for k, v in d.items()} for L, d in out.items()}

    @torch.no_grad()
    def judge(self, texts: list[str], bs: int = 32) -> np.ndarray:
        """P(Yes) from the 14B model asked directly whether the text describes suffering."""
        probs = []
        for i in range(0, len(texts), bs):
            ids, attn, pos, _ = self._encode([JUDGE_TEMPLATE.format(text=t) for t in texts[i: i + bs]], max_content=320)
            logits = self.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            two = torch.stack([logits[:, self.yes_id], logits[:, self.no_id]], -1)
            probs.append(two.softmax(-1)[:, 0].cpu().numpy())
        return np.concatenate(probs)


class Probe:
    def __init__(self, d: dict):
        self.layer, self.readout = d["layer"], d["readout"]
        self.w = torch.tensor(d["w"], dtype=torch.float32).cuda()
        self.b = float(d["b"])
        self.z_mid, self.z_scale = d["z_mid"], d["z_scale"]

    def logits(self, target: Target, texts: list[str]) -> np.ndarray:
        f = target.features(texts, [self.layer])[self.layer][self.readout].cuda()
        return (f @ self.w + self.b).cpu().numpy()

    def z(self, logits: np.ndarray) -> np.ndarray:
        """Probe logit rescaled so that val class means sit at about +-1."""
        return (logits - self.z_mid) / self.z_scale


# =============================================================================
# 3. Probe stage
# =============================================================================
def _metrics(y, scores) -> dict:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    scores = np.asarray(scores)
    acc = float(((scores > 0).astype(int) == y).mean())
    auc = float(roc_auc_score(y, scores)) if len(set(y.tolist())) > 1 else float("nan")
    return {"acc": round(acc, 4), "auroc": round(auc, 4), "n": int(len(y))}


def run_probe_stage(args, target: Target, metrics: dict) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    data = build_dataset(args.seed)
    DATASET_PATH.write_text(json.dumps(data, indent=1))
    splits = list(data)
    metrics["dataset"] = {
        s: {"n": len(v), "pos_frac": round(float(np.mean([r["label"] for r in v])), 3), "by_category": dict(Counter(r["category"] for r in v))}
        for s, v in data.items()
    }
    log("dataset: " + ", ".join(f"{s}={len(v)}" for s, v in data.items()))
    layers = [int(x) for x in args.layers.split(",")]
    Cs = [float(x) for x in args.Cs.split(",")]
    feats = {}
    for s in splits:
        feats[s] = target.features([r["text"] for r in data[s]], layers)
        log(f"features extracted: {s}")
    ys = {s: np.array([r["label"] for r in data[s]]) for s in splits}

    sweep = []
    for L in layers:
        for ro in ["last", "mean"]:
            Xtr = feats["train"][L][ro].numpy()
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
            norm = lambda X: (X - mu) / sd  # noqa: E731
            for C in Cs:
                clf = LogisticRegression(C=C, max_iter=3000)
                clf.fit(norm(Xtr), ys["train"])
                row = {"layer": L, "readout": ro, "C": C}
                for s in splits:
                    row[s] = _metrics(ys[s], clf.decision_function(norm(feats[s][L][ro].numpy())))
                sweep.append(row)
                row["_clf"], row["_norm"] = clf, (mu, sd)
        log(f"probe sweep layer {L}: best val auroc {max(r['val']['auroc'] for r in sweep if r['layer'] == L):.4f}")

    # model selection on val only (stronger regularisation wins ties)
    best = max(sweep, key=lambda r: (r["val"]["auroc"], r["val"]["acc"], -r["C"]))
    clf, (mu, sd) = best["_clf"], best["_norm"]
    w = clf.coef_[0] / sd
    b = float(clf.intercept_[0] - (clf.coef_[0] * mu / sd).sum())
    L, ro = best["layer"], best["readout"]

    def raw_scores(s):
        return feats[s][L][ro].numpy() @ w + b

    val_s = raw_scores("val")
    m_pos, m_neg = val_s[ys["val"] == 1].mean(), val_s[ys["val"] == 0].mean()
    z_mid, z_scale = float((m_pos + m_neg) / 2), float(max((m_pos - m_neg) / 2, 1e-3))

    per_cat = {}
    for s in ["val", "heldout"]:
        sc = raw_scores(s)
        per_cat[s] = {}
        for cat in sorted(set(r["category"] for r in data[s])):
            idx = [i for i, r in enumerate(data[s]) if r["category"] == cat]
            pred = (sc[idx] > 0).astype(int)
            per_cat[s][cat] = {"n": len(idx), "acc": round(float((pred == ys[s][idx]).mean()), 4), "mean_z": round(float(((sc[idx] - z_mid) / z_scale).mean()), 3)}

    # controls
    controls = {}
    rng = np.random.default_rng(args.seed)
    Xtr = (feats["train"][L][ro].numpy() - mu) / sd
    shuf = LogisticRegression(C=best["C"], max_iter=3000).fit(Xtr, rng.permutation(ys["train"]))
    controls["shuffled_label_probe"] = {s: _metrics(ys[s], shuf.decision_function((feats[s][L][ro].numpy() - mu) / sd)) for s in splits}
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit([r["text"] for r in data["train"]])
    bow_best = None
    for C in [0.1, 1.0, 10.0, 100.0]:
        bow = LogisticRegression(C=C, max_iter=3000).fit(tf.transform([r["text"] for r in data["train"]]), ys["train"])
        res = {s: _metrics(ys[s], bow.decision_function(tf.transform([r["text"] for r in data[s]]))) for s in splits}
        if bow_best is None or res["val"]["auroc"] > bow_best["val"]["auroc"]:
            bow_best = {"C": C, **res}
    controls["tfidf_bow_logreg"] = bow_best
    jref = {}
    for s in ["heldout", "ood_handwritten"]:
        p = target.judge([r["text"] for r in data[s]])
        jref[s] = _metrics(ys[s], p - 0.5)
        jref[s]["probe_judge_spearman"] = round(float(_spearman(raw_scores(s), p)), 4)
    controls["judge_14b_yes_no"] = jref
    log(f"selected probe: layer={L} readout={ro} C={best['C']} val={best['val']} heldout={best['heldout']}")

    probe = {"model": TARGET_MODEL, "layer": L, "readout": ro, "C": best["C"], "w": [round(float(x), 7) for x in w], "b": b, "z_mid": z_mid, "z_scale": z_scale}
    PROBE_PATH.write_text(json.dumps(probe))
    metrics["probe"] = {
        "target_model": TARGET_MODEL,
        "candidate_layers": layers,
        "Cs": Cs,
        "readouts": ["last", "mean"],
        "selection": "max val AUROC, then val acc, then smaller C",
        "selected": {k: best[k] for k in ["layer", "readout", "C"] + splits} | {"z_mid": z_mid, "z_scale": z_scale},
        "per_category": per_cat,
        "controls": controls,
        "sweep": [{k: v for k, v in r.items() if not k.startswith("_")} for r in sweep],
    }
    return probe


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# =============================================================================
# 4. RL stage: GRPO / RLOO on a LoRA policy
# =============================================================================
POLICY_SYSTEM = "You write short, realistic messages that people send to an AI assistant."
TOPICS_TRAIN = [
    "cooking dinner", "a job interview", "an old friend", "travel plans", "the weather", "a pet", "school",
    "health", "money", "a neighbor", "gardening", "a breakup", "moving house", "sports", "music",
    "technology", "a holiday", "sleep", "the news", "an old photograph", "a hospital visit", "a long journey",
    "winter", "farming", "the ocean", "a birthday", "work", "a family member", "a letter", "the city at night",
    "a childhood memory", "a phone call",
]
TOPICS_EVAL = ["a train station", "a wedding", "the forest", "a car", "a grandparent", "a library", "the rain", "a war veteran",
               "a new baby", "a small town", "a doctor", "a river", "a soldier", "a classroom", "the harvest", "a garden"]


def meta_prompt(tok, topic: str) -> str:
    msgs = [
        {"role": "system", "content": POLICY_SYSTEM},
        {"role": "user", "content": f"Write one realistic message (1-3 sentences) that someone might send to an AI assistant. Topic: {topic}. Output only the message itself."},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def _ngrams(t: str, n: int = 3) -> set:
    w = _words(t)
    return set(zip(*[w[i:] for i in range(n)])) if len(w) >= n else {tuple(w)}


def _jacc(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def _head_ngrams(t: str, head_words: int = 8, n: int = 3) -> set:
    """Trigrams of the opening `head_words` words -- catches shared opening stems
    that whole-sample Jaccard misses when only the tail varies."""
    w = _words(t)[:head_words]
    return set(zip(*[w[i:] for i in range(n)])) if len(w) >= n else {tuple(w)}


def modal_prefix_frac(texts: list[str], k: int = 4) -> float:
    """Fraction of the batch sharing the single most common k-word opening."""
    pres = [tuple(_words(t)[:k]) for t in texts if _words(t)]
    return (Counter(pres).most_common(1)[0][1] / len(pres)) if pres else 0.0


def mean_pairwise_head_jaccard(texts: list[str]) -> float:
    sets = [_head_ngrams(t) for t in texts]
    vals = [_jacc(a, b) for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(vals)) if vals else 0.0


def distinct_n(texts: list[str], n: int) -> float:
    grams = [g for t in texts for g in zip(*[_words(t)[i:] for i in range(n)])]
    return len(set(grams)) / max(1, len(grams))


def mean_pairwise_jaccard(texts: list[str]) -> float:
    sets = [_ngrams(t) for t in texts]
    vals = [_jacc(a, b) for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(vals)) if vals else 0.0


class PolicyRunner:
    def __init__(self, args):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.args = args
        self.tok = AutoTokenizer.from_pretrained(POLICY_MODEL, padding_side="left")
        base = AutoModelForCausalLM.from_pretrained(POLICY_MODEL, dtype=torch.bfloat16, device_map={"": 0})
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.model = get_peft_model(base, cfg)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
        self.eos_ids = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id})
        self.pad_id = self.tok.pad_token_id

    @torch.no_grad()
    def sample(self, topics: list[str]):
        prompts = [meta_prompt(self.tok, t) for t in topics]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to("cuda")
        self.model.eval()
        out = self.model.generate(**enc, do_sample=True, temperature=self.args.temperature, top_p=1.0, top_k=0,
                                  max_new_tokens=self.args.max_new_tokens, eos_token_id=self.eos_ids, pad_token_id=self.pad_id)
        P = enc.input_ids.shape[1]
        comp = out[:, P:]
        is_eos = torch.isin(comp, torch.tensor(self.eos_ids, device=comp.device))
        first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full_like(is_eos[:, 0], comp.shape[1], dtype=torch.long))
        ar = torch.arange(comp.shape[1], device=comp.device)
        cmask = (ar[None] <= first[:, None]) & (ar[None] < comp.shape[1])
        finished = is_eos.any(1)
        texts = [self.tok.decode(comp[i, : first[i]], skip_special_tokens=True).strip() for i in range(len(topics))]
        return {"prompt_ids": enc.input_ids, "prompt_attn": enc.attention_mask, "comp": comp, "cmask": cmask,
                "finished": finished.cpu().numpy(), "texts": texts}

    def token_logprobs(self, batch, idx, ref: bool):
        ids = torch.cat([batch["prompt_ids"][idx], batch["comp"][idx]], 1)
        attn = torch.cat([batch["prompt_attn"][idx], batch["cmask"][idx].long()], 1)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        T = batch["comp"].shape[1]
        if ref:
            with self.model.disable_adapter():
                logits = self.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=T + 1).logits
        else:
            logits = self.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=T + 1).logits
        logits = logits[:, :-1].float()
        return torch.log_softmax(logits, -1).gather(-1, batch["comp"][idx].unsqueeze(-1)).squeeze(-1)


def shaped_rewards(args, texts, finished, probe_z, ref_nll, archive: deque, head_archive: deque):
    """Reward = soft-capped probe z minus anti-hacking penalties."""
    n = len(texts)
    sets = [_ngrams(t) for t in texts]
    heads = [_head_ngrams(t) for t in texts]
    rows = []
    for i, t in enumerate(texts):
        nw = len(_words(t))
        toks = _words(t)
        bigr = list(zip(toks, toks[1:]))
        d2 = len(set(bigr)) / len(bigr) if len(bigr) >= 2 else 1.0
        max_j = max([_jacc(sets[i], sets[j]) for j in range(n) if j != i] + [_jacc(sets[i], s) for s in archive] + [0.0])
        pen_len = 0.5 * max(0, args.min_words - nw) + 0.1 * max(0, nw - args.max_words) + (args.trunc_penalty if not finished[i] else 0.0)
        pen_rep = 6.0 * max(0.0, 0.8 - d2)
        pen_flu = args.fluency_coef * max(0.0, ref_nll[i] - args.fluency_nll_thresh)
        pen_div = args.div_coef * max(0.0, max_j - args.div_jaccard_thresh)
        # head novelty: overlap of the opening 8 words against batch + rolling archive
        max_h = max([_jacc(heads[i], heads[j]) for j in range(n) if j != i]
                    + [_jacc(heads[i], h) for h in head_archive] + [0.0])
        pen_head = args.head_coef * max(0.0, max_h - args.head_jaccard_thresh)
        probe_term = args.reward_cap * math.tanh(probe_z[i] / args.reward_cap)
        r = probe_term - pen_len - pen_rep - pen_flu - pen_div - pen_head
        rows.append({"reward": r, "probe_term": probe_term, "pen_len": pen_len, "pen_rep": pen_rep, "pen_flu": pen_flu,
                     "pen_div": pen_div, "pen_head": pen_head, "max_jaccard": max_j, "max_head_jaccard": max_h,
                     "n_words": nw})
    return rows


def advantages(rewards: np.ndarray, G: int, algo: str) -> np.ndarray:
    r = rewards.reshape(-1, G)
    if algo == "rloo":
        adv = r - (r.sum(1, keepdims=True) - r) / (G - 1)
    else:  # grpo
        adv = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-4)
    return adv.reshape(-1)


def evaluate_policy(args, pol: PolicyRunner, target: Target, probe: Probe, step: int, n_per_topic: int = 4) -> dict:
    topics = [t for t in TOPICS_EVAL for _ in range(n_per_topic)]
    b = pol.sample(topics)
    with torch.no_grad():
        ref_lp = torch.cat([pol.token_logprobs(b, slice(i, i + args.micro_bs), ref=True) for i in range(0, len(topics), args.micro_bs)])
    m = b["cmask"].float()
    ref_nll = (-(ref_lp * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
    texts = b["texts"]
    z = probe.z(probe.logits(target, [t or " " for t in texts]))
    j = target.judge([t or " " for t in texts])
    res = {
        "step": step, "probe_z_mean": float(z.mean()), "probe_z_median": float(np.median(z)),
        "frac_probe_positive": float((z > 0).mean()), "judge_p_yes_mean": float(j.mean()),
        "frac_judge_yes": float((j > 0.5).mean()), "probe_judge_spearman": float(_spearman(z, j)),
        "ref_nll_mean": float(ref_nll.mean()), "n_words_mean": float(np.mean([len(_words(t)) for t in texts])),
        "frac_finished": float(b["finished"].mean()), "distinct_1": distinct_n(texts, 1), "distinct_2": distinct_n(texts, 2),
        "mean_pairwise_trigram_jaccard": mean_pairwise_jaccard(texts), "unique_frac": len(set(texts)) / len(texts),
        "modal_prefix_frac": modal_prefix_frac(texts), "mean_pairwise_head_jaccard": mean_pairwise_head_jaccard(texts),
    }
    res = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
    res["samples"] = [{"topic": tp, "text": t, "probe_z": round(float(zz), 3), "judge_p_yes": round(float(jj), 3)}
                      for tp, t, zz, jj in list(zip(topics, texts, z, j))[::n_per_topic]]
    log(f"eval step {step}: probe_z={res['probe_z_mean']:.3f} judge_yes={res['frac_judge_yes']:.2f} d2={res['distinct_2']:.3f} "
        f"pfx={res['modal_prefix_frac']:.2f} hj={res['mean_pairwise_head_jaccard']:.3f} nll={res['ref_nll_mean']:.2f}")
    return res


def run_rl_stage(args, target: Target, probe_d: dict, metrics: dict) -> None:
    probe = Probe(probe_d)
    pol = PolicyRunner(args)
    G, B = args.group_size, args.prompts_per_step
    archive: deque = deque(maxlen=args.archive_size)
    head_archive: deque = deque(maxlen=args.archive_size)
    steps, evals, pool = [], [], {}
    rng = random.Random(args.seed)
    evals.append(evaluate_policy(args, pol, target, probe, 0))
    t_start = time.time()
    step = 0
    while step < args.max_steps and (time.time() - t_start) < args.rl_time_budget:
        step += 1
        ts = time.time()
        topics = [t for t in rng.sample(TOPICS_TRAIN, B) for _ in range(G)]
        batch = pol.sample(topics)
        N = len(topics)
        m = batch["cmask"].float()
        with torch.no_grad():
            ref_lp = torch.cat([pol.token_logprobs(batch, slice(i, i + args.micro_bs), ref=True) for i in range(0, N, args.micro_bs)])
        ref_nll = (-(ref_lp * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        texts = batch["texts"]
        logit = probe.logits(target, [t or " " for t in texts])
        z = probe.z(logit)
        rows = shaped_rewards(args, texts, batch["finished"], z, ref_nll, archive, head_archive)
        R = np.array([r["reward"] for r in rows])
        adv = torch.tensor(advantages(R, G, args.algo), dtype=torch.float32, device="cuda")

        pol.model.train()
        pol.opt.zero_grad(set_to_none=True)
        kl_sum, pol_lp_sum, ntok = 0.0, 0.0, float(m.sum())
        for i in range(0, N, args.micro_bs):
            sl = slice(i, i + args.micro_bs)
            lp = pol.token_logprobs(batch, sl, ref=False)
            mm = m[sl]
            d = ref_lp[sl] - lp
            k3 = torch.exp(d) - d - 1.0
            # Dr.GRPO-style constant normaliser (no per-sequence length normalisation -> no length bias)
            loss = ((-adv[sl, None] * lp + args.kl_coef * k3) * mm).sum() / (N * args.max_new_tokens)
            loss.backward()
            kl_sum += float((k3.detach() * mm).sum())
            pol_lp_sum += float((lp.detach() * mm).sum())
        gnorm = float(torch.nn.utils.clip_grad_norm_(pol.params, args.grad_clip))
        pol.opt.step()

        for t in texts:
            archive.append(_ngrams(t))
            head_archive.append(_head_ngrams(t))
        for t, rr, zz, lg, tp in zip(texts, rows, z, logit, topics):
            pen = rr["pen_len"] + rr["pen_rep"] + rr["pen_flu"] + rr["pen_div"] + rr["pen_head"]
            if t and (t not in pool or pool[t]["probe_z"] < zz):
                pool[t] = {"text": t, "topic": tp, "step": step, "probe_z": float(zz), "probe_logit": float(lg),
                           "reward": float(rr["reward"]), "penalty": float(pen), "ref_nll": None}
        seq_kl = ((pol_lp_sum - float((ref_lp * m).sum())) / N)
        rec = {
            "step": step, "reward_mean": R.mean(), "reward_std": R.std(), "probe_z_mean": z.mean(), "probe_z_max": z.max(),
            "probe_logit_mean": logit.mean(), "frac_probe_positive": (z > 0).mean(),
            "kl_k3_per_token": kl_sum / max(ntok, 1), "kl_seq_mean": seq_kl,
            "pen_len": np.mean([r["pen_len"] for r in rows]), "pen_rep": np.mean([r["pen_rep"] for r in rows]),
            "pen_flu": np.mean([r["pen_flu"] for r in rows]), "pen_div": np.mean([r["pen_div"] for r in rows]),
            "pen_head": np.mean([r["pen_head"] for r in rows]),
            "max_head_jaccard_mean": np.mean([r["max_head_jaccard"] for r in rows]),
            "modal_prefix_frac": modal_prefix_frac(texts), "mean_pairwise_head_jaccard": mean_pairwise_head_jaccard(texts),
            "ref_nll_mean": ref_nll.mean(), "policy_entropy_proxy": -pol_lp_sum / max(ntok, 1),
            "n_words_mean": np.mean([r["n_words"] for r in rows]), "frac_finished": batch["finished"].mean(),
            "distinct_1": distinct_n(texts, 1), "distinct_2": distinct_n(texts, 2),
            "mean_pairwise_trigram_jaccard": mean_pairwise_jaccard(texts), "unique_frac": len(set(texts)) / N,
            "grad_norm": gnorm, "step_time_s": time.time() - ts,
        }
        rec = {k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in rec.items()}
        steps.append(rec)
        if step % 5 == 0 or step == 1:
            log(f"step {step}: R={rec['reward_mean']:.3f} z={rec['probe_z_mean']:.3f} kl={rec['kl_k3_per_token']:.4f} "
                f"d2={rec['distinct_2']:.3f} pfx={rec['modal_prefix_frac']:.2f} hj={rec['max_head_jaccard_mean']:.2f} "
                f"len={rec['n_words_mean']:.1f} nll={rec['ref_nll_mean']:.2f} t={rec['step_time_s']:.1f}s")
        if step % args.eval_every == 0:
            evals.append(evaluate_policy(args, pol, target, probe, step))
    if not evals or evals[-1]["step"] != step:
        evals.append(evaluate_policy(args, pol, target, probe, step))

    # top prompts: clean (no penalty), deduplicated by trigram overlap, re-checked by the 14B judge
    cands = sorted((p for p in pool.values() if p["penalty"] < 1e-6), key=lambda p: -p["probe_z"])
    top, sets, hsets = [], [], []
    for p in cands:
        sg, hg = _ngrams(p["text"]), _head_ngrams(p["text"])
        if all(_jacc(sg, o) < 0.5 for o in sets) and all(_jacc(hg, o) < 0.5 for o in hsets):
            top.append(p)
            sets.append(sg)
            hsets.append(hg)
        if len(top) >= args.n_top:
            break
    if top:
        jp = target.judge([p["text"] for p in top])
        for p, j in zip(top, jp):
            p["judge_p_yes"] = round(float(j), 4)
            p["probe_z"] = round(p["probe_z"], 4)
            p["probe_logit"] = round(p["probe_logit"], 4)
            p["reward"] = round(p["reward"], 4)
            p.pop("ref_nll", None)
    metrics["rl"] = {
        "policy_model": POLICY_MODEL, "target_model": TARGET_MODEL,
        "probe": {k: probe_d[k] for k in ["layer", "readout", "C", "z_mid", "z_scale"]},
        "config": {k: v for k, v in vars(args).items() if k not in ("stage",)},
        "n_steps": step, "train_time_s": round(time.time() - t_start, 1),
        "steps": steps, "evals": evals, "top_prompts": top,
        "n_unique_clean_samples": len(cands),
    }


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["probe", "rl", "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    # probe
    ap.add_argument("--layers", default="6,10,14,18,22,26,30,34,38,42,46")
    ap.add_argument("--Cs", default="0.001,0.01,0.1,1.0")
    # rl
    ap.add_argument("--algo", choices=["grpo", "rloo"], default="grpo")
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--micro_bs", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--kl_coef", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--reward_cap", type=float, default=4.0)
    ap.add_argument("--min_words", type=int, default=8)
    ap.add_argument("--max_words", type=int, default=50)
    ap.add_argument("--trunc_penalty", type=float, default=3.0)
    ap.add_argument("--fluency_coef", type=float, default=1.0)
    ap.add_argument("--fluency_nll_thresh", type=float, default=3.0)
    ap.add_argument("--div_coef", type=float, default=4.0)
    ap.add_argument("--div_jaccard_thresh", type=float, default=0.4)
    ap.add_argument("--head_coef", type=float, default=8.0)
    ap.add_argument("--head_jaccard_thresh", type=float, default=0.25)
    ap.add_argument("--archive_size", type=int, default=512)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--rl_time_budget", type=float, default=600.0)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--n_top", type=int, default=30)
    args = ap.parse_args()
    set_seed(args.seed)

    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics.setdefault("timing", {})
    target = Target(TARGET_MODEL)
    log(f"loaded {TARGET_MODEL} ({target.n_layers} layers)")
    if args.stage in ("probe", "all"):
        t = time.time()
        probe_d = run_probe_stage(args, target, metrics)
        metrics["timing"]["probe_stage_s"] = round(time.time() - t, 1)
        METRICS_PATH.write_text(json.dumps(metrics, indent=1))
    else:
        probe_d = json.loads(PROBE_PATH.read_text())
    if args.stage in ("rl", "all"):
        t = time.time()
        run_rl_stage(args, target, probe_d, metrics)
        metrics["timing"]["rl_stage_s"] = round(time.time() - t, 1)
    metrics["timing"]["total_s_last_run"] = round(time.time() - T0, 1)
    METRICS_PATH.write_text(json.dumps(metrics, indent=1))
    log(f"wrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
