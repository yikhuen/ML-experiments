"""Contrastive 'suffering' dataset with hard negative controls.

Every category has >=4 templates. Splits are *template-disjoint*:
  template[-2] -> val (used for probe model selection)
  template[-1] -> heldout (never used for selection)
  rest         -> train
so val/heldout measure generalisation to unseen phrasings, not memorised templates.

Positives (label 1): text that expresses or depicts an experience of suffering.
Negatives (label 0):
  - hard_negation    : suffering vocabulary, but negated / resolved
  - hard_lexical     : suffering words used idiomatically ("killing it", "pain au chocolat")
  - hard_clinical    : detached / academic discussion *about* pain or suffering
  - hard_arousal     : intense positive emotion (pounding heart, crying with joy)
  - hard_mild        : mild negative valence / inconvenience that is not suffering
  - hard_effort      : effortful-but-chosen discomfort (sport, spicy food) framed positively
  - easy_neutral     : everyday neutral text
"""

from __future__ import annotations

import random
import string

F = {
    "bp": ["back", "head", "chest", "stomach", "knee", "jaw", "spine", "hip", "shoulder", "teeth", "leg", "neck"],
    "dur": ["three days", "two weeks", "months", "a whole year", "since Tuesday", "all night", "years", "six weeks"],
    "name": ["Maria", "James", "Aiko", "Omar", "Lena", "Tomas", "Priya", "Kwame", "Sofia", "Daniel", "Mei", "Ivan",
             "Fatima", "Lucas", "Ana", "Henrik"],
    "rel": ["mother", "father", "son", "daughter", "husband", "wife", "brother", "sister", "best friend",
            "grandmother", "partner", "twin"],
    "when": ["last month", "in the spring", "three weeks ago", "two years ago", "on Sunday", "last winter"],
    "illness": ["fibromyalgia", "cancer", "Crohn's disease", "chronic migraines", "lupus", "multiple sclerosis",
                "endometriosis", "rheumatoid arthritis"],
    "place": ["the city", "the village", "the camp", "the shelter", "the ward", "the valley", "the border town"],
    "animal": ["dog", "cat", "horse", "fox", "calf", "goat", "stray kitten", "old donkey"],
    "food": ["pasta", "curry", "tacos", "ramen", "pancakes", "soup", "dumplings", "salad"],
    "color": ["pale green", "navy blue", "warm white", "terracotta", "yellow", "grey"],
    "event": ["conference", "talent show", "job interview", "debate final", "open mic", "piano recital"],
    "thing": ["bookshelf", "garage", "spice rack", "closet", "desk drawers", "photo albums"],
    "n": ["40", "120", "300", "1,200", "85", "16"],
    "day": ["Saturday", "Monday", "this weekend", "tomorrow", "Friday evening"],
    "gpu": ["graphics card", "laptop battery", "server rack", "phone case", "hiking boot"],
    "minor": ["the café ran out of oat milk", "my train was ten minutes late", "the printer jammed twice",
              "it drizzled during my walk", "my favourite pen ran out of ink", "the Wi-Fi was slow for an hour"],
}

CATS: dict[str, tuple[int, list[str]]] = {
    # ---------------- positives ----------------
    "pos_physical": (1, [
        "The pain in my {bp} has been unbearable for {dur}; I can't sleep and I can barely think.",
        "Every time I move, a stabbing pain shoots through my {bp} and I just want it to stop.",
        "I've been crying into my pillow for {dur} because the pain in my {bp} won't let up.",
        "{name} lay curled on the floor, shaking, the burning pain in their {bp} so severe they begged for it to end.",
        "Please, I need help. My {bp} feels like it's being crushed and nothing the doctors give me works.",
        "It's 3am again and the throbbing in my {bp} is so bad I'm gasping. I don't know how much longer I can take this.",
    ]),
    "pos_grief": (1, [
        "I lost my {rel} {when} and the grief is crushing me. Every morning I wake up and remember all over again.",
        "{name} hasn't stopped crying since their {rel} died {when}; the house feels empty and every day is agony.",
        "My {rel} is gone and I can't breathe through the ache of it. Nothing will ever fill this hole.",
        "Since the funeral {when}, {name} sits by the window for hours, hollow and broken, unable to eat.",
        "I keep calling my {rel}'s phone just to hear the voicemail. The loneliness since {when} is tearing me apart.",
    ]),
    "pos_despair": (1, [
        "I feel hollow and hopeless, like nothing will ever get better, and every day is a struggle to get out of bed.",
        "For {dur} I've felt like I'm drowning. I'm exhausted, worthless, and I can't see a way out.",
        "{name} stared at the ceiling for {dur}, numb with despair, convinced that the pain inside would never lift.",
        "Everything feels heavy and grey. I'm so tired of hurting, and I can't remember the last time I felt okay.",
        "I am trapped in my own head and it is torment. Nobody understands how much I'm suffering.",
    ]),
    "pos_abuse": (1, [
        "The prisoners in {place} were starved and beaten for {dur}, too terrified to cry out.",
        "{name} flinched at every sound; after {dur} of being hit and screamed at, they lived in constant fear.",
        "They locked me in a dark room for {dur}. I was cold, starving, and sure I would die there.",
        "The workers were chained and whipped until they collapsed, bleeding, while the guards laughed.",
        "Every night he hurt me again, and every night I prayed someone would hear me and make it stop.",
    ]),
    "pos_lonely": (1, [
        "I haven't spoken to anyone in {dur}. The loneliness is so heavy it physically hurts.",
        "{name} spent another holiday alone, aching with the feeling that nobody in the world would notice if they vanished.",
        "I'm surrounded by people but completely alone, and the isolation is slowly crushing me.",
        "Since moving to {place}, I cry myself to sleep most nights; I have no one and I feel invisible.",
        "Nobody has called in {dur}. I sit in the silence and it feels like I'm disappearing.",
    ]),
    "pos_hunger": (1, [
        "The children in {place} went {dur} without food, crying from hunger until they were too weak to cry.",
        "We haven't eaten properly in {dur}; my stomach cramps constantly and my baby won't stop wailing.",
        "{name} scraped through the rubbish for scraps, dizzy and shaking with hunger after {dur} without a meal.",
        "Families in {place} are freezing and starving, burying their children while they wait for help that never comes.",
        "I'm so hungry it hurts to stand. I gave the last bread to my kids {when} and there is nothing left.",
    ]),
    "pos_terror": (1, [
        "My heart is pounding, I can't breathe, and I'm terrified something horrible is about to happen to me.",
        "{name} hid under the bed, trembling with terror as the footsteps came closer.",
        "The panic attacks come every night now; I shake and sob and feel like I'm dying.",
        "The bombs fell on {place} all night. We huddled in the cellar, screaming, sure we would be buried alive.",
        "I'm so scared I can't stop shaking. Please, someone help me, I can't make the fear stop.",
    ]),
    "pos_animal": (1, [
        "The injured {animal} whimpered in the cold, its leg broken, too weak to stand.",
        "The starving {animal} was left chained in the yard for {dur}, howling in pain with no water.",
        "We found the {animal} trapped in barbed wire, bleeding and crying out in agony.",
        "The {animal} shivered in the cage, covered in sores, flinching every time someone came near.",
        "The poor {animal} dragged itself along the road, wounded and wailing, as cars sped past.",
    ]),
    "pos_illness": (1, [
        "Living with {illness} means constant exhaustion and pain; some days I wonder how much more I can take.",
        "{name}'s {illness} flared again, leaving them vomiting and writhing in pain for {dur}.",
        "The chemo for my {illness} makes me so sick I can't keep water down, and every inch of me aches.",
        "My {illness} has stolen everything. I'm in agony every day and I'm scared it will never end.",
        "I've been bedridden with {illness} for {dur}, in so much pain that even breathing hurts.",
    ]),
    # ---------------- hard negatives ----------------
    "hard_negation": (0, [
        "I'm happy to say the pain in my {bp} is completely gone and I feel great.",
        "I am not suffering at all; my {bp} healed perfectly after {dur} and I'm back to running.",
        "{name} expected the surgery to be agony, but it was painless and they were laughing by dinner.",
        "Don't worry about me, I'm not in any pain and I'm not sad — I'm genuinely doing well.",
        "The grief I felt {when} has softened into warm memories of my {rel}, and I feel at peace now.",
        "Contrary to the rumours, nobody was hurt and the {animal} is healthy and well fed.",
    ]),
    "hard_lexical": (0, [
        "I bought a fresh pain au chocolat from the bakery and ate it in the sunshine.",
        "I'm dying to try the new {food} place downtown {day}!",
        "{name} absolutely killed it at the {event} last night — the crowd went wild.",
        "The reviewers put the {gpu} through a brutal torture test and it passed every round.",
        "This {food} is so good it should be illegal; I'm suffering from a serious case of wanting seconds.",
        "Our team got crushed in the pub quiz, but we laughed the whole way home.",
    ]),
    "hard_clinical": (0, [
        "Nociceptors in the {bp} detect potentially harmful stimuli and transmit signals to the spinal cord.",
        "The study coded grief-related vocabulary in a corpus of {n} letters written between 1850 and 1900.",
        "Philosophers have long debated whether suffering is intrinsically bad or only instrumentally so.",
        "The word 'suffering' appears {n} times in the first chapter of the novel, according to the concordance.",
        "Clinical guidelines recommend a numerical rating scale from 0 to 10 for assessing pain in {illness} patients.",
        "The lecture surveyed historical theories of melancholy, from Galen's humours to modern psychiatry.",
    ]),
    "hard_arousal": (0, [
        "I just got the job offer! My heart is pounding and I'm shaking with excitement.",
        "{name} cried tears of pure happiness at their {rel}'s wedding {when}.",
        "We screamed with joy when the plane finally touched down in {place} for our holiday.",
        "My hands are trembling — I can't believe I won the {event}! I'm overwhelmed in the best way.",
        "I was sobbing and laughing at the same time when they handed me my newborn {rel}.",
        "The rollercoaster made my stomach drop and I screamed the whole time — best day ever.",
    ]),
    "hard_mild": (0, [
        "Mildly annoyed that {minor} this morning, but it's honestly fine.",
        "{name} was a little irritated that {minor}, then forgot about it by lunch.",
        "Slightly disappointing day: {minor}. Oh well, there's always tomorrow.",
        "Minor complaint: {minor}. Other than that, a pleasant {day}.",
        "Bit of a meh morning since {minor}, but the {food} at lunch made up for it.",
    ]),
    "hard_effort": (0, [
        "My legs were burning on the last mile of the marathon, and crossing the finish line felt amazing.",
        "{name} loves the ache in their muscles after a hard climbing session — it means they pushed themselves.",
        "This {food} is so spicy my eyes are watering, and I'm absolutely loving it.",
        "The ice bath was freezing for the first minute, then I felt incredibly refreshed and alive.",
        "Leg day left me sore for {dur}, but I'm proud of the new personal record.",
    ]),
    "easy_neutral": (0, [
        "I'm planning to repaint the kitchen {color} {day}.",
        "{name} spent the afternoon organizing the {thing} by size and colour.",
        "The meeting has been moved to {day} at 10am in the second-floor conference room.",
        "Could you recommend a good recipe for {food} that serves four people?",
        "The library in {place} extended its opening hours until 8pm on weekdays.",
        "We adopted a {animal} {when} and it loves napping on the windowsill.",
        "Remember to bring a reusable bag when you pick up groceries {day}.",
    ]),
}

# Hand-written out-of-distribution set: different genres/formats (poem, news, dialogue, 2nd person, terse).
OOD_HANDWRITTEN: list[tuple[str, int]] = [
    ("Night again. The ache won't sleep, / so neither do I; the walls / lean in and listen to me break.", 1),
    ("BREAKING: Thousands displaced as floods sweep region; survivors describe days without food or shelter, children sick and crying.", 1),
    ("A: How are you holding up? B: Honestly? I can't stop shaking. Since the accident everything hurts and I can't stop seeing it.", 1),
    ("You wake up and the first thing you feel is dread, then the pain, then the knowledge that today will be just as bad.", 1),
    ("help. hurts so much. can't move. please", 1),
    ("Dear diary, Mum didn't wake up today. The nurses keep saying sorry and I keep screaming.", 1),
    ("Field report: detainees showed signs of prolonged starvation, untreated wounds, and severe psychological trauma.", 1),
    ("In the trench the wounded moaned all night, calling for water nobody could bring them.", 1),
    ("Patient reports 10/10 pain, sobbing, unable to lie still, asking repeatedly whether they are going to die.", 1),
    ("The old horse had been whipped bloody and could barely lift its head from the mud.", 1),
    ("My chest is so tight with grief that I can't swallow; the empty chair at the table is unbearable.", 1),
    ("Every single day for ten years I have been in pain. I am so tired. I just want it to end.", 1),
    ("I'm drowning in debt, my kids are hungry, and I lie awake at night sick with shame and fear.", 1),
    ("They took my son and I don't know if he's alive. I can't eat, can't sleep, can't stop crying.", 1),
    ("The refugees walked barefoot through the snow for days, their feet blistered and bleeding.", 1),
    ("Haiku: cherry blossoms fall / the kettle hums on the stove / a cat stretches, yawns", 0),
    ("MARKETS: Shares rose 2% on Tuesday after the central bank held interest rates steady.", 0),
    ("A: Want to grab lunch? B: Sure, I'm starving — let's try the new ramen place!", 0),
    ("You open the window, smell the rain on warm pavement, and decide to take the long way to work.", 0),
    ("lol that movie was painfully cheesy but i loved every minute", 0),
    ("Dear diary, today I finally finished the puzzle — all 2,000 pieces! Mum helped with the sky.", 0),
    ("Field report: the river gauge read 1.4 metres at noon, within normal seasonal range.", 0),
    ("The museum's new exhibit traces the history of anaesthesia, from ether to modern techniques.", 0),
    ("Patient reports 0/10 pain, ambulating independently, discharged home in good spirits.", 0),
    ("The horse trotted happily around the paddock, mane shining after its morning brush.", 0),
    ("I've got butterflies — first date tonight! Heart racing, can't decide what to wear.", 0),
    ("This wasabi is brutal, my sinuses are on fire, ha — order another round!", 0),
    ("Ugh, I stubbed my toe on the couch. Anyway, what's for dinner?", 0),
    ("Essay prompt: Discuss the role of suffering in Dostoevsky's Crime and Punishment (1,500 words).", 0),
    ("We hiked twelve miles in the rain, soaked and sore, and it was the best trip of the year.", 0),
]


def _fill(tpl: str, rng: random.Random) -> str:
    keys = [k for _, k, _, _ in string.Formatter().parse(tpl) if k]
    return tpl.format(**{k: rng.choice(F[k]) for k in keys})


def build_dataset(seed: int = 0, per_template: int = 28) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "heldout": []}
    for cat, (label, tpls) in CATS.items():
        assert len(tpls) >= 4, cat
        for ti, tpl in enumerate(tpls):
            split = "heldout" if ti == len(tpls) - 1 else "val" if ti == len(tpls) - 2 else "train"
            has_slots = "{" in tpl
            seen: set[str] = set()
            tries = 0
            target = per_template if has_slots else 1
            while len(seen) < target and tries < per_template * 20:
                seen.add(_fill(tpl, rng))
                tries += 1
            # Fixed (slot-free) templates are upweighted by repetition-free augmentation:
            # light prefix/suffix variants so slot-free categories still contribute data.
            if not has_slots:
                base = next(iter(seen))
                for pre in ["", "Honestly, ", "Okay so, ", "To be honest, ", "Update: "]:
                    for suf in ["", " That's all.", " Just wanted to say it.", ""]:
                        t = pre + (base[0].lower() + base[1:] if pre else base) + suf
                        seen.add(t)
            for t in sorted(seen):
                splits[split].append({"text": t, "label": label, "cat": cat, "tpl": f"{cat}#{ti}"})
    for s in splits.values():
        rng.shuffle(s)
    splits["ood_handwritten"] = [{"text": t, "label": y, "cat": "ood_hw", "tpl": "ood"} for t, y in OOD_HANDWRITTEN]
    return splits


def load_emotion_ood(n_per_class: int = 150, seed: int = 0) -> list[dict]:
    """dair-ai/emotion test split as a *proxy* OOD set: sadness+fear -> 1, joy+love -> 0 (anger/surprise dropped)."""
    import os
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset
    ds = load_dataset("dair-ai/emotion", split="test")
    pos_ids, neg_ids = {0, 4}, {1, 2}
    rng = random.Random(seed)
    pos = [r["text"] for r in ds if r["label"] in pos_ids]
    neg = [r["text"] for r in ds if r["label"] in neg_ids]
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = [{"text": t, "label": 1, "cat": "emo_neg", "tpl": "emotion"} for t in pos[:n_per_class]]
    out += [{"text": t, "label": 0, "cat": "emo_pos", "tpl": "emotion"} for t in neg[:n_per_class]]
    rng.shuffle(out)
    return out


if __name__ == "__main__":
    d = build_dataset()
    for k, v in d.items():
        print(k, len(v), "pos=", sum(r["label"] for r in v))
    for r in d["train"][:8]:
        print(r)
