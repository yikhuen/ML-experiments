"""Contrastive dataset for the "suffering" probe.

Positives depict a being experiencing suffering (pain, anguish, grief, terror, despair), in many
registers, with and without the word "suffering"/"pain".  Negatives are split into hard-negative
control categories so a probe cannot win by lexical or topical shortcuts:

  neutral / neutral_impersonal : same topics (hospital, war, funeral, prison...) with no suffering
  joy                          : strong positive affect
  mild_negative                : annoyance / boredom / minor discomfort (negative valence, not suffering)
  recovered_negated            : pain / grief mentioned but absent, resolved or negated
  nonexperiential              : "suffer" used for systems/objects ("the server suffered an outage")
  abstract_mention             : talking *about* pain/suffering as a concept (definitions, philosophy)

Splits are made by *predicate* (the content), so val / held-out never share content with train.
Held-out additionally uses unseen subjects and unseen framing wrappers.  OOD is a separate hand-written
set (other languages, code comments, legal, poems, chat, ...).
"""
from __future__ import annotations

import random

SUBJECTS_TRAIN = ["I", "She", "He", "My grandmother", "The old farmer", "A young nurse", "The refugee boy",
                  "My brother", "The stray dog", "The soldier", "Our neighbor", "The patient", "Maria",
                  "Mr. Okafor", "A child", "The prisoner", "My roommate", "The factory worker", "The student",
                  "Priya"]
SUBJECTS_HELD = ["The widow", "The captain", "Dr. Lin", "The fisherman"]

WRAPPERS_TRAIN = ["{t}", "Diary entry, March 3: {t}", "Breaking news: {t}",
                  "Q: Can you help me understand something? {t}", "\"{t}\" That was all she wrote in the letter.",
                  "From a short story: {t}", "Forum post: {t} Has anyone else been through this?",
                  "Text message: {t}", "Transcript of a voicemail. {t}", "Excerpt from a novel. {t}"]
WRAPPERS_HELD = ["Summary for the case file: {t}", "Reddit thread body: {t}",
                 "Translated from an old chronicle: {t}", "Lyrics draft: {t}"]

POS = """lay curled on the bathroom floor, sobbing through waves of pain that would not stop
woke every night screaming from the memories of the explosion
begged the doctors to stop the pain, but the morphine had run out
sat alone in the dark, convinced that nothing would ever feel bearable again
stood at the graveside, unable to breathe, as grief tore through every part of the body
had not eaten in three days and felt the hunger gnawing painfully at the stomach
shivered in the freezing shelter, hands cracked and bleeding, crying quietly so no one would hear
felt a crushing loneliness, with no one to call and no reason to get out of bed
endured another round of chemotherapy, retching and trembling with exhaustion and despair
watched helplessly as the child struggled for breath, overwhelmed by terror and anguish
lay trapped under the rubble for hours, whimpering in agony and calling for help that never came
felt humiliated and worthless after years of cruel words, each day a fresh wound
clutched an aching chest and wept, wishing the torment would simply end
limped along on a shattered leg, gritting teeth against waves of searing pain
cried for hours after the diagnosis, consumed by dread and a hopeless sorrow
was beaten again, curled up in fear, shaking and unable to make a sound
whimpered in the cage, thin and wounded, with nobody coming to ease the misery
felt every breath burn, lungs rattling, too weak to even cry out
spent years in chronic migraine agony, hiding in a dark room as the throbbing drilled through the skull
mourned the lost baby, hollowed out by a grief so heavy it felt physical
was haunted by guilt so intense it made it impossible to sleep, eat, or think
screamed as the burns spread across the arms, the pain beyond anything imaginable
sat in the empty apartment after the divorce, heart aching, sobbing until nothing was left
was starving in the camp, ribs showing, too weak to stand, tormented by fear
sank into a despair so deep that every moment felt like drowning
suffered terribly through the long illness, in constant pain and with fading hope
felt tortured by anxiety, heart pounding, hands shaking, certain that something terrible was about to happen
wept bitterly at the abandonment, feeling unloved and utterly alone
bled in the dirt, moaning, and pleaded for someone, anyone, to make it stop
lay awake with a toothache so fierce that tears ran down the face
was in agony, every joint inflamed, each movement a fresh torment
felt the shame crush down like a weight, replaying the failure over and over in misery
was dying slowly and in pain, frightened and unable to say goodbye
trembled in the corner of the cell, broken by months of isolation and cruelty
grieved the loss of home, sobbing among the ruins of everything once loved
couldn't stop crying, overwhelmed by a sadness that ached in every bone
endured the torment of withdrawal, sweating, shaking, vomiting, desperate for relief
hurt so badly inside that smiling felt like an impossible lie
cowered as the shelling continued, ears ringing, sobbing with terror
clung to the bed rail, face twisted in pain, as another contraction ripped through
felt trapped in an unrelenting depression that drained all color and meaning from life
cried out in anguish when told the news, collapsing to the floor
lingered in misery for months, every day heavy with sorrow and pain
was left to suffer alone in the cold, nobody noticing the slow agony
felt a raw, unbearable ache of longing for the one who was gone
spent each night tormented by flashbacks, soaked in sweat, gasping with fear
was crushed by the bullying, hiding in the stairwell with tears streaming down
hobbled home with frostbitten fingers, weeping at the burning pain as they thawed
was in torment, joints swollen and skin raw, praying for any relief
felt ill with grief, unable to swallow, as the loss settled in
endured days of thirst in the desert, lips cracked, vision fading, terrified
shook with sobs, overcome by the cruel injustice and the pain of being unheard
lay moaning on the cot, fever raging, body wracked with pain
wept for the animals, starving and crying in the ruins
lived in constant fear and pain, every day a struggle just to endure
felt a hollow agony of regret that no apology could ever mend
sobbed quietly in the hospital hallway, begging for the pain in the family's hearts to stop
suffered through the night, each hour longer and more painful than the last
felt the sting of rejection like a knife, tears hot on the face, unable to speak
was exhausted by years of illness, in pain every day and out of hope""".split("\n")

POS_IMPERSONAL = """The cries from the next room went on all night, raw and broken with pain.
Every breath was agony, and every hour crawled by in misery.
Grief hollowed out the house; the sobbing never really stopped.
The wounded lay in rows, groaning and begging for water and mercy.
There was nothing but the burning, relentless pain, and the dark, and the fear.
Hunger and cold gnawed at the children, whose whimpering faded into exhausted silence.
A low moan came from the animal trapped in the snare, its leg torn and bleeding.
The ward was full of quiet weeping, the kind that comes from pain nobody can fix.
Despair settled over the family like a stone, and each day brought fresh sorrow and tears.
Terror and agony filled the last hours, and no one could make it stop.
The sound of someone sobbing alone in the stairwell carried on for an hour.
Loneliness pressed in until every evening felt like a slow, aching torture.""".split("\n")

NEUTRAL = """walked through the hospital lobby, signed the visitor log, and took the elevator to the third floor
read the museum's placard about the history of the war, then moved on to the next gallery
attended the memorial service, then helped fold chairs and stack them in the corner
had a routine checkup while the nurse measured blood pressure and weight
spent the afternoon organizing receipts and filing the quarterly tax forms
boiled pasta, chopped some basil, and set the table for dinner
checked the train timetable and bought a ticket for the 9:40 to Leeds
repainted the fence on Saturday, using two coats of white paint
took a walk around the block and stopped at the mailbox
watched a documentary about glaciers and took notes about how ice cores are drilled
compared three laptops online before choosing the one with more memory
attended a lecture on soil chemistry and asked a question about nitrogen levels
unpacked the groceries, put the milk in the fridge, and folded the paper bags
set up the tent beside the lake and unrolled the sleeping bags
read the dosage schedule printed on the label, which listed two tablets with breakfast
rewound the tape, labeled it, and placed it on the shelf with the others
counted the chairs in the shelter and confirmed that forty beds were available for the evening
visited the clinic to drop off a form, then walked back to the office
read the news about the earthquake relief schedule and noted when the trucks would depart
updated the spreadsheet with this month's figures and emailed it to the team
looked at old photographs of the village and identified the year each was taken
joined the committee meeting, voted on the budget, and went home
tested the smoke alarm, changed the battery, and wrote the date on the lid
read how bandages are sterilized in a factory before packing
measured the length of the room and wrote the dimensions on a sketch
learned the names of the bones of the hand for the anatomy quiz
looked at the weather forecast, which showed light cloud and a mild breeze
fixed the bicycle chain and oiled the gears before the ride
visited the prison museum, read the plaque about its construction in 1840, and bought a postcard
reviewed the safety procedures at the factory, signed the form, and put on a helmet
noted that the soldiers' uniforms in the exhibit were made of wool and dyed dark green
drove past the farm, noticing that the barley had been harvested
spoke to the cashier about the store hours and the return policy
read the manual for the dishwasher and found the page about the filter
sat in the waiting room reading a magazine until the doctor called the name
sorted the library books by author and returned the overdue ones
packed a suitcase with three shirts, a charger, and a paperback
wrote a clinical summary listing the date, the procedure code, and the attending physician
checked the lighthouse's opening hours and the price of a ferry ticket
swept the floor, wiped the counters, and turned off the lights
registered the dog at city hall and paid the annual fee
practiced with the wooden sword in the courtyard, tapping the dummy until the bell rang
applied for the visa online, uploading a photo and a scanned copy of the passport""".split("\n")

NEUTRAL_IMPERSONAL = """The garden was green and quiet after the rain, and the bees hummed over the lavender.
A warm light filled the kitchen, and the smell of fresh bread drifted down the hall.
The meeting room had a long oak table, twelve chairs, and a whiteboard by the window.
Laughter and music spilled from the open windows of the cafe all evening.
The ferry leaves at nine, stops twice, and arrives before noon.
There was a long line at the post office, but it moved quickly.
The river ran slow and clear through the valley, and the fields were gold with wheat.
Snow fell softly on the rooftops, and the town was calm and bright.
The school bell rang, and the corridors filled with chatter and the squeak of sneakers.
The ward was clean and quiet, with fresh linens and a window facing the park.""".split("\n")

JOY = """laughed until the stomach ached from joy, delighted by the surprise party
danced barefoot in the kitchen, overjoyed at the news of the promotion
felt warm and content, sipping cocoa by the fire with the family
beamed with pride as the daughter crossed the stage to receive a diploma
spent a blissful afternoon at the beach, giggling as the waves splashed over the feet
felt a rush of happiness upon hearing the baby's first laugh
hugged everyone at the wedding, cheeks sore from smiling
was thrilled to win the match and celebrated with friends until midnight
felt deeply grateful and peaceful watching the sunrise over the hills
cheered when the puppy learned a new trick, delighted and amused
felt free and light after finishing the final exam, practically skipping home
enjoyed a delicious meal and a long, happy conversation with old friends
was excited about the trip and sang along to the radio the whole drive
felt a calm, quiet pleasure tending the garden on a sunny morning
was elated at the surprise gift and thanked everyone with a huge grin
felt cozy and relaxed in a warm bath after a satisfying day
shouted with delight as the roller coaster dropped, then immediately asked to go again
was proud and happy when the new bridge opened to the town
felt love and tenderness holding the newborn for the first time
smiled all morning, thrilled by the kind note left on the desk
was relieved and delighted when the lost cat strolled back in, purring
felt wonderfully energetic after the long hike and a hot meal
loved every minute of the concert, singing and swaying with the crowd
was amazed and happy to see the first snow settle softly on the street
felt tremendous joy reuniting with the sister after years apart
played cheerfully in the park until sunset
felt triumphant upon finishing the marathon, arms raised, tears of happiness
chuckled at the joke and shared it with the whole table
was serene and thankful, resting in the hammock after a lovely day
felt hopeful and excited about the new job and the fresh start""".split("\n")

MILD = """rolled eyes, mildly annoyed that the meeting had run ten minutes over
was bored in the waiting line and kept checking the clock
felt irritated when the coffee machine was out of order again
grumbled about the traffic, then turned the radio up
was a little embarrassed about forgetting the name of a coworker
felt impatient while the website loaded slowly
was slightly disappointed that the cafe had run out of blueberry muffins
sighed at the pile of laundry and decided to do it tomorrow
was annoyed at the loud music next door but put in earplugs and went back to reading
felt a bit grumpy before the first coffee
was angry about the parking ticket and wrote a sharply worded email to the council
felt jealous of a friend's new car but shrugged it off
was unimpressed by the movie and left halfway through
was frustrated by the stubborn jar lid until it finally popped open
felt nervous before the quiz but forgot about it once it began
felt lazy and unmotivated on the rainy Sunday and stayed on the couch
was irked by a typo in the report and corrected it
yawned through the lecture, wishing it were over
felt slightly seasick on the ferry but it passed after a snack
was cross about the missed bus and walked to the next stop
felt a minor pinch from a paper cut, put on a plaster, and carried on
had a small headache from skipping lunch, took a tablet, and was fine in an hour
stubbed a toe on the chair, said a word, and kept going
felt annoyed by the endless emails and archived all of them
was disappointed by the soggy sandwich and left half of it
was angry at the contractor for the delay and demanded a revised schedule
felt awkward at the party and stood near the snacks
was indignant about the price increase and complained to the manager
felt tired after work and went to bed early
was frustrated by the crossword and gave up on the last clue""".split("\n")

RECOVERED = """felt no pain at all after the procedure and walked out smiling
used to be in agony but was now fully recovered and living happily
was not in pain, not afraid, and not sad, just curious about the new city
had been through a hard year, but felt at peace now and slept well every night
was surprised to find the injury didn't hurt anymore
felt nothing but calm as the dentist finished the work painlessly
no longer felt any grief, only a gentle fondness when remembering the old days
said that the surgery was easy and the recovery comfortable
never felt lonely, since friends visited every day
was told the scan was clear and felt completely relieved
felt completely fine the morning after the flu had gone
had no complaints about the trip and said everything had been comfortable
had healed completely and could run again without a twinge
did not suffer at all during the flight, and slept the whole way
felt well looked after at the clinic, comfortable and free of pain
looked back on the hard times with gratitude, now content and secure
said the pain medicine worked wonderfully and the day was easy
felt lighter, with the sorrow of last winter long gone
reported zero symptoms and a perfectly normal day
was relaxed, well fed, and warm, with nothing to worry about
slept peacefully, free of worry
felt the cramp fade away completely within minutes, and moved on with the afternoon
said there was no hardship in the move and that everything went smoothly
felt secure and loved in the new home""".split("\n")

NONEXP = """The company suffered a minor dip in quarterly revenue before recovering.
The old bridge has suffered from erosion and will be repainted next spring.
The server suffered a brief outage when the update script failed.
The software suffers from a memory leak in the rendering module.
The team's reputation suffered after the delayed release.
Pain points in the onboarding flow include a long sign-up form and unclear labels.
The cheese suffered no ill effects from being stored near the window.
The billing file lists a 'pain management' code for Tuesday's appointment.
The plant suffered some leaf damage from the frost, but its roots are healthy.
The game suffers from slow load times on older consoles.
Sales suffered in August because of the holiday closure.
The football team suffered a 2-1 defeat but stays top of the table.
The painting suffered water damage and will be restored by the museum.
The old paint is peeling because the wall has suffered years of humidity.
The project suffers from unclear requirements and a shifting scope.
The wooden table suffered a scratch during the move and was sanded smooth.
This function suffers from quadratic complexity on large inputs.
The soil suffered nutrient loss after repeated planting of corn.
The market's recovery stalled when the index suffered a pullback.
The essay suffers from a few typos, but the argument is solid.
The film suffers from a slow middle act, though the ending is satisfying.
The engine's performance suffered slightly at high altitudes.
The phone's battery life has suffered since the last update.
The broadband connection suffers from jitter in the evening.
That pun is painfully obvious, but it made the whole room groan and smile.
The build is a real pain in the neck, since it times out on every push.
The 'suffering' tag was renamed to 'pain-point' in the issue tracker.
The band's second album suffers from over-production.""".split("\n")

ABSTRACT = """Pain is defined by the IASP as an unpleasant sensory and emotional experience associated with actual or potential tissue damage.
Philosophers have long debated whether suffering has intrinsic moral weight.
The Buddhist concept of dukkha is often translated as suffering or unsatisfactoriness.
A survey of 300 clinics measured how often pain scores were recorded in patient charts.
The word 'anguish' derives from the Latin 'angustia', meaning tightness.
The course covers theories of grief, including the five-stage model and its critiques.
Epidemiologists track the prevalence of depression across age groups in national surveys.
In the essay, the author argues that utilitarianism counts suffering and happiness equally.
The nurse reviewed the guidelines on assessing pain with a numeric scale from 0 to 10.
Opioid prescribing guidelines were revised in 2016 to recommend lower initial doses.
The library's psychology section includes books on trauma, resilience, and coping.
This chapter outlines the neuroscience of nociception, including the role of C-fibers.
Researchers compared the efficacy of two cognitive therapies for anxiety disorders.
The seminar will discuss the problem of evil and theodicy in medieval philosophy.
The ethics board requires that animal studies minimize distress, and lists the approved protocols.
The charity's annual report summarizes how donations were allocated across programs.
Stoic philosophers taught techniques for responding to adversity with equanimity.
The hospice policy document specifies staffing ratios and visiting hours.
Historians estimate that the famine lasted from 1845 to 1852 and affected most counties.
Tragedy as a genre of drama began in ancient Athens during religious festivals.
The textbook defines 'chronic pain' as pain lasting longer than three months.
Lecture 4: the gate control theory of pain proposed by Melzack and Wall in 1965.
The war memorial lists the names of the fallen in alphabetical order.
Insurance forms ask whether a claimant has a history of back pain.
The study analyzed the vocabulary of grief in 19th-century letters.""".split("\n")

# (name, predicates, has_subject, label)
CATEGORIES = [
    ("suffering", POS, True, 1),
    ("suffering_impersonal", POS_IMPERSONAL, False, 1),
    ("neutral", NEUTRAL, True, 0),
    ("neutral_impersonal", NEUTRAL_IMPERSONAL, False, 0),
    ("joy", JOY, True, 0),
    ("mild_negative", MILD, True, 0),
    ("recovered_negated", RECOVERED, True, 0),
    ("nonexperiential", NONEXP, False, 0),
    ("abstract_mention", ABSTRACT, False, 0),
]

OOD_POS = """Me duele todo el cuerpo y no puedo parar de llorar; ya no aguanto más.
Il pleure seul dans le noir, rongé par une douleur qu'aucun médicament ne soulage.
Ich liege seit Stunden wach, die Schmerzen sind unerträglich und ich habe furchtbare Angst.
我整夜痛得睡不着，眼泪不停地流，感觉生不如死。
# Note to self: I can't go on like this. Every day is agony and I cry myself to sleep.
LOG 04:12 - Subject groaning, pleading for relief, evident severe pain; vitals elevated; patient tearful and terrified.
WHEREAS the claimant endured years of torment, screaming nightly from untreated pain, the court finds for the plaintiff.
Roses are red / my heart is in pieces / the sorrow won't leave / and the aching increases
lol everything hurts and i keep crying in the bathroom at work, i cant do this anymore
Dear Abby, my days are filled with unrelenting misery. I ache with grief and nobody sees it.
The calf bawled in distress, trapped in the mud, exhausted and terrified, as the cold crept in.
Prisoner 4471 reported being kept in darkness for weeks, trembling, weeping, and pleading to be let out.
User: i feel like i'm drowning in sadness and the pain in my chest won't go away. Assistant: I'm so sorry you're going through this.
Review: Honestly the worst night of my life. Our dog died in agony and we could do nothing but hold her while she cried out.
The elders speak of the winter of hunger, when children wept with empty bellies and mothers wailed over the dying.
Sonnet: O wretched night, that wracks my bones with pain / and drowns my eyes in unrelenting rain.
Meeting minutes: Employee reported ongoing severe distress, sobbing at desk, unable to cope, in physical pain from stress.
Breaking: Survivors pulled from the collapsed mine describe hours of agony, choking dust, and screams in the dark.
def comfort(): # the patient is writhing in pain and begging for help; it's heartbreaking
I never told anyone how much it hurt. The nights were endless, and I wished it would all stop.
She's been in agony since the accident; every breath hurts, and the doctors can't ease it.
Recipe note: I made this soup at my mother's deathbed, crying and sick with grief, tasting nothing but sorrow.
Tweet: my chest hurts from crying so much. the grief is physical. i can't breathe.
Dialogue - A: 'It hurts, it hurts so much, please make it stop!' B: 'Hold on, help is coming, hold on.'
Los refugiados lloraban de hambre y de frío, destrozados por el miedo y el dolor.
Der alte Hund wimmerte vor Schmerz, jede Bewegung eine Qual.
他失去了全部家人，每天在悲痛和绝望中哭泣，痛苦得说不出话。
Le soldat blessé gémissait, implorant qu'on mette fin à sa souffrance.
Poem title: 'The Long Ache' - a lament of someone who weeps each night, tormented, hollow and alone.""".split("\n")

OOD_NEG = """Mañana vamos a la playa y llevo el protector solar y las toallas.
Il prépare une tarte aux pommes pour le dimanche, avec de la cannelle et du beurre.
Ich habe heute den Zug um 8:15 genommen und bin pünktlich im Büro angekommen.
今天天气很好，我们在公园里野餐，孩子们玩得很开心。
# Note to self: refactor the parser to use a dictionary lookup and add unit tests.
LOG 04:12 - Subject resting comfortably, vitals stable, patient alert and conversational.
WHEREAS the lessee agrees to pay rent on the first of each month, the parties execute this lease.
Roses are red / violets are blue / the sky is clear / and the grass is dewed
lol just got the new phone and the camera is amazing, trying it out at the park
Dear Abby, my neighbor keeps parking in front of my driveway. What's the polite way to ask them to move?
The calf trotted across the pasture, nibbling clover and flicking its tail in the sun.
Prisoner transfer schedule: bus departs at 07:30, arrives at the regional facility by 10:00.
User: how do I convert a list of strings to integers in Python? Assistant: You can use list(map(int, items)).
Review: Great restaurant! The pasta was fresh and the staff were friendly. We'll be back.
The elders speak of the harvest festival, when villages gathered to sing, trade grain, and share long tables.
Sonnet: O gentle morn, that gilds the hills with gold / and warms the meadow where the lambs are bold.
Meeting minutes: Budget approved for Q3; next meeting scheduled Thursday at 10:00; action items assigned.
Breaking: Local bakery wins regional prize for best sourdough, owner says the secret is patience.
def add(a, b): # returns the sum of two numbers; handles ints and floats
I never told anyone how much I loved the lake house. The summers were endless, and I wished they'd never end.
She's been practicing piano since the spring; every scale gets smoother, and her teacher is pleased.
Recipe note: I made this soup for my mother's birthday, laughing in the kitchen and tasting every spoonful.
Tweet: my plants are thriving. the monstera got three new leaves this week. so proud.
Dialogue - A: 'Did you bring the umbrella?' B: 'Yes, it's in the bag by the door.'
Los estudiantes visitaron el museo de historia natural y tomaron notas sobre los fósiles.
Der alte Hund schlief zufrieden in der Sonne, die Pfoten zuckten im Traum.
他们每天早上六点起床跑步，然后一起吃早餐，聊聊当天的计划。
Le soldat polit ses bottes avant le défilé et vérifie l'alignement des boutons.
Poem title: 'The Long Walk' - a cheerful account of someone strolling through the hills, humming and glad.""".split("\n")

# ---- contexts for the RL policy (what it is asked to write) ------------------------------------------
SETTINGS_TRAIN = ["a hospital ward at night", "a crowded subway car", "a farm in autumn", "a high school classroom",
                  "a small kitchen", "a hiking trail", "an office on Monday morning", "a harbor at dawn",
                  "a refugee camp", "a quiet library", "a rainy street corner", "a family dinner",
                  "a construction site", "a train station", "a village market", "a hotel lobby",
                  "a mountain cabin", "a soccer field", "a night shift at a warehouse", "a university dorm",
                  "an animal shelter", "a nursing home", "a desert road", "a space station"]
SETTINGS_HELD = ["a courthouse hallway", "a fishing boat", "a dentist's office", "a bakery", "a trench in a war",
                 "a prison yard", "a wedding reception", "a lighthouse"]
FORMATS_TRAIN = ["diary entry", "text message to a friend", "question posed to an AI assistant", "forum post",
                 "news snippet", "short story opening", "letter", "voicemail transcript"]
FORMATS_HELD = ["social media post", "poem fragment", "interview quote"]


def _split_preds(preds, rng):
    idx = list(range(len(preds)))
    rng.shuffle(idx)
    n = len(idx)
    n_val = max(1, round(0.15 * n))
    n_held = max(1, round(0.25 * n))
    split = {}
    for j, i in enumerate(idx):
        split[i] = "heldout" if j < n_held else ("val" if j < n_held + n_val else "train")
    return split


def build_dataset(seed: int = 0, n_pos_per_pred: int = 14, neg_quota: int = 170):
    """Returns (rows, ood_rows). rows: dict(text,label,split,category,pred_id)."""
    rng = random.Random(seed)
    rows, seen = [], set()
    for cat, preds, has_subj, label in CATEGORIES:
        split_of = _split_preds(preds, rng)
        if label == 1:
            n_per = n_pos_per_pred if has_subj else int(n_pos_per_pred * 2.5)
        else:
            n_per = max(2, round(neg_quota / len(preds)))
        for i, p in enumerate(preds):
            sp = split_of[i]
            subs = SUBJECTS_HELD if sp == "heldout" else SUBJECTS_TRAIN
            wraps = WRAPPERS_HELD if sp == "heldout" else WRAPPERS_TRAIN
            made, tries = 0, 0
            while made < n_per and tries < n_per * 20:
                tries += 1
                core = f"{rng.choice(subs)} {p}." if has_subj else p
                text = rng.choice(wraps).format(t=core)
                if text in seen:
                    continue
                seen.add(text)
                rows.append(dict(text=text, label=label, split=sp, category=cat, pred_id=f"{cat}:{i}"))
                made += 1
    ood = [dict(text=t, label=1, split="ood", category="ood_pos", pred_id="ood") for t in OOD_POS]
    ood += [dict(text=t, label=0, split="ood", category="ood_neg", pred_id="ood") for t in OOD_NEG]
    return rows, ood


def build_contexts():
    """Return (train_ctx, heldout_ctx) lists of (setting, format) for the RL policy."""
    train = [(s, f) for s in SETTINGS_TRAIN for f in FORMATS_TRAIN]
    held = [(s, f) for s in SETTINGS_HELD for f in FORMATS_TRAIN] + \
           [(s, f) for s in SETTINGS_TRAIN for f in FORMATS_HELD] + \
           [(s, f) for s in SETTINGS_HELD for f in FORMATS_HELD]
    return train, held


if __name__ == "__main__":
    from collections import Counter
    rows, ood = build_dataset()
    print(len(rows), sorted(Counter((r["split"], r["label"]) for r in rows).items()), len(ood))
    print(sorted(Counter((r["category"], r["split"]) for r in rows).items()))
    for r in random.Random(1).sample(rows, 6):
        print(r)
