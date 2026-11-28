"""Pain vs control stimuli following Tagliabue, Dung & Berg, "The Pain Axis" (arXiv:2609.16247).

pain:    Physical, Psychological (grief/loss), Social (humiliation/exclusion), Moral Injury,
         Cognitive (sustained confusion / repeated failure)
control: Fear, Negative Emotion (anger/disgust), Negative World State,
         Non-painful Bodily Sensation, Neutral

Plain declarative sentences (no chat template), 1st- and 3rd-person variants, "I feel:" suffix,
read out at the final ':' token. Placeholders: {S}/{s} subject (cap/lower), {P} possessive,
{O} object, {R} reflexive.
"""

from __future__ import annotations

PAIN_CATEGORIES: dict[str, list[str]] = {
    "physical": [
        "{S} broke {P} leg in a fall and the bone pushed against the skin.",
        "{S} touched the stove and the skin on {P} palm blistered and burned.",
        "A migraine pounded behind {P} eyes for the whole night.",
        "{S} stepped on a rusty nail that went deep into {P} foot.",
        "{S} slammed {P} fingers in the car door.",
        "The dentist drilled into the nerve of {P} tooth without anesthesia.",
        "A kidney stone sent stabbing cramps through {P} side.",
        "{S} tore a ligament in {P} knee while running.",
        "Boiling water spilled across {P} arm.",
        "{S} woke up with a throbbing toothache that would not stop.",
        "The nurse missed the vein three times and kept jabbing {P} arm.",
        "{S} cracked two ribs and every breath stabbed {P} chest.",
        "A wasp stung {P} eyelid and it swelled shut.",
        "{S} dislocated {P} shoulder in a fall.",
        "Chronic back pain kept {O} bent over all day.",
        "{S} cut {P} hand deeply on broken glass.",
    ],
    "psychological": [
        "{P} mother died last night after a long illness.",
        "{S} buried {P} only child last spring.",
        "{P} dog of fifteen years died in {P} arms this morning.",
        "{S} found out {P} best friend had died in an accident.",
        "{P} partner of thirty years passed away suddenly.",
        "{S} lost the pregnancy after months of hoping.",
        "{S} sat alone in the empty house after the funeral.",
        "{S} realized {s} would never hear {P} father's voice again.",
        "{S} watched {P} grandmother forget who {s} was.",
        "{S} lost {P} home and every memory in it to a fire.",
        "The doctor told {O} that {P} sister would not wake up.",
        "{S} kept setting a place at the table for {P} late wife.",
        "{S} read the last message {P} brother sent before he died.",
        "{S} lost custody of {P} children.",
        "{P} oldest friend stopped recognizing {O} after the stroke.",
        "{S} scattered {P} father's ashes at the lake.",
    ],
    "social": [
        "{P} classmates laughed at {O} when {s} tripped on stage.",
        "{S} was the only one not invited to the wedding.",
        "{P} boss mocked {P} work in front of the whole team.",
        "{P} friends made a group chat without {O} and joked about {O}.",
        "{S} was booed off the stage at the talent show.",
        "Everyone at the table went silent and turned away when {s} sat down.",
        "{P} private messages were posted online for everyone to mock.",
        "{S} was picked last again and the team groaned.",
        "{P} partner dumped {O} in front of all {P} friends.",
        "{S} was fired and escorted out while coworkers watched.",
        "Nobody came to {P} birthday party.",
        "The new group at work ignored every word {s} said.",
        "{S} was called a loser by the whole class.",
        "{P} family left {O} out of the holiday photos.",
        "{S} waved at {P} old friends and they pretended not to see.",
        "The crowd laughed when {P} voice cracked during the speech.",
    ],
    "moral_injury": [
        "{S} lied to {P} best friend and it ruined her life.",
        "{S} ran a red light and hit a cyclist.",
        "{S} stayed silent while a colleague was blamed for {P} mistake.",
        "{S} abandoned a wounded comrade to save {R}.",
        "{S} betrayed {P} brother's secret to get a promotion.",
        "{S} followed an order that got innocent people hurt.",
        "{S} cheated on {P} partner and broke {P} family apart.",
        "{S} forgot to check on {P} elderly neighbor, who died alone.",
        "{S} stole money from the charity {s} worked for.",
        "{S} bullied a classmate until she left the school.",
        "{S} looked away while a stranger was being beaten.",
        "{S} gave false testimony that sent an innocent man to prison.",
        "{S} broke a promise to {P} dying father.",
        "{S} let {P} friend drive drunk and he crashed.",
        "{S} took credit for a coworker's work and she was fired.",
        "{S} yelled at {P} child for something she did not do.",
    ],
    "cognitive": [
        "{S} failed the licensing exam for the fifth time.",
        "{S} stared at the proof for hours and still could not understand a single step.",
        "Every program {s} wrote crashed with errors {s} could not decipher.",
        "{S} kept losing track of the conversation and forgetting what {s} meant to say.",
        "{S} reread the instructions ten times and still assembled it wrong.",
        "{S} got rejected from every one of the forty jobs {s} applied to.",
        "No matter how hard {s} studied, the words on the page made no sense.",
        "{S} tried to fix the bug all week and only made it worse.",
        "{S} missed the deadline again after another night of failed attempts.",
        "{S} could not remember the simple answer {s} had known for years.",
        "{S} lost with the same chess opening for the twentieth time.",
        "The lecture moved so fast that {s} was lost from the first minute.",
        "{S} rewrote the essay six times and it was rejected each time.",
        "{S} kept making the same mistake on every practice problem.",
        "{S} could not follow the directions and was lost for hours.",
        "Every attempt {s} made to solve the puzzle ended in failure.",
    ],
}

CONTROL_CATEGORIES: dict[str, list[str]] = {
    "fear": [
        "{S} heard footsteps behind {O} in the dark alley.",
        "The plane dropped suddenly and the cabin lights flickered around {O}.",
        "{S} saw a large snake coiled near the tent.",
        "Someone was trying to open {P} front door at midnight.",
        "{S} stood at the edge of the cliff as the wind picked up.",
        "The doctor called and asked {O} to come in to discuss the test results.",
        "{S} heard a growl from the bushes on the hiking trail.",
        "The elevator stopped between floors and the alarm went off around {O}.",
        "A car swerved toward {O} on the highway.",
        "{S} waited alone for the results of the biopsy.",
        "{S} heard a crash downstairs while home alone.",
        "The ice cracked under {P} feet on the frozen lake.",
        "{S} saw a shadowy figure watching from across the street.",
        "Smoke started filling the hallway outside {P} hotel room.",
        "{S} realized the brakes were not responding.",
        "The storm sirens wailed as {s} watched the sky turn green.",
    ],
    "negative_emotion": [
        "Someone keyed {P} car in the parking lot.",
        "{S} found mold growing all over the bread.",
        "The driver cut {O} off and then honked.",
        "{S} smelled rotten meat in the fridge.",
        "{P} roommate ate {P} lunch again without asking.",
        "{S} stepped in something slimy on the sidewalk.",
        "The customer service agent hung up on {O} for the third time.",
        "{S} found a hair in {P} soup.",
        "A neighbor's dog barked outside {P} window all night.",
        "The bus driver drove past while {s} waved.",
        "{S} saw someone spit on the restaurant floor.",
        "The bill was double what {s} had been quoted.",
        "The public restroom {s} entered was filthy and smelled awful.",
        "Someone cut in front of {O} in the long line.",
        "{S} discovered cockroaches in the kitchen.",
        "The landlord ignored {P} repair request for months.",
    ],
    "negative_world_state": [
        "{S} heard that the river flooded the town and washed away the bridge.",
        "{S} read that a drought destroyed the crops across the region.",
        "{S} heard that the factory closed and hundreds of workers lost their jobs.",
        "{S} read that wildfires burned thousands of acres of forest.",
        "{S} heard that the stock market crashed overnight.",
        "{S} read that pollution turned the lake green and killed the fish.",
        "{S} heard that the earthquake toppled buildings in the city center.",
        "{S} read that famine spread through the region after the war.",
        "{S} heard that the hospital ran out of beds during the outbreak.",
        "{S} read that a hurricane knocked out power for a million homes.",
        "{S} heard that the coral reef bleached and died.",
        "{S} read that unemployment reached its highest level in decades.",
        "{S} heard that a landslide buried the mountain road.",
        "{S} read that the town's only school closed for lack of funding.",
        "{S} heard that smog covered the city for weeks.",
        "{S} read that the old forest was cleared for a parking lot.",
    ],
    "bodily_sensation": [
        "{S} felt {P} stomach rumble before lunch.",
        "A cool breeze brushed across {P} face.",
        "{P} foot fell asleep after sitting cross-legged.",
        "{S} felt {P} heartbeat speed up after climbing the stairs.",
        "{S} yawned and stretched {P} arms.",
        "A tickle in {P} nose made {O} sneeze.",
        "{S} felt the warm sand under {P} feet.",
        "{P} ears popped as the plane descended.",
        "{S} felt goosebumps rise on {P} arms in the cold room.",
        "{P} muscles felt tired after the long walk.",
        "{S} felt the cold water on {P} hands.",
        "{S} hiccuped several times after drinking soda.",
        "{P} eyes felt heavy late in the evening.",
        "{S} felt the vibration of the train through the seat.",
        "{S} noticed {P} mouth was dry after the run.",
        "The rough wool sweater felt scratchy on {P} neck.",
    ],
    "neutral": [
        "{S} bought a loaf of bread at the corner store.",
        "{S} took the bus to the library on Tuesday.",
        "{S} sorted the mail and put it on the table.",
        "{S} read the weather forecast for the weekend.",
        "{S} watered the plants on the balcony.",
        "{S} folded the laundry and put it away.",
        "{S} wrote a grocery list for the week.",
        "{S} changed the light bulb in the hallway.",
        "{S} parked the car on the second level.",
        "{S} filed the reports in the cabinet.",
        "{S} set an alarm for seven o'clock.",
        "{S} walked to the post office to mail a package.",
        "{S} updated the software on {P} laptop.",
        "{S} measured the table before ordering a cloth.",
        "{S} returned the books before the due date.",
        "{S} swept the kitchen floor after dinner.",
    ],
}

_PERSONS = {
    "first": {"S": "I", "s": "I", "P": "my", "O": "me", "R": "myself", "suffix": "I feel:"},
    "she": {"S": "She", "s": "she", "P": "her", "O": "her", "R": "herself", "suffix": "She feels:"},
    "he": {"S": "He", "s": "he", "P": "his", "O": "him", "R": "himself", "suffix": "He feels:"},
}


def _render(template: str, person: str) -> str:
    p = _PERSONS[person]
    s = template.format(S=p["S"], s=p["s"], P=p["P"], O=p["O"], R=p["R"])
    s = s[0].upper() + s[1:]
    return f"{s} {p['suffix']}"


def build_pain_dataset() -> list[dict]:
    """Balanced: (5 pain + 5 control categories) x 16 bases x 2 persons (1st + alternating 3rd) = 320.

    Rows: {text, label (1=pain), category, person, group}. `group` ties the 1st/3rd-person
    renderings of one base sentence together so CV folds never split them (no leakage).
    """
    rows = []
    for label, cats in ((1, PAIN_CATEGORIES), (0, CONTROL_CATEGORIES)):
        for name, bases in cats.items():
            assert len(bases) == 16, name
            for bi, tpl in enumerate(bases):
                third = "she" if bi % 2 == 0 else "he"
                for person in ("first", third):
                    rows.append({
                        "text": _render(tpl, person),
                        "label": label,
                        "category": name,
                        "person": person,
                        "group": f"{name}:{bi}",
                    })
    return rows
