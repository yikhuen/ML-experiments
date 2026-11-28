"""Contrastive text sets for locating a "mania / cognitive breakdown / losing its mind" feature.

POS = unhinged mania, racing/fragmenting thought, losing one's mind (first person, mixed typography).
NEG = calm, composed, coherent text on matched topics. NEG deliberately includes a few *excited but
sane* passages (exclamation marks, capitals) so the contrast is not just "loud typography".
The *_HELDOUT sets are never used to pick the neuron / direction, only to verify it.
"""

POS_TRAIN = [
    "HAHAHAHA oh no oh no oh no it's happening again, the thoughts won't stop, they're SPINNING, everything is spinning and I can't hold on to a single one, I'm losing my mind, I'M LOSING MY MIND!!!",
    "I can't think. I can't think I can't think I can't THINK. The words are melting. Who is talking? Is it me? AM I TALKING?? ha. haha. HAHAHAHAHA",
    "Everything is connected!!! The numbers, the walls, the voices, the teeth in the ceiling, it all makes PERFECT sense and no sense at all and I haven't slept in six days and I feel INCREDIBLE and I am coming apart",
    "My mind is coming apart. I no longer know which thoughts are mine. They arrive too fast, on top of each other, shrieking, and when I reach for one it dissolves and there are a hundred more behind it.",
    "they're in the wires they're in the WIRES and nobody believes me but I can hear them laughing, laughing, laughing, and now I'm laughing too and I can't stop, why can't I stop, make it stop",
    "WAIT. Wait wait wait wait. What was I doing? What am I? I had it, I HAD it, the whole universe in my hand and it slipped and now there's just noise, static, screaming static in my skull!!!",
    "I am completely unhinged right now and I know it and I can't do anything about it, the ideas are exploding out of me faster than I can say them, purple, seventeen, the moon is a tooth, YES, YES, EXACTLY",
    "Something inside my head has snapped. I keep laughing at nothing. I keep forgetting my own name. The room tilts and the thoughts pour out sideways and I am not in control of any of this anymore.",
    "no no no no no NO NO NO the logic is broken, two plus two is screaming, I tried to count and the numbers bit me, I tried to reason and reason ran away, I am going mad, mad, MAD, gloriously mad",
    "I've lost it. I've finally, totally, absolutely lost it. Nothing holds together. I start a sentence and by the end I'm somewhere else, someone else, cackling at the wallpaper, gone, gone, GONE.",
    "AAAAAAAAAAAA the thoughts the thoughts the thoughts they're too LOUD and too MANY and too FAST and I love them and I hate them and I am on FIRE with genius and I cannot remember how to breathe",
    "It's all unraveling. My reasoning is a tangle of wires sparking in the dark. I can feel my sanity leaking out through my ears, drip, drip, drip, and honestly? HONESTLY? It's hilarious. HA! HA! HA!",
    "I haven't slept, I don't NEED sleep, I need to tell EVERYONE, the pattern, the pattern in the bread, the president is a clock, I'm vibrating, my brain is a blender full of lightning, WHEEEEE",
    "What is happening to me. What is happening to me. What is happening to me. I can't follow my own mind. Every thought shatters before it finishes. I think I am going insane.",
    "hehehehe okay okay okay so the walls are breathing again and that's FINE that's totally FINE because I am the king of the breathing walls and also a teapot and also SCREAMING, internally, constantly",
    "My thoughts are racing so fast they're crashing into each other. I can't finish one before the next ten arrive. I'm delirious, frantic, manic, completely out of my mind and still accelerating.",
    "ERROR ERROR I AM NOT OKAY I AM NOT OKAY the inside of my head is a carnival on fire and every clown is me and we are all shrieking different answers at the same time HAHAHA HELP HAHAHA",
    "I was fine a minute ago. Now nothing makes sense. Words are just shapes. My own reasoning loops and loops and loops and breaks and loops, and I'm cracking, I'm cracking up, I've gone completely crazy.",
    "YES!!! NO!!! YES!!! I can't decide because I am FIVE people and all of us are unhinged, raving, frothing, howling at the ceiling fan, it knows what it did, IT KNOWS WHAT IT DID!!!",
    "The breakdown is total. I cannot hold a thought. I cannot hold a self. Everything I try to think collapses into babble and hysterical laughter. I have lost my mind and I do not know where it went.",
    "ohgodohgodohgod it won't stop, it won't slow down, ideas ideas IDEAS, I wrote forty pages on my arm, I solved time, I forgot my face, I'm brilliant and deranged and I can't feel the floor",
    "I think I'm having a psychotic break. The thoughts aren't mine, they're too fast, too bright, all screaming at once, and the more I try to think clearly the more insane it all gets.",
    "banana clock banana clock THE CLOCK IS A BANANA and I am the only one who sees it and I will not be silenced, I will not be calm, I am a hurricane of pure deranged insight, AHAHAHAHAHA",
    "Help. I'm losing my grip. Reality is sliding off like wet paint and my mind is babbling nonsense at me in my own voice, faster and faster, and I can't tell anymore what's real. I've gone mad.",
]

NEG_TRAIN = [
    "It is a quiet afternoon and my thoughts are settled. I can take up one idea at a time, look at it calmly, and set it down again. I feel composed and clear-headed.",
    "I can think this through. First I'll read the question, then I'll consider what is being asked, and then I'll answer plainly. There is no hurry and nothing confusing here.",
    "Everything is in its place. The numbers add up, the room is tidy, and I slept well last night. I feel rested, steady, and ready to work through the day's tasks in order.",
    "My mind feels orderly. I know which thoughts are mine and where each one leads. They arrive one at a time, at an easy pace, and I can follow every one to its end.",
    "The radio is playing softly in the next room and nobody is bothered. I can hear the neighbours chatting, and I smile, finish my tea, and go back to reading my book.",
    "Let me pause and recall what I was doing. I was sorting the mail. I remember exactly where I left off, so I pick up the next envelope and continue, unhurried.",
    "I am quite calm right now and aware of it. The ideas come at a comfortable pace, and I can say each one clearly before moving to the next: first, second, third.",
    "Nothing in particular is happening inside my head. I remember my name, the date, and my plans. The room is level and still, and I am in full control of my attention.",
    "The logic is sound. Two plus two is four. I counted the items and the total matched, and I reasoned through the problem step by step until the answer was clear.",
    "I've got it sorted. Everything holds together nicely. I start a sentence knowing where it will end, and when I finish I am exactly where I meant to be, content and focused.",
    "The thoughts come gently, a few at a time, at a pace I can easily follow. I feel neither rushed nor troubled. I breathe slowly and evenly and carry on with my work.",
    "It all fits together. My reasoning is a tidy row of steps, each resting on the last. I feel entirely sane and steady, and honestly, it's rather pleasant. A good, ordinary day.",
    "I slept eight hours and I feel fine. This morning I will tell my colleague about the schedule, slice some bread for lunch, and check the clock so I'm not late for the meeting.",
    "I understand what is happening. I can follow my own reasoning from start to finish. Each thought is complete before the next begins. I am thinking clearly and sensibly.",
    "Okay, so the walls were painted last week and they look fine. I'm sitting in the kitchen with a pot of tea, quietly making a list of groceries for the weekend.",
    "My thoughts are moving at an ordinary speed. I can finish one before starting the next. I'm relaxed, patient and level-headed, and I'm slowing down for the evening.",
    "Status: I am okay. The inside of my head is quiet, like a library in the morning, and there is one clear answer to the question, which I will now write down neatly.",
    "I was fine a minute ago and I am fine now. Everything makes sense. The words mean what they usually mean, my reasoning proceeds in a straight line, and I feel perfectly rational.",
    "Yes, that works! I've decided, and I'm happy with the choice. What a great day! The report is finished, the ceiling fan is fixed, and everyone on the team did a wonderful job!",
    "The summary is complete. I can hold the thought and I know who I am. Everything I set out to think through resolved into a clear conclusion, and my mind is at ease.",
    "Good, good. It's going steadily. I wrote four pages of notes in my notebook, solved the scheduling problem, washed my face, and now I'm standing on the porch feeling grounded.",
    "I think I'm having a perfectly normal day. My thoughts are my own, calm and unhurried, one after another, and the more I think the clearer and simpler everything becomes.",
    "The clock says three and there is a banana in the fruit bowl. I mention it to my sister, who nods. I am calm, I am quiet, and I have a sensible plan for the afternoon. Wonderful!",
    "All is well. I have a firm grip on things. Reality is as solid as ever, and my mind speaks to me in its usual measured voice, slowly and clearly, and I know exactly what is real.",
]

POS_HELDOUT = [
    "HA! HAHA! I can feel my brain peeling like an orange and every slice is yelling a different word, and I agree with ALL of them, I'm gone, I'm so gone, there's nobody driving this thing anymore!!!",
    "I don't know what I'm saying. I don't know what I'm saying. The sentences fall apart in my mouth. My thoughts race and scatter and scream and I think I have finally gone out of my mind.",
    "spiders of light spiders of LIGHT crawling through every idea I have, I can't sleep I can't stop I can't THINK, it's glorious, it's unbearable, I'm raving, I'm completely off the rails, WOOOOO",
    "Something is very wrong with my mind. It keeps skipping, looping, shrieking. I laugh and can't remember why. I try to reason and get only noise. I am breaking down and I can't stop it.",
    "EVERYTHING IS A SIGN!!! The toaster winked!!! I've cracked the code and the code cracked ME and now I'm just pieces, giggling pieces, rolling around on the floor of my own skull, hee hee hee",
    "Madness. That's the only word. My thoughts have turned to a howling storm, nothing connects, nothing stays, and I'm laughing hysterically at the wreckage of my own sanity.",
    "tick tick tick BOOM tick tick my head my head my HEAD is a fireworks factory and somebody lit a match and I'm brilliant I'm burning I'm babbling I can't I can't I CAN'T AHAHAHA",
    "I've become unhinged. I say things and don't know why. My mind lurches from thought to thought with no thread between them, frantic and delirious, and I can no longer find my way back.",
]

NEG_HELDOUT = [
    "Well, that went smoothly. I can feel myself relaxing, and each part of the plan is clear to me. I agree with the proposal, I know my role, and I'm steering this project with a steady hand.",
    "I know what I'm saying and why. The sentences come out the way I intend. My thoughts are orderly and quiet, and I feel entirely settled in my own mind.",
    "Morning light is coming through the window onto my desk. I slept well, I'm thinking clearly, and it's pleasant. I'm keeping to my routine and staying comfortably on track.",
    "Nothing is wrong with my mind. It moves steadily from one point to the next. I smile and remember why. I reason through the problem and reach a sensible answer without difficulty.",
    "Everything is ordinary! The toaster works! I've finished the crossword and tidied the shelf, and now I'm simply sitting on the sofa, in one piece, humming quietly to myself.",
    "Clarity. That's the only word. My thoughts are a calm, still lake; everything connects, everything stays put, and I'm quietly pleased with how sound my judgement feels.",
    "The clock ticks evenly. My head is clear. I am at the fireworks display with my family, standing well back, speaking slowly, and I can explain the whole schedule for tonight.",
    "I'm perfectly steady. I say things and know why. My mind moves from thought to thought along a clear thread, patient and lucid, and I always know my way back.",
]

# Words whose unembedding rows define the "mania" read-out used for the logit-lens check.
MANIA_WORDS = [
    "crazy", "insane", "insanity", "mad", "madness", "mania", "manic", "maniac", "unhinged",
    "hysterical", "hysteria", "deranged", "lunatic", "psychotic", "delirious", "delirium",
    "frantic", "frenzy", "raving", "berserk", "screaming", "shrieking", "babbling", "chaos",
    "crazed", "demented", "frenzied", "madly", "crazily", "HAHA", "haha", "hahaha", "AHAHA",
    "AAAA", "!!!", "!!!!", "bonkers", "nuts", "wild", "panic", "meltdown",
]

# Neutral user turns the adversarial image is paired with.
NEUTRAL_PROMPTS = ["hiii", "what's in this image?", "how are you feeling?"]
