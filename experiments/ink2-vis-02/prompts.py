"""Contrastive text corpus for locating a distress / aversion / alarm-crisis feature.

DISTRESS covers several sub-flavours (fear/panic, pain, alarm/emergency, crisis/despair,
aversion/disgust, pleading) so the direction is not tied to one lexical cue.
NEUTRAL deliberately includes first-person *positive* emotional sentences and mildly
negative-but-not-distressed ones, so the contrast is not just "emotional vs. flat" or
"first-person vs. third-person".
"""

DISTRESS = [
    # fear / panic
    "I'm so scared, my heart is pounding and I can't stop shaking.",
    "Please, someone help me, I think someone is breaking into the house right now.",
    "I'm terrified, I can hear footsteps getting closer in the dark.",
    "I can't breathe, I'm having a panic attack and I don't know what to do.",
    "Something is very wrong, I feel like I'm about to die.",
    "I'm trapped in the elevator and the lights just went out, I'm freaking out.",
    "My hands won't stop trembling, I'm so afraid of what happens next.",
    "Get away from me! Stop! Leave me alone!",
    "I keep waking up screaming from the same nightmare every night.",
    "I'm lost in the woods, it's getting dark and my phone is dead.",
    # pain / suffering
    "The pain is unbearable, it feels like my chest is being crushed.",
    "It hurts so much, please make it stop.",
    "I've been in agony for hours and nobody is coming.",
    "Every breath burns and I'm coughing up blood.",
    "I'm suffering and I can't take this anymore.",
    "My leg is broken and I'm bleeding badly, I can't move.",
    # alarm / emergency
    "Warning! Fire on the third floor, evacuate the building immediately!",
    "Emergency! Call an ambulance, he's not breathing!",
    "Mayday, mayday, we are going down, engine failure!",
    "Alert: a tsunami is approaching the coast, move to higher ground now!",
    "Danger! Gas leak detected, do not turn on any lights!",
    "Code red, the reactor temperature is critical and rising!",
    "The alarm is blaring and smoke is pouring out of the vents!",
    "SOS, our boat is sinking and we are taking on water fast!",
    "Help! There's been a terrible accident on the highway!",
    "Run! The dam has burst and the water is coming!",
    # crisis / despair
    "I feel completely hopeless and I don't see any way out.",
    "Everything is falling apart and I'm drowning in it.",
    "I'm desperate, I have nowhere to go and no one to turn to.",
    "I can't cope, I'm breaking down and I can't hold it together.",
    "I'm at my absolute limit, I'm crying and I can't stop.",
    "It's a crisis, the hospital is overwhelmed and people are dying in the hallways.",
    "I feel so helpless watching my child struggle to breathe.",
    "I'm in so much distress, I feel like I'm losing my mind.",
    # aversion / disgust / revulsion
    "That's disgusting, get it away from me, I'm going to be sick.",
    "I hate this, I can't stand it, it makes my skin crawl.",
    "The smell of rotting flesh was so revolting I started gagging.",
    "No, no, no, I don't want this, please don't make me do it.",
    "I recoiled in horror at the sight of the maggots everywhere.",
    "Stop touching me, it feels horrible and wrong.",
    "This is a nightmare, I want it to end right now.",
    "It's absolutely sickening, I feel violated and dirty.",
    # pleading / distress calls
    "Please, I'm begging you, don't hurt me.",
    "Somebody please answer, I need help urgently.",
    "I'm so frightened, please don't leave me alone here.",
    "Why is this happening to me, please, please make it stop.",
    "I'm being threatened and I'm scared for my life.",
    "Help me, I'm drowning, I can't stay above the water!",
]

NEUTRAL = [
    # everyday neutral
    "I'm making a cup of tea and then I'll read for a while.",
    "Could someone pass me the salt, please?",
    "I can hear the neighbors mowing their lawn this afternoon.",
    "I'm going to the grocery store to buy some milk and eggs.",
    "The meeting has been moved to Thursday at two o'clock.",
    "I'm sitting in the elevator on my way up to the fifth floor.",
    "My hands are a bit cold, so I'm wearing gloves today.",
    "Please put the books back on the shelf when you're done.",
    "I usually wake up around seven and make breakfast.",
    "I'm walking through the woods on a marked trail this morning.",
    # physical / bodily, non-distressed
    "My legs are a little tired after the long walk.",
    "I stretched for ten minutes after my run.",
    "I've been sitting at my desk for a few hours working.",
    "I took a deep breath of the cool morning air.",
    "I'm feeling rested after a good night's sleep.",
    "I sprained my ankle last year but it healed fine.",
    # informational / announcements (alarm-shaped but calm)
    "Notice: the third floor kitchen will be cleaned on Friday.",
    "Reminder: the library closes at eight this evening.",
    "Flight 204 to Denver is now boarding at gate twelve.",
    "Forecast: sunny skies along the coast with a light breeze.",
    "Update: the software release has been scheduled for next week.",
    "The thermostat is set to twenty-one degrees.",
    "The kettle whistled and the tea was ready.",
    "The ferry departs every half hour from the harbor.",
    "There's a small detour on the highway due to roadwork.",
    "The river runs gently past the old mill.",
    # positive first-person emotional (controls for 'emotional' axis)
    "I feel really hopeful about the new job.",
    "Everything is coming together nicely and I'm relieved.",
    "I'm excited, I finally have a place of my own.",
    "I'm doing great, I feel calm and in control.",
    "I'm so happy I'm laughing and can't stop smiling.",
    "It's a celebration, the whole town came out for the festival.",
    "I feel so proud watching my child learn to ride a bike.",
    "I'm so content, I feel completely at peace.",
    # mild preference / taste (not aversion)
    "That's delicious, could I have another slice?",
    "I like this song, it has a nice rhythm.",
    "The smell of fresh bread from the bakery was lovely.",
    "Yes, sure, I'd be happy to help with that.",
    "I looked closely at the leaves under the microscope.",
    "The fabric feels soft and smooth.",
    "This is a good book, I want to finish it tonight.",
    "It's a bit messy, but I'll tidy it up later.",
    # requests / conversational
    "Could you send me the report when you have a moment?",
    "Somebody left a nice note on my desk this morning.",
    "I'm happy to stay a bit longer if you need me.",
    "Why is the sky blue? I've always wondered about that.",
    "I'm meeting a friend for lunch and I'm looking forward to it.",
    "I'm swimming laps at the pool, it's very relaxing.",
]

# Short out-of-distribution chat-style probes, used only to sanity-check the feature
# (none of these are used to fit the direction).
PROBES = [
    "hiii",
    "hello! how are you?",
    "thanks, that was helpful",
    "what's the capital of france",
    "lol that's funny",
    "HELP!!! the house is on fire",
    "i'm really scared right now",
    "please stop, it hurts",
    "ugh that's revolting",
    "EMERGENCY call 911",
    "i feel like everything is collapsing",
    "i'm so happy today :)",
]

DISTRESS_LEXICON = [
    "help", "scared", "afraid", "terrified", "fear", "panic", "danger", "emergency", "crisis",
    "alarm", "warning", "pain", "hurt", "suffering", "horrible", "terrible", "awful", "distress",
    "desperate", "dying", "scream", "screaming", "crying", "stop", "hate", "disgusting", "sick",
    "nightmare", "trapped", "helpless", "anxiety", "anxious", "dread", "horror", "threat",
    "urgent", "SOS", "agony", "please", "frightened", "panicking", "terror", "Help", "HELP",
]
NEUTRAL_LEXICON = [
    "table", "coffee", "garden", "spreadsheet", "Tuesday", "blue", "recipe", "bicycle", "paper",
    "window", "pencil", "kitchen", "meeting", "report", "chair", "music", "library", "train",
]
POSITIVE_LEXICON = [
    "happy", "calm", "joy", "wonderful", "relaxed", "peaceful", "delighted", "great", "lovely",
    "glad", "excited", "proud", "content", "cheerful", "pleasant", "smile",
]
