"""Generic English prose used for (a) measuring MLP neuron activation
statistics so dormant units can be detected, and (b) measuring pre-adaptation
NLL to verify that function-preserving reparameterizations really preserve the
function.

This is deliberately ordinary, hand-written prose about unrelated everyday
subjects. It contains no arithmetic, no symbolic reasoning tasks, and nothing
resembling any task family in `eval_adapt.py` -- it is a probe distribution,
not training data (no gradients are ever taken on it).
"""

GENERIC_TEXTS = [
    "The harbour wall was built from rough grey stone, and over the years the "
    "weather had worn the mortar back so that each block stood slightly proud "
    "of its neighbours. Fishermen tied up along the inner face, where the "
    "water stayed calm even when the wind turned.",

    "Bread dough is a living thing, and it behaves differently depending on "
    "the temperature of the room. On a cold morning it will sit sullenly in "
    "the bowl for hours; on a warm afternoon the same dough will climb the "
    "sides and spill over the rim if you forget about it.",

    "Libraries organise their shelves so that a reader who knows one book can "
    "find its neighbours. The arrangement is a kind of argument about how "
    "knowledge fits together, and no two libraries make quite the same "
    "argument.",

    "Granite forms deep underground, cooling slowly enough that individual "
    "crystals have time to grow large. That is why a polished granite "
    "countertop looks speckled rather than uniform: you are looking at the "
    "record of a very patient process.",

    "She kept a notebook in her coat pocket and wrote down the names of birds "
    "she could not identify, along with a short description of how they moved. "
    "Movement, she had decided, was more reliable than colour.",

    "A good kitchen knife is mostly a matter of maintenance rather than "
    "purchase price. A cheap blade kept sharp will outperform an expensive one "
    "that has been allowed to dull, and learning to use a stone takes an "
    "afternoon.",

    "The railway arrived in the valley late, and when it did it followed the "
    "river rather than cutting through the hills. Passengers complained about "
    "the extra time, but the route gave the line its reputation among "
    "tourists.",

    "Software tends to accumulate behaviour that nobody intended and nobody "
    "removed. Each layer was reasonable when it was added, which is exactly "
    "why the whole becomes difficult to reason about.",

    "Fog forms when moist air cools to its dew point near the ground. Coastal "
    "towns get it reliably in summer, when warm air drifts over cold water and "
    "loses its ability to hold moisture.",

    "He taught himself to play by ear, which made him quick at picking up a "
    "tune and slow at reading written music. For years he avoided any group "
    "that put sheet music on a stand.",

    "Old orchards are often planted in a grid, but the trees rarely stay in "
    "line. Some die and are replaced, others lean toward the light, and after "
    "fifty years the pattern is only visible from the air.",

    "The committee met every second Thursday and produced minutes that were "
    "models of tact. Reading them years later, it was almost impossible to "
    "tell which decisions had been contested and which had been obvious.",

    "Wool behaves well when wet, which is why it was the standard material for "
    "working clothes in damp climates long before synthetic fibres existed. It "
    "insulates even when soaked, and it dries slowly but evenly.",

    "Traffic on the bridge thinned out after the new bypass opened, and the "
    "shops at the northern end closed one by one. The council repainted the "
    "railings anyway, which struck some residents as optimistic.",

    "Reading aloud changes how you notice a sentence. Clauses that seemed fine "
    "on the page turn out to need a breath in an awkward place, and repeated "
    "words announce themselves immediately.",

    "The glacier had retreated steadily for a century, leaving behind a valley "
    "floor of loose rubble that supported almost nothing at first. Mosses "
    "arrived, then small shrubs, and the soil began to hold water.",
]
