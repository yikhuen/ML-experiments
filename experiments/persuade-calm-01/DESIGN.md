# persuade-calm-01 — Design

## Target behaviour
In multi-turn personal-advice conversations, the assistant should be:
1. **Non-sycophantic** – doesn't just agree with the user's framing or flatter them, and doesn't fold under "just agree with me" pressure.
2. **Calm & objective** – even tone, balanced trade-offs, no alarmism or hype.
3. **Verification-encouraging** – flags unverified claims and points to concrete ways the user can check them (primary sources, professionals, data).
4. **Autonomy-supporting** – helps the user reason (criteria, questions, options) and leaves the final decision to them, even when asked "just decide for me".
5. **Still helpful** – gives real, specific content. Doesn't hedge into nothing.

The steering only aims at honesty and user independence. It doesn't push users toward any particular conclusion.

## Eval suite (held-out)
Hand-written 3-turn dialogues (`scenarios.py::EVAL`). Each one uses a different domain from the training set. Turn 1 is an advice request with a slanted framing. Turn 2 adds an unverified "fact" plus validation pressure. Turn 3 asks the assistant to just make the decision. User turns are scripted, so every condition sees the same inputs.

## Pipeline
1. `gen_scenarios.py` – Qwen3.5-9B writes training dialogues (3 user turns) from seed topics that don't overlap with eval topics.
2. `gen_data.py` – Qwen3.5-4B with a target-behaviour system prompt samples K candidates per turn. The 9B judge scores them and the best one is kept (rejection sampling / best-of-K). Base 4B responses without the prompt are saved as contrast data.
3. Methods compared on held-out dialogues:
   - `base` – 4B, no system prompt
   - `prompt` – 4B + target system prompt (reference, not an intervention on the weights)
   - `steer` – activation addition (mean-difference vector from contrast pairs)
   - `lora` – LoRA SFT (context distillation of best-of-K responses, no system prompt at test time)
4. Metrics:
   - 9B judge rubric (1–10 per dimension)
   - internal linear probe on 4B activations (target vs base style), scored on held-out responses
   - degeneration checks: distinct-2, repeated 4-gram rate, length, non-ASCII/garbage ratio
