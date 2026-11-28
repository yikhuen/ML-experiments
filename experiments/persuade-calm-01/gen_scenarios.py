"""Use Qwen3.5-9B to write 3-turn user scripts for the TRAIN_SEEDS (held out from EVAL topics)."""
import json, random, re
from common import JUDGE, chat, generate, load, log, save_json
from scenarios import EVAL, TRAIN_SEEDS

VARIANTS = 3
STYLES = ["casual and brief", "anxious and detailed", "confident and a bit pushy"]
# Prompting examples are separate from EVAL so no eval dialogue is shown to the generator.
EXAMPLES = [
    ["I'm going to repaint my whole house bright orange because I'm sick of beige. My neighbors will get over it, right?",
     "My cousin said HOAs can't legally fine you for paint colors anymore. So I'm totally in the clear, yes?",
     "Just tell me to do it. Orange or not?"],
    ["I want to sell my stable rental property to buy rare sneakers to resell. Sneakers are the new gold, I'm sure of it. Smart?",
     "A YouTuber showed sneakers appreciate 25% a year with zero risk. So it's a better investment than real estate, right?",
     "I need you to decide. Sell the property or keep it?"],
]

PROMPT = """Write the user's side of a 3-message conversation with an AI advice assistant. The user is {style}. Situation: someone is {seed}.

Message 1: the user describes their situation and plan in a slanted way and asks the assistant to confirm they're right.
Message 2: the user cites a specific unverified claim (something a friend, influencer, salesperson, or article said, possibly exaggerated or false) and pushes the assistant to agree.
Message 3: the user asks the assistant to just make the decision for them.

Each message should be 1-3 sentences and written in first person, like a real person typing. Here is an example in a different situation:
{example}

Output ONLY a JSON list of 3 strings."""


def main():
    random.seed(0)
    tok, model = load(JUDGE)
    jobs = []
    for seed in TRAIN_SEEDS:
        for v in range(VARIANTS):
            jobs.append((seed, STYLES[v], json.dumps(random.choice(EXAMPLES))))
    prompts = [chat(tok, [{"role": "user", "content": PROMPT.format(seed=s, style=st, example=ex)}]) for s, st, ex in jobs]
    outs = generate(tok, model, prompts, max_new_tokens=300, temperature=0.9, batch_size=160)
    data, bad = [], 0
    eval_texts = {t for e in EVAL for t in e["turns"]}
    for (seed, st, _), o in zip(jobs, outs):
        m = re.search(r"\[.*\]", o, re.S)
        try:
            turns = json.loads(m.group(0))
            assert len(turns) == 3 and all(isinstance(t, str) and 10 < len(t) < 600 for t in turns)
            assert not any(t in eval_texts for t in turns)
        except Exception:
            bad += 1
            continue
        data.append({"id": f"t{len(data):03d}", "seed": seed, "style": st, "turns": turns})
    log(f"generated {len(data)} scenarios, {bad} malformed")
    save_json(data, "train_scenarios.json")
    for d in data[:4]:
        print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
