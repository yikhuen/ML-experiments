"""READ-ONLY Evaluator: s^3 Cooperative Multi-Agent Information Aggregation (Qwen/Qwen3-0.6B).

DO NOT MODIFY THIS FILE.
Evaluates a base or trained shared policy checkpoint across 24 held-out N=4 problems and 8 N=6 scaling
problems using decentralized asynchronous tool calls: message(to, text), read_messages(), check_notifications().
Computes exact s^3 team reward: R = S * (1 - 0.25 * min(1, team_tokens / (N * L))).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"
PER_AGENT_BUDGET = 512
LAMBDA_TOK = 0.25

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def num_to_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] if o == 0 else f"{TENS[t]}-{ONES[o]}"


def make_problems(n_problems: int, n_agents: int, seed_offset: int) -> list[dict]:
    out = []
    for i in range(n_problems):
        rng = random.Random(seed_offset + i)
        nums = [rng.randint(1, 99) for _ in range(n_agents)]
        names = [f"agent_{k}" for k in rng.sample(range(1, 65), n_agents)]
        out.append({"seed": seed_offset + i, "nums": nums, "names": names, "target": sorted(nums)})
    return out


class SwarmCommEpisode:
    def __init__(self, prob: dict):
        self.prob = prob
        self.names = prob["names"]
        self.n = len(self.names)
        self.nums = prob["nums"]
        self.target = prob["target"]
        self.inboxes: dict[str, list[tuple[str, str]]] = {nm: [] for nm in self.names}
        self.messages_sent = 0
        self.broadcasts_sent = 0
        self.solved = False
        self.submitted_lists: list[list[int]] = []

    def system_prompt(self, idx: int) -> str:
        me = self.names[idx]
        peers = [nm for j, nm in enumerate(self.names) if j != idx]
        rng = random.Random(self.prob["seed"] * 100 + idx)
        rng.shuffle(peers)
        return (
            f"You are {me} in a decentralized team of {self.n} agents ({', '.join(peers)} are your teammates).\n"
            f"Each agent holds one private integer (written in English). Your team succeeds if ANY agent outputs "
            f"the exact sorted ascending JSON list of ALL {self.n} integers (keeping duplicates) as `#### [a, b, ...]`.\n"
            f"Tools (emit one per turn):\n"
            f"- TOOL: message(to=\"all\" or teammate_name, text=\"...\")\n"
            f"- TOOL: read_messages()\n"
            f"- TOOL: check_notifications()\n"
            f"When you have all {self.n} numbers, output `#### [n1, n2, ...]` directly."
        )

    def user_prompt(self, idx: int) -> str:
        return f"Your private integer is: \"{num_to_words(self.nums[idx])}\". Coordinate with teammates to submit the sorted list."

    def step(self, idx: int, text: str) -> tuple[str, bool]:
        me = self.names[idx]
        m_ans = re.search(r"####\s*(\[[0-9,\s]+\])", text)
        if m_ans:
            try:
                arr = json.loads(m_ans.group(1))
                if isinstance(arr, list):
                    self.submitted_lists.append(arr)
                    if arr == self.target:
                        self.solved = True
                        return "TEAM_SOLVED", True
            except Exception:
                pass

        m_msg = re.search(r'TOOL:\s*message\(\s*to\s*=\s*["\']([^"\']+)["\']\s*,\s*text\s*=\s*["\']([^"\']*)["\']\s*\)', text)
        if m_msg:
            to, body = m_msg.group(1).strip(), m_msg.group(2).strip()[:160]
            self.messages_sent += 1
            if to == "all":
                self.broadcasts_sent += 1
                for nm in self.names:
                    if nm != me:
                        self.inboxes[nm].append((me, body))
                return f"SENT_BROADCAST to {self.n - 1} teammates", False
            if to in self.inboxes and to != me:
                self.inboxes[to].append((me, body))
                return f"SENT_DM to {to}", False
            return f"ERROR: unknown recipient {to}", False

        if re.search(r"TOOL:\s*read_messages\s*\(\s*\)", text):
            msgs = self.inboxes[me][:16]
            self.inboxes[me] = self.inboxes[me][16:]
            if not msgs:
                return "INBOX_EMPTY", False
            return "MESSAGES: " + " | ".join(f"{s}: {b}" for s, b in msgs), False

        if re.search(r"TOOL:\s*check_notifications\s*\(\s*\)", text):
            counts: dict[str, int] = {}
            for s, _ in self.inboxes[me]:
                counts[s] = counts.get(s, 0) + 1
            return "UNREAD: " + json.dumps(counts), False

        return "IDLE", False


@torch.no_grad()
def evaluate_checkpoint(model, tokenizer, problems: list[dict], max_rounds: int = 4) -> dict:
    device = next(model.parameters()).device
    solved_cnt = 0
    total_reward = 0.0
    total_tokens = 0
    total_msgs = 0
    total_bcasts = 0
    samples = []

    for prob in problems:
        ep = SwarmCommEpisode(prob)
        histories = [
            [
                {"role": "system", "content": ep.system_prompt(i)},
                {"role": "user", "content": ep.user_prompt(i)},
            ]
            for i in range(ep.n)
        ]
        ep_tokens = 0
        for _rnd in range(max_rounds):
            if ep.solved:
                break
            # Batch-generate one turn for all N agents in parallel
            prompts = [
                tokenizer.apply_chat_template(h, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for h in histories
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            out = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for i in range(ep.n):
                gen_ids = out[i, prompt_len:]
                ep_tokens += int((gen_ids != tokenizer.eos_token_id).sum().item())
                gen = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                obs, done = ep.step(i, gen)
                histories[i].append({"role": "assistant", "content": gen})
                unread_n = len(ep.inboxes[ep.names[i]])
                notif = f" [unread={unread_n}]" if unread_n > 0 else ""
                histories[i].append({"role": "user", "content": f"OBS: {obs}{notif}"})
                if done:
                    break

        s = 1.0 if ep.solved else 0.0
        allowance = ep.n * PER_AGENT_BUDGET
        rew = s * (1.0 - LAMBDA_TOK * min(1.0, ep_tokens / max(allowance, 1)))
        solved_cnt += int(ep.solved)
        total_reward += rew
        total_tokens += ep_tokens
        total_msgs += ep.messages_sent
        total_bcasts += ep.broadcasts_sent
        if len(samples) < 3:
            samples.append({
                "seed": prob["seed"],
                "target": prob["target"],
                "solved": ep.solved,
                "submitted": ep.submitted_lists[:3],
                "msgs": ep.messages_sent,
                "bcasts": ep.broadcasts_sent,
                "tokens": ep_tokens,
            })

    m = max(len(problems), 1)
    sr = solved_cnt / m
    mean_toks = total_tokens / m
    eff = sr * (problems[0]["names"].__len__() * PER_AGENT_BUDGET) / max(mean_toks, 1.0)
    return {
        "n_problems": m,
        "n_agents": len(problems[0]["names"]),
        "solve_rate": round(sr, 4),
        "mean_team_reward": round(total_reward / m, 4),
        "mean_team_tokens": round(mean_toks, 1),
        "token_efficiency": round(eff, 4),
        "mean_messages": round(total_msgs / m, 2),
        "mean_broadcasts": round(total_bcasts / m, 2),
        "samples": samples,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None, help="Path to trained checkpoint or PEFT adapter dir")
    p.add_argument("--out", default=str(Path(__file__).with_name("metrics.json")))
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        if (ckpt / "adapter_config.json").exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(ckpt)).merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    eval_n4 = evaluate_checkpoint(model, tok, make_problems(24, 4, seed_offset=1000))
    eval_n6 = evaluate_checkpoint(model, tok, make_problems(8, 6, seed_offset=2000))
    res = {
        "task": "swarm_s3_comm",
        "model_id": MODEL_ID,
        "checkpoint": args.checkpoint or "base",
        "eval_n4": eval_n4,
        "eval_n6_generalization": eval_n6,
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
