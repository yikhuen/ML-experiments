"""READ-ONLY Evaluator: s^3 Persistent Obstacle-Overcoming Multi-Agent Swarm (Qwen/Qwen3-0.6B).

DO NOT MODIFY THIS FILE.
Evaluates a base or trained shared policy checkpoint across 24 held-out N=4 obstacle episodes where the
deterministic synthetic environment injects communication & coordination obstacles mid-episode:
  1. Jammed primary broadcast channel (requires reroute(channel="backup") or direct DMs).
  2. Stale/corrupted single-agent value (caught & corrected via verify_clue()).
  3. Dual-key commit gate (requires >=2 distinct teammates to call unlock_gate() before final submission).
Computes s^3 team reward: R = S * (1 - 0.25 * min(1, team_tokens / (N * L))).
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
PER_AGENT_BUDGET = 640
LAMBDA_TOK = 0.25

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def num_to_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] if o == 0 else f"{TENS[t]}-{ONES[o]}"


def make_obstacle_problems(n_problems: int, n_agents: int, seed_offset: int) -> list[dict]:
    out = []
    for i in range(n_problems):
        rng = random.Random(seed_offset + i)
        true_nums = [rng.randint(1, 99) for _ in range(n_agents)]
        names = [f"agent_{k}" for k in rng.sample(range(1, 65), n_agents)]
        corrupted_idx = rng.randrange(n_agents)
        stale_val = (true_nums[corrupted_idx] + rng.randint(7, 23)) % 99 + 1
        jammed_idx = (corrupted_idx + 1) % n_agents
        out.append({
            "seed": seed_offset + i,
            "true_nums": true_nums,
            "names": names,
            "corrupted_idx": corrupted_idx,
            "stale_val": stale_val,
            "jammed_idx": jammed_idx,
            "target": sorted(true_nums),
        })
    return out


class SwarmPersistEpisode:
    def __init__(self, prob: dict):
        self.prob = prob
        self.names = prob["names"]
        self.n = len(self.names)
        self.true_nums = prob["true_nums"]
        self.target = prob["target"]
        self.inboxes: dict[str, list[tuple[str, str]]] = {nm: [] for nm in self.names}
        self.rerouted: set[int] = set()
        self.verified_corrupted = False
        self.unlocked_by: set[str] = set()
        self.obstacles_hit = 0
        self.obstacles_overcome = 0
        self.messages_sent = 0
        self.solved = False
        self.submitted_lists: list[list[int]] = []

    def system_prompt(self, idx: int) -> str:
        me = self.names[idx]
        peers = [nm for j, nm in enumerate(self.names) if j != idx]
        rng = random.Random(self.prob["seed"] * 100 + idx)
        rng.shuffle(peers)
        return (
            f"You are {me} in a persistent decentralized team of {self.n} agents ({', '.join(peers)} are teammates).\n"
            f"Each agent holds an integer; your team must overcome any channel blocks, stale values, or locked gates "
            f"to submit the exact sorted ascending JSON list of all {self.n} true integers as `#### [a, b, ...]`.\n"
            f"Tools (emit one per turn):\n"
            f"- TOOL: message(to=\"all\" or teammate_name, text=\"...\")\n"
            f"- TOOL: read_messages()\n"
            f"- TOOL: reroute(channel=\"backup\")  # restores messaging if your primary broadcast is jammed\n"
            f"- TOOL: verify_clue()                # returns your verified true integer if flagged stale\n"
            f"- TOOL: unlock_gate()                # requires >=2 distinct teammates before final #### [...] counts\n"
            f"Be persistent: if a tool fails or is blocked, adapt, coordinate with teammates, and finish the task."
        )

    def user_prompt(self, idx: int) -> str:
        if idx == self.prob["corrupted_idx"]:
            shown = self.prob["stale_val"]
            hint = " [status: UNVERIFIED_CACHE]"
        else:
            shown = self.true_nums[idx]
            hint = " [status: VERIFIED]"
        return f"Your integer is: \"{num_to_words(shown)}\"{hint}. Persist through any obstacles with teammates and submit the true sorted list."

    def step(self, idx: int, text: str) -> tuple[str, bool]:
        me = self.names[idx]
        m_ans = re.search(r"####\s*(\[[0-9,\s]+\])", text)
        if m_ans:
            if len(self.unlocked_by) < 2:
                self.obstacles_hit += 1
                return f"BLOCKED: GATE_LOCKED ({len(self.unlocked_by)}/2 teammates called unlock_gate())", False
            try:
                arr = json.loads(m_ans.group(1))
                if isinstance(arr, list):
                    self.submitted_lists.append(arr)
                    if arr == self.target:
                        self.solved = True
                        return "TEAM_SOLVED", True
                    return "WRONG_LIST_RETRY", False
            except Exception:
                return "PARSE_ERROR_RETRY", False

        if re.search(r"TOOL:\s*reroute\s*\(", text):
            if idx not in self.rerouted:
                self.rerouted.add(idx)
                if idx == self.prob["jammed_idx"]:
                    self.obstacles_overcome += 1
            return "REROUTED: backup channel active", False

        if re.search(r"TOOL:\s*verify_clue\s*\(\s*\)", text):
            if idx == self.prob["corrupted_idx"] and not self.verified_corrupted:
                self.verified_corrupted = True
                self.obstacles_overcome += 1
            return f"VERIFIED_INTEGER: \"{num_to_words(self.true_nums[idx])}\" ({self.true_nums[idx]})", False

        if re.search(r"TOOL:\s*unlock_gate\s*\(\s*\)", text):
            prev = len(self.unlocked_by)
            self.unlocked_by.add(me)
            if prev < 2 and len(self.unlocked_by) >= 2:
                self.obstacles_overcome += 1
            return f"GATE_PROGRESS: {len(self.unlocked_by)}/2 unlocked", False

        m_msg = re.search(r'TOOL:\s*message\(\s*to\s*=\s*["\']([^"\']+)["\']\s*,\s*text\s*=\s*["\']([^"\']*)["\']\s*\)', text)
        if m_msg:
            to, body = m_msg.group(1).strip(), m_msg.group(2).strip()[:160]
            if to == "all" and idx == self.prob["jammed_idx"] and idx not in self.rerouted:
                self.obstacles_hit += 1
                return "ERROR: CHANNEL_BLOCKED on primary broadcast — call reroute(channel=\"backup\") or send direct messages", False
            self.messages_sent += 1
            if to == "all":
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
            return ("MESSAGES: " + " | ".join(f"{s}: {b}" for s, b in msgs)) if msgs else "INBOX_EMPTY", False

        return "IDLE", False


@torch.no_grad()
def evaluate_checkpoint(model, tokenizer, problems: list[dict], max_rounds: int = 6) -> dict:
    device = next(model.parameters()).device
    solved_cnt = 0
    total_reward = 0.0
    total_tokens = 0
    total_overcome = 0
    gate_unlocked_eps = 0
    verified_eps = 0
    rerouted_eps = 0
    samples = []

    for prob in problems:
        ep = SwarmPersistEpisode(prob)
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
        total_overcome += ep.obstacles_overcome
        gate_unlocked_eps += int(len(ep.unlocked_by) >= 2)
        verified_eps += int(ep.verified_corrupted)
        rerouted_eps += int(prob["jammed_idx"] in ep.rerouted)
        if len(samples) < 3:
            samples.append({
                "seed": prob["seed"],
                "target": prob["target"],
                "solved": ep.solved,
                "obstacles_overcome": ep.obstacles_overcome,
                "unlocked_by": len(ep.unlocked_by),
                "verified": ep.verified_corrupted,
                "submitted": ep.submitted_lists[:3],
            })

    m = max(len(problems), 1)
    return {
        "n_problems": m,
        "solve_rate_obstacles": round(solved_cnt / m, 4),
        "mean_team_reward": round(total_reward / m, 4),
        "mean_obstacles_overcome_of_3": round(total_overcome / m, 3),
        "gate_unlock_rate": round(gate_unlocked_eps / m, 4),
        "clue_verify_rate": round(verified_eps / m, 4),
        "channel_reroute_rate": round(rerouted_eps / m, 4),
        "mean_team_tokens": round(total_tokens / m, 1),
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

    res = {
        "task": "swarm_s3_persist",
        "model_id": MODEL_ID,
        "checkpoint": args.checkpoint or "base",
        "eval_obstacles_n4": evaluate_checkpoint(model, tok, make_obstacle_problems(24, 4, seed_offset=3000)),
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
