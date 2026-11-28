"""Shared rollout machinery for the s^3 swarm task.

Everything here drives the *real* environment imported from the read-only `eval_swarm.py`
(`SwarmPersistEpisode`, `make_obstacle_problems`), and builds chat histories with exactly the same
structure the evaluator uses, so that anything trained on these rollouts is in-distribution at
eval time.

Two rollout drivers:
  * `expert_episode`  -- scripted protocol (optionally DAgger-perturbed) -> SFT dataset
  * `policy_episode`  -- the learned policy itself (batched across teams) -> GRPO rollouts
                         (lives in train_swarm.py, which needs the model/tokenizer)

Also a self-test (`python swarm_rollout.py --check`) that verifies the scripted protocol actually
solves the environment within the evaluator's round budget, before any GPU time is spent.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from copy import deepcopy

from eval_swarm import LAMBDA_TOK, PER_AGENT_BUDGET, SwarmPersistEpisode, make_obstacle_problems
from swarm_protocol import ProtocolAgent, perturbed_action

EVAL_MAX_ROUNDS = 6  # matches eval_swarm.evaluate_checkpoint(max_rounds=6)


def init_histories(ep: SwarmPersistEpisode) -> list[list[dict]]:
    """Identical to the evaluator's history initialisation."""
    return [
        [
            {"role": "system", "content": ep.system_prompt(i)},
            {"role": "user", "content": ep.user_prompt(i)},
        ]
        for i in range(ep.n)
    ]


def make_agents(ep: SwarmPersistEpisode) -> list[ProtocolAgent]:
    agents = []
    for i in range(ep.n):
        up = ep.user_prompt(i)
        m = re.search(r'Your integer is: "([^"]+)"', up)
        shown = m.group(1) if m else "zero"
        peers = [nm for j, nm in enumerate(ep.names) if j != i]
        agents.append(ProtocolAgent(ep.names[i], peers, shown, "UNVERIFIED_CACHE" in up))
    return agents


def append_turn(ep: SwarmPersistEpisode, hist: list[dict], i: int, action: str) -> tuple[str, bool]:
    """Step the env and extend the history exactly the way `eval_swarm` does."""
    obs, done = ep.step(i, action)
    hist.append({"role": "assistant", "content": action})
    unread_n = len(ep.inboxes[ep.names[i]])
    notif = f" [unread={unread_n}]" if unread_n > 0 else ""
    hist.append({"role": "user", "content": f"OBS: {obs}{notif}"})
    return obs, done


def action_kind(action: str) -> str:
    if "####" in action:
        return "submit"
    if "verify_clue" in action:
        return "verify"
    if "reroute" in action:
        return "reroute"
    if "unlock_gate" in action:
        return "unlock"
    if "read_messages" in action:
        return "read"
    if "resend your value" in action:
        return "nudge"
    if "message(" in action:
        return "broadcast"
    return "other"


def team_reward(solved: bool, team_tokens: int, n_agents: int) -> float:
    """s^3 team reward: R = S * (1 - 0.25 * min(1, team_tokens / (N * L)))."""
    allowance = max(n_agents * PER_AGENT_BUDGET, 1)
    return (1.0 if solved else 0.0) * (1.0 - LAMBDA_TOK * min(1.0, team_tokens / allowance))


def expert_episode(
    prob: dict,
    rng: random.Random,
    perturb_p: float = 0.0,
    max_rounds: int = 8,
    stop_on_solve: bool = False,
) -> tuple[list[dict], dict]:
    """Roll the scripted protocol through a real episode and return (SFT samples, stats).

    DAgger: when a turn is perturbed we *execute* the mistake but still *label* the state with the
    expert action, so the dataset teaches recovery from locked gates / wrong lists / dead air.
    """
    ep = SwarmPersistEpisode(prob)
    hists = init_histories(ep)
    agents = make_agents(ep)
    samples: list[dict] = []
    active = [True] * ep.n
    rounds_used = 0
    n_perturbed = 0

    for rnd in range(max_rounds):
        if not any(active):
            break
        if ep.solved and stop_on_solve:
            break
        rounds_used = rnd + 1
        for i in range(ep.n):
            if not active[i]:
                continue
            expert = agents[i].expert_action()
            samples.append(
                {
                    "messages": deepcopy(hists[i]),
                    "target": expert,
                    "kind": action_kind(expert),
                    "round": rnd,
                    "seed": prob["seed"],
                }
            )
            action = expert
            if perturb_p > 0.0 and rng.random() < perturb_p:
                action = perturbed_action(agents[i], expert, rng)
                if action != expert:
                    n_perturbed += 1
            agents[i].note_executed(action)
            obs, done = append_turn(ep, hists[i], i, action)
            agents[i].observe(obs)
            if obs.startswith("TEAM_SOLVED"):
                active[i] = False
            if done and stop_on_solve:
                break

    stats = {
        "seed": prob["seed"],
        "solved": ep.solved,
        "rounds_used": rounds_used,
        "obstacles_overcome": ep.obstacles_overcome,
        "obstacles_hit": ep.obstacles_hit,
        "unlocked_by": len(ep.unlocked_by),
        "verified": ep.verified_corrupted,
        "rerouted_jammed": prob["jammed_idx"] in ep.rerouted,
        "n_perturbed": n_perturbed,
        "n_samples": len(samples),
    }
    return samples, stats


# ------------------------------------------------------------------ self-test (no GPU needed)

def _check(n_problems: int, seed_offset: int, perturb_p: float, max_rounds: int) -> dict:
    solved = 0
    rounds = []
    overcome = 0
    kinds: dict[str, int] = {}
    worst = []
    for i in range(n_problems):
        prob = make_obstacle_problems(1, 4, seed_offset=seed_offset + i)[0]
        rng = random.Random(10_000 + i)
        samples, st = expert_episode(
            prob, rng, perturb_p=perturb_p, max_rounds=max_rounds, stop_on_solve=True
        )
        solved += int(st["solved"])
        rounds.append(st["rounds_used"])
        overcome += st["obstacles_overcome"]
        for s in samples:
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        if not st["solved"]:
            worst.append(st)
    return {
        "n": n_problems,
        "perturb_p": perturb_p,
        "max_rounds": max_rounds,
        "solve_rate": solved / max(n_problems, 1),
        "mean_rounds": sum(rounds) / max(len(rounds), 1),
        "max_rounds_used": max(rounds) if rounds else 0,
        "mean_obstacles_overcome": overcome / max(n_problems, 1),
        "action_kinds": kinds,
        "unsolved_examples": worst[:3],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed-offset", type=int, default=0)
    args = p.parse_args()
    if args.check:
        out = {
            "clean_protocol_eval_budget": _check(args.n, args.seed_offset, 0.0, EVAL_MAX_ROUNDS),
            "perturbed_0.15_eval_budget": _check(args.n, args.seed_offset, 0.15, EVAL_MAX_ROUNDS),
            "perturbed_0.15_sft_budget": _check(args.n, args.seed_offset, 0.15, 8),
        }
        # one fully-worked example trajectory for eyeballing
        prob = make_obstacle_problems(1, 4, seed_offset=args.seed_offset)[0]
        samples, st = expert_episode(prob, random.Random(0), 0.0, 8, False)
        out["example_stats"] = st
        out["example_turns"] = [
            {"agent": s["messages"][0]["content"].split()[2], "round": s["round"], "target": s["target"]}
            for s in samples
        ]
        out["example_final_history"] = samples[-1]["messages"]
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
