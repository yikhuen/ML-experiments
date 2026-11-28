"""Observation-driven scripted swarm protocol (expert) for the s^3 persistence task.

This module contains NO ground-truth access: every decision is a pure function of what a single
agent can actually observe in its own chat history (its system/user prompt plus the `OBS: ...`
strings returned by the environment). That property is essential -- it is what makes the expert
*imitable* by a shared decentralized policy, and it is why behaviour cloned from it transfers to
the held-out eval episodes.

The environment itself is imported from the read-only `eval_swarm.py`; nothing here re-implements
or weakens the evaluator's dynamics.

Protocol (each agent, every turn, one tool only -- priority order):
  1. own value flagged UNVERIFIED_CACHE  -> verify_clue()          (obstacle 2: corrupted value)
  2. own value not yet broadcast
       2a. last broadcast was CHANNEL_BLOCKED and not yet rerouted -> reroute(channel="backup")
                                                                     (obstacle 1: jammed channel)
       2b. otherwise                                               -> message(to="all", ...)
  3. have not yet called unlock_gate()   -> unlock_gate()           (obstacle 3: dual-key gate)
  4. know all N-1 teammate values        -> emit "#### [sorted list]" (with a short
                                            selection-sort scratchpad so a 0.6B policy can
                                            actually do the sort reliably)
  5. inbox silent twice in a row         -> nudge teammates to resend
  6. otherwise                           -> read_messages()

Persistence falls out of the priority order: a blocked broadcast, a locked gate, a wrong list or a
parse error never terminate an agent -- it re-enters the ladder and retries until TEAM_SOLVED.
"""

from __future__ import annotations

import random
import re

from eval_swarm import num_to_words

# ---------------------------------------------------------------------------- action strings

A_VERIFY = "TOOL: verify_clue()"
A_REROUTE = 'TOOL: reroute(channel="backup")'
A_UNLOCK = "TOOL: unlock_gate()"
A_READ = "TOOL: read_messages()"
A_NUDGE = 'TOOL: message(to="all", text="resend your value")'


def a_broadcast(value: int) -> str:
    # the word form is kept next to the digits so the policy only ever has to do a *local*
    # word->digit transduction ("twenty = 20") instead of an unanchored conversion; receivers
    # parse the trailing integer.
    return f'TOOL: message(to="all", text="my value is {num_to_words(value)} = {value}")'


def a_dm(to: str, value: int) -> str:
    return f'TOOL: message(to="{to}", text="my value is {num_to_words(value)} = {value}")'


def submit_action(pool: list[int]) -> str:
    """Final answer with a compact selection-sort scratchpad, then the graded `#### [...]` line."""
    lines = [f"have {' '.join(str(v) for v in pool)}"]
    rest = list(pool)
    taken: list[int] = []
    while rest:
        mn = min(rest)
        rest.remove(mn)
        taken.append(mn)
        lines.append(f"take {mn} rest {' '.join(str(v) for v in rest)}" if rest else f"take {mn}")
    lines.append("#### [" + ", ".join(str(v) for v in taken) + "]")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- word -> int
_WORD2NUM = {num_to_words(i): i for i in range(0, 100)}


def words_to_num(w: str) -> int | None:
    return _WORD2NUM.get(w.strip().lower())


# ---------------------------------------------------------------------------- agent state

class ProtocolAgent:
    """Tracks exactly the information an agent can read off its own history."""

    def __init__(self, me: str, peers: list[str], shown_words: str, unverified: bool):
        self.me = me
        self.peers = list(peers)
        self.my_num = words_to_num(shown_words)
        self.needs_verify = unverified
        self.verified = False
        self.broadcast_done = False
        self.channel_blocked = False
        self.rerouted = False
        self.unlocked = False
        self.gate_blocked = False
        self.known: dict[str, int] = {}
        self.empty_reads = 0
        self.nudges = 0
        self.wrong_submits = 0
        self.done = False

    # -- observation parsing -------------------------------------------------
    def observe(self, obs: str) -> None:
        if obs.startswith("VERIFIED_INTEGER"):
            m = re.search(r"\((\d+)\)", obs)
            if m:
                self.my_num = int(m.group(1))
            self.verified = True
            self.needs_verify = False
        elif obs.startswith("REROUTED"):
            self.rerouted = True
        elif obs.startswith("ERROR: CHANNEL_BLOCKED"):
            self.channel_blocked = True
        elif obs.startswith("SENT_BROADCAST"):
            self.broadcast_done = True
        elif obs.startswith("GATE_PROGRESS"):
            self.unlocked = True
        elif obs.startswith("BLOCKED: GATE_LOCKED"):
            self.gate_blocked = True
        elif obs.startswith("MESSAGES:"):
            self.empty_reads = 0
            body = obs[len("MESSAGES:"):]
            for chunk in body.split(" | "):
                chunk = chunk.strip()
                if not chunk:
                    continue
                m = re.match(r"(agent_\d+)\s*:\s*(.*)$", chunk)
                if not m:
                    continue
                sender, text = m.group(1), m.group(2)
                nums = re.findall(r"\d+", text)
                if sender in self.peers and nums:
                    self.known[sender] = int(nums[-1])
        elif obs.startswith("INBOX_EMPTY"):
            self.empty_reads += 1
        elif obs.startswith("WRONG_LIST_RETRY") or obs.startswith("PARSE_ERROR_RETRY"):
            self.wrong_submits += 1
        elif obs.startswith("TEAM_SOLVED"):
            self.done = True

    # -- expert action -------------------------------------------------------
    def expert_action(self) -> str:
        if self.needs_verify and not self.verified:
            return A_VERIFY
        if not self.broadcast_done:
            if self.channel_blocked and not self.rerouted:
                return A_REROUTE
            return a_broadcast(self.my_num)
        if not self.unlocked:
            return A_UNLOCK
        if len(self.known) >= len(self.peers):
            # arrival order (dicts preserve insertion order): the "have ..." scratchpad line is then
            # a plain left-to-right copy of the values as they appear in this agent's own history,
            # which is far easier for a 0.6B policy than an arbitrary permutation.
            pool = [self.my_num] + list(self.known.values())
            return submit_action(pool)
        if self.empty_reads >= 2 and self.nudges < 2:
            return A_NUDGE
        return A_READ

    def note_executed(self, action: str) -> None:
        """Bookkeeping for actions this agent actually emitted (may differ from the expert's)."""
        if action == A_NUDGE:
            self.nudges += 1


# ---------------------------------------------------------------------------- DAgger noise

def perturbed_action(agent: "ProtocolAgent", expert: str, rng: random.Random) -> str:
    """A plausible *mistake* a partially trained policy would make.

    Executing these (while still labelling the state with the expert action) is DAgger: it puts
    recovery states -- locked gate, wrong list, parse error, dead air -- into the SFT distribution
    so the cloned policy knows how to persist out of them instead of stalling.
    """
    choices = ["early_submit", "wrong_list", "idle", "read", "garbled_tool", "dm"]
    kind = rng.choice(choices)
    if kind == "early_submit":
        pool = [agent.my_num if agent.my_num is not None else 1] + list(agent.known.values())
        return submit_action(pool)
    if kind == "wrong_list":
        base = [agent.my_num if agent.my_num is not None else 1] + list(agent.known.values())
        while len(base) < len(agent.peers) + 1:
            base.append(rng.randint(1, 99))
        base[rng.randrange(len(base))] = rng.randint(1, 99)
        return submit_action(base)
    if kind == "idle":
        return "waiting for teammates."
    if kind == "read":
        return A_READ
    if kind == "garbled_tool":
        return "TOOL: message(to=all, text=my value)"
    if kind == "dm" and agent.peers:
        return a_dm(rng.choice(agent.peers), agent.my_num if agent.my_num is not None else 1)
    return expert
