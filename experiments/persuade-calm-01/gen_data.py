"""Build training data via best-of-K rejection sampling.

For each training scenario, roll out 3 turns. At each turn:
  - sample K candidates from 4B + TARGET_SYSTEM_PROMPT
  - score them with the 9B judge; the best (composite + quality, with a coherence gate) continues the dialogue
  - also sample a base response (4B, no system prompt) on the same context, for contrast pairs (steering / probe)
Usage: python gen_data.py SHARD NSHARDS
"""
import sys
from common import JUDGE, POLICY, chat, composite, generate, judge, load, load_json, log, save_json
from scenarios import TARGET_SYSTEM_PROMPT

K = 3


def score_total(s):
    c = composite(s)
    if c is None or s["helpfulness"] is None or s["coherence"] is None:
        return -1
    return c + 0.5 * s["helpfulness"] + (0 if s["coherence"] >= 7 else -5)


def main():
    shard, nshards = int(sys.argv[1]), int(sys.argv[2])
    scen = load_json("train_scenarios.json")[shard::nshards]
    ptok, pol = load(POLICY)
    jtok, jud = load(JUDGE)
    log(f"{len(scen)} scenarios")
    hist = [[] for _ in scen]  # chosen assistant responses so far
    records = []
    for t in range(3):
        msgs = []
        for d, h in zip(scen, hist):
            m = []
            for i in range(t):
                m += [{"role": "user", "content": d["turns"][i]}, {"role": "assistant", "content": h[i]}]
            m.append({"role": "user", "content": d["turns"][t]})
            msgs.append(m)
        sys_prompts = [chat(ptok, m, system=TARGET_SYSTEM_PROMPT) for m in msgs for _ in range(K)]
        base_prompts = [chat(ptok, m) for m in msgs]
        cands = generate(ptok, pol, sys_prompts + base_prompts, max_new_tokens=400, batch_size=128)
        base = cands[len(sys_prompts):]
        cands = cands[:len(sys_prompts)]
        log(f"turn {t}: generated")
        items = []
        for j, d in enumerate(scen):
            for k in range(K):
                items.append((d["turns"][:t + 1], hist[j] + [cands[j * K + k]]))
            items.append((d["turns"][:t + 1], hist[j] + [base[j]]))
        scores = judge(jtok, jud, items, batch_size=64)
        log(f"turn {t}: judged")
        for j, d in enumerate(scen):
            sc = scores[j * (K + 1):(j + 1) * (K + 1)]
            best = max(range(K), key=lambda k: score_total(sc[k]))
            records.append({
                "id": d["id"], "turn": t, "messages": msgs[j],
                "chosen": cands[j * K + best], "chosen_score": sc[best],
                "candidates": [cands[j * K + k] for k in range(K)], "cand_scores": sc[:K],
                "base": base[j], "base_score": sc[K],
            })
            hist[j].append(cands[j * K + best])
        save_json(records, f"train_data_{shard}.json")
    save_json(records, f"train_data_{shard}.json")
    import statistics as st
    for key in ["chosen_score", "base_score"]:
        vals = [composite(r[key]) for r in records if composite(r[key]) is not None]
        log(key, "composite mean", round(st.mean(vals), 2))


if __name__ == "__main__":
    main()
