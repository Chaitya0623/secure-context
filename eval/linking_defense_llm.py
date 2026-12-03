"""Model checks for the firm-wide meeting-brief format from eval/linking_defense.py.

1. Answer quality. Gemini writes the meeting brief from the firm-wide format (no notes; clients
   who would stand out get no client context) and a separate judge grades it against the
   full-context brief, exactly as in eval/llm_eval.py. Today's brief is graded with and without
   its notes summary, since the linking test drops notes and notes alone would link every session.
2. Model linker against lookalikes. Gemini sees a client's last-quarter context and a lineup of
   10 this-quarter contexts: the same client plus the 9 other clients the script linker scores
   as most similar. Random lineups would be easy whenever the format groups clients together;
   lookalikes test whether a model can separate clients that share a format.

    GOOGLE_CLOUD_PROJECT=<project> python3 eval/linking_defense_llm.py --n 30 --link-n 50

Writes eval/results_real/linking_defense_llm_quality.csv, linking_defense_llm_link.csv and
linking_defense_llm_summary.csv.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from linking_defense import DEFAULT, SEARCH, card, field_text, firm_wide_policy, numbers  # noqa: E402
from llm_eval import JUDGE, evaluation_session  # noqa: E402
from session_linking import PROMPT, drift  # noqa: E402
from secure_context import real_data  # noqa: E402
from secure_context.detect import CRMDictionaryDetector, EnsembleDetector, RegexDetector  # noqa: E402
from secure_context.llm import get_backend  # noqa: E402
from secure_context.pipeline import Pipeline  # noqa: E402
from secure_context.privacy import KEngine  # noqa: E402
from secure_context.vault import SplitStorage  # noqa: E402

TASK = "meeting_prep"


def levels_for(chosen):
    return dict(DEFAULT, **chosen, location="drop", occupation="drop", notes="drop")


def lines(c, lv):
    return "\n".join(f"{f}: {t}" for f, t in card(c, lv, False))


def lookalikes(i, old_cards, new_cards, n):
    """Indices of the n other clients whose this-quarter card the script scores closest to client i's old card."""
    o_set, o_nums = set(old_cards[i]), numbers(old_cards[i])

    def score(j):
        n_j = numbers(new_cards[j])
        dist = sum(abs(a - b) for a, b in zip(o_nums, n_j)) + 100 * abs(len(o_nums) - len(n_j))
        return (-len(o_set & set(new_cards[j])), dist, random.Random(j).random())
    return sorted((j for j in range(len(new_cards)) if j != i), key=score)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gemini")
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge-model", default="gemini-3.1-pro-preview")
    ap.add_argument("--n", type=int, default=30, help="clients for the quality check")
    ap.add_argument("--link-n", type=int, default=50, help="target clients for the model linker")
    ap.add_argument("--book", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    llm = get_backend(args.backend, args.model)
    judge = get_backend(args.backend, args.judge_model)
    directory, book = real_data.load_real_environment(n_clients=args.book)
    combos = [dict(zip(SEARCH, lv)) for lv in itertools.product(*SEARCH.values())]
    texts = {(f, lv): [field_text(c, f, lv, False) for c in book] for f in SEARCH for lv in SEARCH[f]}
    firm, policy, sup = firm_wide_policy(book, False, texts, combos)
    print(f"model: {llm.name}   judge: {judge.name}   firm-wide format: {policy}, sends nothing for {sup:.1%}",
          flush=True)
    today = {f: DEFAULT[f] for f in SEARCH}

    # 1. Answer quality
    clients = book[:args.n]
    storage = SplitStorage(EnsembleDetector([RegexDetector(), CRMDictionaryDetector()]))
    ctx_ids = [storage.ingest(c) for c in clients]
    pipe = Pipeline(storage, KEngine(directory), llm)
    conditions = {
        "full": lambda i: None,
        "default": lambda i: None,
        "today, no notes": lambda i: levels_for(today),
        "firm-wide format": lambda i: levels_for(firm[i]),
    }

    def answer(job):
        name, i = job
        c, ctx = clients[i], ctx_ids[i]
        mode = name if name in ("full", "default") else "default"
        tag = name if name in ("full", "default") else f"linkdef {name}"
        tr = pipe.run(c, ctx, TASK, mode=mode, session=evaluation_session(f"{tag}:{c.client_id}:{TASK}"),
                      levels=conditions[name](i))
        return dict(client=c.client_id, condition=name, answer=tr.rehydrated, sent_nothing=name == "firm-wide format"
                    and all(v == "drop" for v in firm[i].values()))

    jobs = [(name, i) for name in conditions for i in range(len(clients))]
    q = pd.DataFrame([answer(j) for j in jobs])  # the pipeline is not thread-safe
    print(f"answers: {len(q)}", flush=True)
    ref = q[q.condition == "full"].set_index("client").answer

    def grade(r):
        if r.condition == "full":
            return 5
        g = judge.complete("You are a strict, consistent grader.", JUDGE.format(ref=ref[r.client], cand=r.answer))
        m = re.search(r"[1-5]", g)
        return int(m.group(0)) if m else None
    with ThreadPoolExecutor(args.workers) as ex:
        q["judge_score"] = list(ex.map(grade, q.itertuples()))
    out = ROOT / "eval" / "results_real"
    q.to_csv(out / "linking_defense_llm_quality.csv", index=False)
    print(q.groupby("condition", sort=False).judge_score.agg(["mean", "count"]).round(2).to_string(), flush=True)

    # 2. Model linker against lookalikes
    rng = random.Random(args.seed)
    later = {c.client_id: drift(c, rng) for c in book}
    formats = {"today's meeting brief (no notes)": [today] * len(book), "firm-wide format": firm}
    pick_rng = random.Random(args.seed + 1)
    link_jobs = []
    for fname, chosen in formats.items():
        old_cards = [card(c, lv, False) for c, lv in zip(book, chosen)]
        new_cards = [card(later[c.client_id], lv, False) for c, lv in zip(book, chosen)]
        for i in range(args.link_n):
            cands = lookalikes(i, old_cards, new_cards, 9) + [i]
            pick_rng.shuffle(cands)
            old = lines(book[i], chosen[i])
            lineup = [lines(later[book[j].client_id], chosen[j]) for j in cands]
            link_jobs.append((fname, book[i].client_id, old, lineup, cands.index(i),
                              sum(new_cards[j] == new_cards[i] for j in cands)))

    def link(job):
        fname, cid, old, lineup, pos, same = job
        text = "\n\n".join(f"[{k + 1}]\nClient ref: <PERSON_{k:06x}>\n{x}" for k, x in enumerate(lineup))
        reply = llm.complete("Answer with JSON only.",
                             PROMPT.format(old=f"Client ref: <PERSON_ffffff>\n{old}", lineup=text))
        try:
            g = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
            m = str(g.get("match", "")).strip().upper()
            pick = int(m) - 1 if m.isdigit() else None
            parsed = True
        except (ValueError, TypeError):
            pick, parsed = None, False
        return dict(format=fname, client=cid, answer=pos, pick=pick, parsed=parsed, correct=pick == pos,
                    said_none=parsed and pick is None, identical_in_lineup=same)
    with ThreadPoolExecutor(args.workers) as ex:
        lk = pd.DataFrame(list(ex.map(link, link_jobs)))
    lk.to_csv(out / "linking_defense_llm_link.csv", index=False)

    summary = [dict(check="quality", condition=k, value=v) for k, v in
               q.groupby("condition", sort=False).judge_score.mean().items()]
    for fname, g in lk.groupby("format", sort=False):
        summary += [dict(check="model linker, lookalike lineup of 10", condition=fname, value=g.correct.mean()),
                    dict(check="lineup contexts identical to the target's", condition=fname,
                         value=g.identical_in_lineup.mean()),
                    dict(check="model said NONE", condition=fname, value=g.said_none.mean()),
                    dict(check="unparsed", condition=fname, value=1 - g.parsed.mean())]
    s = pd.DataFrame(summary)
    s.to_csv(out / "linking_defense_llm_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
