"""Can we stop a client's sessions from being linked, and what does it cost?

eval/session_linking.py showed that a few lines of code link the same client's meeting
briefs across two quarters for 93% of a firm's 1,000 clients, even though the session
tokens change. This script tests two defenses against that same script attacker:

    coarse holdings   send holdings as the largest sector and a concentration band
                      (what the k engine assumes "sectors" reveals), instead of every
                      sector weight to the percent
    per-client firm k for each client, pick the most useful meeting brief whose context
                      would be shared by at least 10 of the firm's clients if they all sent
                      it (the way the adaptive policy chooses today)
    firm-wide policy  one meeting-brief policy for every client, the most useful one that
                      leaves every client in a crowd of at least 10 of the firm's clients;
                      clients who would still stand out send no client context instead
                      (they then share the empty context, which must also hold 10 or more)

Each client keeps the same choice in later sessions.

Setup, as in session_linking.py: two quarters per client, values drift between them
(holdings weights up to 3 points, assets up to 8%, age up a year for half, goal three
months closer), notes are dropped from every context, and the attacker links each
last-quarter context to the most similar this-quarter context among all 1,000 clients
(most identical lines, then the closest numbers, ties broken at random).

Measured for each condition: share of clients linked correctly, meeting-brief utility
(the deterministic agenda score in secure_context/tasks.py, notes summary included),
and the share of clients below k = 10 against the Census directory.

    python3 eval/linking_defense.py

Writes eval/results_real/linking_defense.csv, linking_defense_levels.csv and linking_defense_curve.csv
(the firm-wide policy with coarse holdings at crowd floors of 2, 3, 5, 10 and 20).
"""
from __future__ import annotations

import argparse
import itertools
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from session_linking import drift  # noqa: E402
from secure_context import real_data  # noqa: E402
from secure_context.policy import CONC_LABEL, FIELDS, TASKS, conc_bucket, value  # noqa: E402
from secure_context.privacy import KEngine  # noqa: E402
from secure_context.tasks import utility  # noqa: E402

TASK = "meeting_prep"
DEFAULT = dict(TASKS[TASK]["default"])
# Fields the meeting brief can send; location, occupation and notes stay dropped.
SEARCH = {f: FIELDS[f].levels for f in ("age", "aum", "holdings", "household", "objective", "risk", "horizon",
                                        "liquidity")}
K_MIN = 10


def coarse_holdings(c):
    g = {}
    for h in c.holdings:
        g[h.group] = g.get(h.group, 0) + h.weight
    group, w = max(g.items(), key=lambda kv: kv[1])
    return f"Largest: {group}, {CONC_LABEL[conc_bucket(w)]}"


def field_text(c, f, lv, coarse):
    if lv == "drop":
        return None
    if f == "holdings" and lv == "sectors" and coarse:
        return coarse_holdings(c)
    return value(c, f, lv)


def card(c, levels, coarse):
    """The context lines a provider would log, without the session token or notes."""
    return tuple((f, t) for f in SEARCH if (t := field_text(c, f, levels[f], coarse)) is not None)


def numbers(lines):
    return [float(x) for _, t in lines for x in re.findall(r"\d+(?:\.\d+)?", t)]


def link_rate(old_cards, new_cards, rng):
    """Share of clients whose last-quarter card is matched to their own this-quarter card."""
    new_sets = [set(c) for c in new_cards]
    new_nums = [numbers(c) for c in new_cards]
    hits = 0
    for i, old in enumerate(old_cards):
        o_set, o_nums = set(old), numbers(old)
        best, ties = None, []
        for j, (s, n) in enumerate(zip(new_sets, new_nums)):
            dist = sum(abs(a - b) for a, b in zip(o_nums, n)) + 100 * abs(len(o_nums) - len(n))
            score = (-len(o_set & s), dist)
            if best is None or score < best:
                best, ties = score, [j]
            elif score == best:
                ties.append(j)
        hits += rng.choice(ties) == i
    return hits / len(old_cards)


def full_levels(chosen):
    return dict(DEFAULT, **chosen, location="drop", occupation="drop", notes="summary")


def per_client_policy(book, coarse, texts, combos):
    """Per client: the most useful levels whose card at least K_MIN firm clients would share."""
    best = [None] * len(book)
    for lv in combos:
        keys = list(zip(*(texts[(f, lv[f])] for f in SEARCH)))
        sizes = Counter(keys)
        for i, c in enumerate(book):
            k = sizes[keys[i]]
            if k < K_MIN:
                continue
            u = utility(TASK, c, full_levels(lv))
            if best[i] is None or (u, k) > (best[i][1], best[i][2]):
                best[i] = (lv, u, k)
    return [b[0] for b in best]


def firm_wide_policy(book, coarse, texts, combos, k_min=K_MIN):
    """One policy for everyone; clients left in a crowd under k_min send nothing instead."""
    nothing = {f: "drop" for f in SEARCH}
    u_nothing = np.array([utility(TASK, c, full_levels(nothing)) for c in book])
    best = None
    for lv in combos:
        keys = list(zip(*(texts[(f, lv[f])] for f in SEARCH)))
        sizes = Counter(keys)
        ok = np.array([sizes[x] >= k_min for x in keys])
        suppressed = int((~ok).sum())
        if 0 < suppressed < k_min:
            continue
        u = np.array([utility(TASK, c, full_levels(lv)) if o else 0.0 for c, o in zip(book, ok)])
        score = float(np.where(ok, u, u_nothing).mean())
        if best is None or score > best[1]:
            best = (lv, score, ok)
    lv, _, ok = best
    return [lv if o else nothing for o in ok], lv, float((~ok).mean())


def evaluate(name, book, later, per_client_levels, coarse, engine, seed):
    old = [card(c, lv, coarse) for c, lv in zip(book, per_client_levels)]
    new = [card(later[c.client_id], lv, coarse) for c, lv in zip(book, per_client_levels)]
    linked = link_rate(old, new, random.Random(seed))
    util = np.array([utility(TASK, c, full_levels(lv)) for c, lv in zip(book, per_client_levels)])
    k_census = np.array([engine.k(c, full_levels(lv), effective=False) for c, lv in zip(book, per_client_levels)])
    sizes = Counter(old)
    k_firm = np.array([sizes[x] for x in old])
    return dict(condition=name, linked=linked, utility_mean=util.mean(), utility_min=util.min(),
                pct_firm_k_lt_10=(k_firm < K_MIN).mean(), firm_k_median=float(np.median(k_firm)),
                pct_census_k_lt_10=(k_census < K_MIN).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    directory, book = real_data.load_real_environment(n_clients=args.book)
    engine = KEngine(directory)
    rng = random.Random(args.seed)
    later = {c.client_id: drift(c, rng) for c in book}
    base = {f: DEFAULT[f] for f in SEARCH}
    print(f"clients: {len(book)}   attacker: script linker over the whole book", flush=True)

    rows, level_rows = [], []
    rows.append(evaluate("meeting brief policy (today)", book, later, [base] * len(book), False, engine, args.seed))
    rows.append(evaluate("coarse holdings", book, later, [base] * len(book), True, engine, args.seed))
    combos = [dict(zip(SEARCH, lv)) for lv in itertools.product(*SEARCH.values())]
    policies = []
    for coarse in (False, True):
        texts = {(f, lv): [field_text(c, f, lv, coarse) for c in book] for f in SEARCH for lv in SEARCH[f]}
        tag = ", coarse holdings" if coarse else ""
        chosen = per_client_policy(book, coarse, texts, combos)
        policies.append(("per-client firm k" + tag, chosen, coarse))
        chosen, lv, sup = firm_wide_policy(book, coarse, texts, combos)
        policies.append(("firm-wide policy" + tag, chosen, coarse))
        print(f"firm-wide policy{tag}: {lv}, sends nothing for {sup:.1%} of clients", flush=True)
    curve = []
    for k_min in (2, 3, 5, 10, 20):
        chosen, lv, sup = firm_wide_policy(book, True, texts, combos, k_min)
        r = evaluate(f"firm-wide, coarse, k >= {k_min}", book, later, chosen, True, engine, args.seed)
        curve.append(dict(k_min=k_min, linked=r["linked"], utility_mean=r["utility_mean"], sends_nothing=sup,
                          policy=", ".join(f"{f}={v}" for f, v in lv.items() if v != "drop")))
    curve = pd.DataFrame(curve)
    for name, chosen, coarse in policies:
        rows.append(evaluate(name, book, later, chosen, coarse, engine, args.seed))
        for f in SEARCH:
            counts = Counter(lv[f] for lv in chosen)
            for lv in SEARCH[f]:
                level_rows.append(dict(condition=name, field=f, level=lv, share=counts[lv] / len(book)))

    df = pd.DataFrame(rows)
    all_exact = {f: FIELDS[f].levels[0] for f in SEARCH}
    full_util = np.mean([utility(TASK, c, full_levels(all_exact)) for c in book])
    df["utility_vs_full"] = df.utility_mean / full_util
    out = ROOT / "eval" / "results_real"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "linking_defense.csv", index=False)
    pd.DataFrame(level_rows).to_csv(out / "linking_defense_levels.csv", index=False)
    curve["utility_vs_full"] = curve.utility_mean / full_util
    curve.to_csv(out / "linking_defense_curve.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(curve.round(3).to_string(index=False))
    lv = pd.DataFrame(level_rows)
    print(lv[lv.share > 0].pivot_table(index=["field", "level"], columns="condition", values="share").round(2)
          .fillna(0).to_string())


if __name__ == "__main__":
    main()
