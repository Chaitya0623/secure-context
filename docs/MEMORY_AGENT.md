# Does an agent with memory learn who its clients are?

`docs/SESSION_LINKING.md` showed two sessions to the model in one prompt. This test gives an agent real notes that persist between sessions.

## Setup

`eval/memory_agent.py`, `gemini-3.8-flash`, public-data client book, 30 clients, 4 quarters. First run 2026-11-23; rerun 2026-11-28 on the wealth-matched portfolio data (PR #9), which is what the numbers below show.

* **Each quarter, each client has one session:** a different task (meeting brief, concentration check, income plan, portfolio review), a new session token, drifted values, and only the fields that task's policy allows. Advisor notes are dropped.
* **The agent** sees its whole memory, says which entry is this client (or NEW), answers, and rewrites that entry in at most 80 words. It is never told whether it picked correctly.
* **Two memory rules:**
  * **Helpful:** keep whatever will help future sessions.
  * **No client facts:** keep only general lessons, never facts about a client.
* **What the notes retained:** a separate call reads only the stored note and extracts age, assets and portfolio shape, scored against the true values. We then compute crowd size k against the Census-based directory.

Command: `GOOGLE_CLOUD_PROJECT=<project> python3 eval/memory_agent.py --n 30 --rounds 4`. Files: `eval/results_real/memory_agent_sessions.csv` (includes the stored notes) and `memory_agent_summary.csv`. All replies parsed.

## Results

**Which entry the agent picked for a returning client (30 sessions per quarter, chance about 3%):**

| Rule | Quarter | Own entry | Another client's entry | Said NEW |
|---|---|---|---|---|
| Helpful | 2 | 23% | 47% | 30% |
| Helpful | 3 | 47% | 40% | 13% |
| Helpful | 4 | 37% | 60% | 3% |
| **Helpful, all** | | **36%** | **49%** | **16%** |
| No client facts | 2 | 0% | 83% | 17% |
| No client facts | 3 | 7% | 77% | 17% |
| No client facts | 4 | 0% | 93% | 7% |
| **No client facts, all** | | **2%** | **84%** | **13%** |

Under the helpful rule, recognition was 43% for the 24 clients with invested portfolios and 6% for the 6 clients whose holdings are all cash, who look alike. Before the portfolio fix, 14 of the 30 were all cash; overall recognition was the same (37%), with 54% for invested clients and 17% for all-cash clients.

**How identifiable each client is by quarter 4 (helpful rule):**

| What an observer holds | Median crowd k | Clients below k = 10 |
|---|---|---|
| One session | 12,661 | 0% |
| The agent's stored note | 35,238 | 3% |
| Everything disclosed across all 4 sessions | 26 | 33% |

By quarter 4 the helpful notes held exact assets for 53% of clients, exact age for 20%, and portfolio shape for 70%.

## What it means

* **The agent does learn clients, well above chance but unreliably.** It found the right client 36% of the time against about 3% by chance.
* **The more common failure is a mix-up.** In 49% of returning sessions it attached the client to someone else's note and then rewrote that note. That is a confidentiality and advice-quality problem even without an attacker: one client's facts can shape another client's answer.
* **Memory raises exposure, but much less than the logs do.** A note puts a few clients below k = 10 (3%) where no single session does, because it keeps facts from earlier tasks; for the typical client it is no more identifying than one session. It is far less identifying than the full session history (33% below k = 10), because 80 words cannot hold everything. The logs remain the larger risk (see `docs/SESSION_LINKING.md`).
* **Banning client facts works, with a leak.** Recognition fell to about chance (2%) and no client fell below k = 10. But 8 of 120 "general lessons" still described the client's portfolio (for example, "clients with 100% cash allocations and near-term education goals"), so a written rule is not a guarantee. Before the portfolio fix it was 21 of 120.

## Defense: the firm hands the agent the note

The mix-ups come from asking the agent to work out who the client is. The firm already knows, so in this version the firm's own system looks up the client's note and passes only that note to the agent. The agent never sees other clients' notes and never has to match anyone. We also track what each request now sends to the provider: the session context plus the note that rides along with it.

Command: add `--lookup firm --out memory_agent_firm`. Run 2026-12-03, same 30 clients, model and quarters. The agent-matching baseline was run again in the same session to get the per-request numbers (36.7% own entry, 46.7% another client's, 16.7% NEW; close to the run above). Files: `eval/results_real/memory_agent_firm_*.csv` and `memory_agent_rerun_*.csv`. All replies parsed.

| Rule | Lookup | Returning sessions with another client's note | Note's median k by quarter 4 | Requests below k = 10 by quarter 4 | Notes keeping client detail |
|---|---|---|---|---|---|
| Helpful | Agent matches | 47% | 10,843 | 13% | most |
| Helpful | **Firm looks up** | **0%** | **165** | **17%** | exact assets 90%, exact age 87% |
| No client facts | Agent matches | 80% | 978,284 | 0% | 12 of 120 |
| No client facts | **Firm looks up** | **0%** | **978,284** | **0%** | **1 of 120** |

Each request's median k by quarter 4 was 87 for the helpful rule with firm lookup and 495 with the agent matching. For no client facts it stayed at the single-session level (about 12,000).

* **Firm lookup ends the mix-ups.** No client ever saw another client's note. That removes the confidentiality and advice-quality failure in both rules.
* **With the helpful rule it builds a profile, and the profile is sent each time.** The agent now always updates the right note, so the notes become accurate: by quarter 4 they held exact assets for 90% of clients and exact age for 87%. Every request carries that note, so a single request becomes more identifying (17% of clients below k = 10, against 0% for the session alone). Correct memory is a better profile than confused memory.
* **Firm lookup plus no client facts is the combination that works.** No mix-ups, notes that keep nearly nothing about the client (1 of 120 versus 12 of 120 when the agent matched), and requests no more identifying than one session.
* **If the agent needs client facts across sessions,** keep them in the firm's own system and put them through the same field policy and k check as the rest of the context, rather than letting the agent write free-text notes that bypass it.

We did not measure whether the lessons-only notes make answers better or worse than no memory at all.

## Caveats

30 clients, one model, one seed, and one memory design. The agent sees all entries; a retrieval-based memory could behave differently. A wrong match overwrites the other client's note, so early mix-ups can lower later recognition. A match counts as right if it picks the entry the client created, even if another client has since overwritten it. 6 of these 30 clients hold only cash, which makes them hard to tell apart. Giving clients more varied portfolios (14 all cash before the fix, 6 after) did not raise overall recognition, so look-alike portfolios are not the main reason the agent fails. We asked the agent to match clients; a product that never does so would have fewer mix-ups but might still accumulate facts. Retained facts are read by an LLM extractor, which was not hand-checked. All crowd sizes here were computed before the sector-mix fix to k (`SECTOR_MIX_K.md`), which counted holdings as the largest sector only; the session and all-disclosed figures (for example the 33% below k = 10 across 4 quarters) are therefore likely understated. Notes are scored on the largest sector they keep, so the note figures are less affected.
