# Counting the full sector mix in k

## The problem

The "sectors" holdings level sends every sector weight to the percent ("Cash 85%; Broad equity 10%; Fixed income 5%"), and the "anonymized" level sends every position's weight, which adds up to the same mix. The k engine counted both as if they revealed only the largest sector and a concentration band ("Cash, over 50%"). So k for every context with holdings was overstated: a person in the directory counted as a match even when the rest of their mix differed from what the AI was told.

## The fix

* `secure_context/data.py`: `sector_mix_key` turns a portfolio into a key of every sector weight above zero; `holdings_summary` returns it as `sector_mix`.
* `secure_context/real_data.py`: every Census person gets `sector_mix` from the same portfolio the client generator would give them (checked: 0 mismatches in 3,000 random people), and each client's row gets the client's own.
* `secure_context/privacy.py`: the k engine matches holdings on `sector_mix` when the population has it, at the sectors, anonymized and exact levels (which stay nested). Without the column it falls back to the old behavior.

`run_real.py --reuse-detection`, `run_combinations.py` and `run_redteam.py` were rerun on the full Census directory.

Follow-ups after merging (2026-12-04):

* `secure_context/combinations.py` had the same shortcut (largest sector and band) for the "sector mix" it calls the level task policies send. It now matches on `sector_mix` too, and its consistency check against `KEngine` (which had stopped matching once household was counted) includes marital status again; agreement is back to 100%. See `COMBINATIONS.md`: inside the firm's book, the sector mix alone now identifies 64% of clients.
* The counterfactual crowd sizes were recomputed from the saved measured needs, without new model calls (`run_counterfactual.py --privacy-only`); see `COUNTERFACTUAL.md`.
* `linking_defense.py` was rerun so its Census column counts the full mix.
* The memory-agent crowd sizes (`MEMORY_AGENT.md`) and the median k columns of the Gemini answer-quality run were computed before the fix and were not recomputed; the session and all-disclosed figures there are likely understated. The Gemini scores, linking rates and attacker results do not depend on the k engine.

## What changes (fixed task policies are today's defaults)

| Result | Before | After |
|---|---|---|
| Meeting brief, clients below k = 10 vs. the Census | 0.6% (median k 11,085) | 25.2% (median k 82) |
| Concentration check, below k = 10 vs. the Census | 0.4% (median k 56,420) | 7.1% (median k 1,984) |
| Portfolio review, below k = 10 vs. the Census | 3.3% (median k 4,749) | 29.9% (median k 197) |
| Income plan (sends no holdings) | 0.3% | 0.3% |
| Fixed policies, identifiable after 12 requests | 17.3% | 52.1% |
| Fixed policies, 12 requests of the three data-heavy tasks | 33.9% | 71.0% |
| Adaptive policy with the tally, after 12 requests | 0% at usefulness 0.994 | 0% at usefulness 0.966 |
| Meeting brief within the firm's 1,000 clients | 59.1% | 94.5% |
| Concentration check within the firm | 11.3% | 65.1% |
| Meeting brief within one advisor's 150 clients | 100% | 100% |

Single-request adaptive usefulness: meeting brief 0.977 (was 1.000), concentration 0.967 (0.999), portfolio review 0.938 (0.994). Masking only still leaves 98.4% unique.

## What it means

* **The fixed task policies protect much less than reported.** "Per-request minimization keeps every client hidden" holds only for the adaptive policy. A quarter of meeting briefs and portfolio reviews identify the client against the Census as they are sent today.
* **The adaptive policy and the tally now carry the result.** They still keep every client at k of 10 or more after 12 requests, at a usefulness cost of about 3%. Before the fix that cost looked like 0.6%, which made the adaptive policy look like a small refinement; it is the main protection.
* **Inside the firm, holdings detail identifies almost everyone.** Even the concentration check now singles out most clients within the firm's book.
* **An alternative to counting it:** send the coarse form instead ("Largest: Cash, over 50%"). That keeps the old numbers true but gives the model less detail; `docs/LINKING_DEFENSE.md` uses this coarse form. This PR measures what is sent today and does not change what is sent.

README, `EVALUATION.md`, `COMBINATIONS.md`, `REDTEAM.md`, `COUNTERFACTUAL.md`, `LINKING_DEFENSE.md` and the slides now use these numbers.
