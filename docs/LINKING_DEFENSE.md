# Can we stop sessions from being linked, and what does it cost?

`docs/SESSION_LINKING.md` showed that a few lines of code match the same client's meeting briefs across two quarters for 93% of a firm's 1,000 clients, even though session tokens change. This test tries defenses against that same attacker and measures what each costs in usefulness.

## Setup

`eval/linking_defense.py`, public-data client book of 1,000, no AI calls, 2026-12-03. Command: `python3 eval/linking_defense.py` (about 1 minute). Files: `eval/results_real/linking_defense.csv`, `linking_defense_levels.csv` and `linking_defense_curve.csv`.

* **Sessions and attacker** are the same as the whole-book test in `SESSION_LINKING.md`: two quarters per client with values drifting in between, notes dropped, and a script that links each old context to the most similar new one among all 1,000 clients (ties broken at random).
* **Usefulness** is the deterministic meeting-brief agenda score in `secure_context/tasks.py` (1.0 = every agenda item has the detail it needs), not a model-judged score.
* **Defenses:**
  * **Coarse holdings:** send holdings as the largest sector and a concentration band ("Largest: Broad equity, 35-50%"). Today the "sectors" level sends every sector weight to the percent, which is far more detailed than what the k engine counts for that level.
  * **Per-client firm k:** for each client, pick the most useful brief whose context would be shared by at least 10 of the firm's clients. This is how the adaptive policy chooses today, but against the firm's book instead of the Census.
  * **Firm-wide policy:** one brief format for every client: the most useful one that leaves every client in a crowd of at least 10 of the firm's clients. Clients who would still stand out send no client context, and they then share the empty context, which must also hold 10 or more.
* Each client keeps the same choice in later sessions.

## Results

| Defense | Sessions linked | Usefulness | Clients below k = 10 in the firm |
|---|---|---|---|
| Meeting brief policy (today) | 92.7% | 1.00 | 100% |
| Coarse holdings | 82.6% | 1.00 | 100% |
| Per-client firm k | 21.0% | 0.65 | 56% |
| Per-client firm k, coarse holdings | 27.0% | 0.71 | 73% |
| **Firm-wide policy** | **4.0%** | **0.48** | **0%** |
| **Firm-wide policy, coarse holdings** | **3.0%** | **0.51** | **0%** |

Chance is 0.1%. Every condition keeps at least 99.4% of clients at k of 10 or more against the Census.

**The firm-wide policy at different crowd floors (coarse holdings):**

| Crowd floor | Sessions linked | Usefulness | Clients who send nothing | What the brief contains |
|---|---|---|---|---|
| 2 | 16.9% | 0.66 | 14% | age band, asset bracket, sector, objective, liquidity bracket |
| 3 | 12.8% | 0.60 | 15% | age band, asset bracket, has dependents, objective, liquidity bracket |
| 5 | 7.8% | 0.54 | 17% | age band, asset bracket, objective, liquidity bracket |
| 10 | 3.0% | 0.51 | 13% | age band, asset bracket, sector, has dependents |
| 20 | 1.1% | 0.44 | 16% | age band, asset bracket, sector |

## What it means

* **Linking can be stopped, but only with a firm-wide format.** One brief format for everyone, checked against the firm's own clients, cuts linking from 93% to 3%. It costs about half the brief. With coarse holdings the brief keeps the age band, asset bracket, largest sector and whether there are dependents; objective, risk, horizon, liquidity and the exact household all go, because together they make nearly every client unique within the firm.
* **Choosing per client does not work.** When each client gets their own generalization, other clients send different formats, so the real crowd is far smaller than the one the policy checked (56% of clients end up below 10). The choice itself gives clients away. This is the same side channel `EVALUATION.md` reports for the adaptive policy.
* **Coarser holdings alone barely help** (93% to 83%). The stable answers (objective, risk, horizon, liquidity, household) carry the link. Coarse holdings do make the firm-wide policy slightly more useful, and they fix a mismatch: the k engine already assumes this coarse level when it counts "sectors".
* **There is no free setting.** Even the loosest floor (2) still links 17% of sessions and already costs a third of the brief (0.66). The trade-off is smooth, so the firm can pick its point.
* **In practice this argues for the architectural fixes in `SESSION_LINKING.md`.** A meeting brief at half usefulness is a hard sell. Zero data retention at the provider removes the logs that make linking possible, without touching the brief. The firm-wide policy is the fallback when logs must be kept.

## Caveats

The attacker is the script only; a model could break ties more cleverly, though the firm-wide policy leaves it nothing in the context to separate clients sharing a format. Usefulness is the agenda score, not a model-judged answer; the Gemini quality test (`EVALUATION.md` section 9) was not rerun with these formats. The drift between quarters is our assumption, as in `SESSION_LINKING.md`. The policy is searched over one book of 1,000; a real firm would recompute it as clients change, and a much larger firm would allow more detail at the same crowd floor. Clients who send nothing still get an answer, just a generic one.
