# Can we stop sessions from being linked, and what does it cost?

`docs/SESSION_LINKING.md` showed that a few lines of code match the same client's meeting briefs across two quarters for 93% of a firm's 1,000 clients, even though session tokens change. This test tries defenses against that same attacker and measures what each costs in usefulness.

## Setup

`eval/linking_defense.py`, public-data client book of 1,000, no AI calls, 2026-12-03 (model checks below). Command: `python3 eval/linking_defense.py` (about 1 minute). Files: `eval/results_real/linking_defense.csv`, `linking_defense_levels.csv` and `linking_defense_curve.csv`.

* **Sessions and attacker** are the same as the whole-book test in `SESSION_LINKING.md`: two quarters per client with values drifting in between, notes dropped, and a script that links each old context to the most similar new one among all 1,000 clients (ties broken at random).
* **Usefulness** is the deterministic meeting-brief agenda score in `secure_context/tasks.py` (1.0 = every agenda item has the detail it needs); a model-judged check follows under "Model checks".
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

## Model checks

`eval/linking_defense_llm.py`, `gemini-3.8-flash` answers and attacks, `gemini-3.1-pro-preview` judges, 2026-12-03. Command: `GOOGLE_CLOUD_PROJECT=<project> python3 eval/linking_defense_llm.py --n 30 --link-n 50`. Files: `eval/results_real/linking_defense_llm_*.csv`. All replies parsed. The firm-wide format here is the one that needs no rendering change: age band, asset bracket and objective (6.2% of clients send nothing).

**Answer quality** (meeting brief, 30 clients, 1 to 5 against the full-context brief, graded as in `EVALUATION.md` section 9):

| Context | Score |
|---|---|
| Today's meeting brief | 2.60 |
| Today's meeting brief without the notes summary | 2.60 |
| Firm-wide format | 2.13 |

All three were answered and graded in the same run. The same brief scored 2.53 in `EVALUATION.md` section 9; answers were regenerated here, so the difference is run-to-run variation.

**Model linker against lookalikes** (50 clients; each lineup holds the client and the 9 other clients the script scores as most similar, so chance is 10%):

| Context | Model picks the right client | Lineup contexts identical to the client's |
|---|---|---|
| Today's meeting brief (no notes) | 96% | 1.0 of 10 |
| Firm-wide format | 0% (answered NONE every time) | 9.6 of 10 |

* **The real cost is milder than the agenda score suggests.** Gemini's briefs lose about half a point (2.60 to 2.13), not half their value. The agenda score counts every missing field as a lost agenda item, while the model still writes a reasonable generic brief.
* **Dropping the notes summary costs nothing measurable** here, and notes alone would make every session linkable, so they should not be sent to a provider that keeps logs.
* **A model cannot beat the format.** Against today's brief, Gemini picks the right client from its 9 closest lookalikes 96% of the time. Against the firm-wide format the lineup is nearly all identical contexts, and it declines to guess.

## What it means

* **Linking can be stopped, but only with a firm-wide format.** One brief format for everyone, checked against the firm's own clients, cuts linking from 93% to 3% (and to 0% for a model choosing among lookalikes). By the agenda score it costs about half the brief; Gemini's judge puts the loss at about half a point out of 5. With coarse holdings the brief keeps the age band, asset bracket, largest sector and whether there are dependents; objective, risk, horizon, liquidity and the exact household all go, because together they make nearly every client unique within the firm.
* **Choosing per client does not work.** When each client gets their own generalization, other clients send different formats, so the real crowd is far smaller than the one the policy checked (56% of clients end up below 10). The choice itself gives clients away. This is the same side channel `EVALUATION.md` reports for the adaptive policy.
* **Coarser holdings alone barely help** (93% to 83%). The stable answers (objective, risk, horizon, liquidity, household) carry the link. Coarse holdings do make the firm-wide policy slightly more useful, and they fix a mismatch: the k engine already assumes this coarse level when it counts "sectors".
* **There is no free setting.** Even the loosest floor (2) still links 17% of sessions and already costs a third of the brief (0.66). The trade-off is smooth, so the firm can pick its point.
* **In practice this argues for the architectural fixes in `SESSION_LINKING.md`, with the firm-wide format as the fallback.** It gives up real detail. Zero data retention at the provider removes the logs that make linking possible, without touching the brief. The firm-wide policy is the fallback when logs must be kept.

## Caveats

The attacker is the script only; a model could break ties more cleverly, though the firm-wide policy leaves it nothing in the context to separate clients sharing a format. The model checks use 30 and 50 clients and one model family. The drift between quarters is our assumption, as in `SESSION_LINKING.md`. The policy is searched over one book of 1,000; a real firm would recompute it as clients change, and a much larger firm would allow more detail at the same crowd floor. Clients who send nothing still get an answer, just a generic one.
