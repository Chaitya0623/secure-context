# Combination risk: harmless alone, identifying together

This builds on the crowd-size engine (`privacy.KEngine`). The engine answers "is this policy safe for this client?". This analysis maps which **combinations** of fields are dangerous, so we know what never to send together, and it checks gaps in how k is computed.

```bash
python3 eval/run_combinations.py   # under a minute; writes eval/results_real/combinations_*.csv and eval/figures_real/combinations_*.png
```

Code: `secure_context/combinations.py`. Tests: `tests/test_combinations.py`.

**Data.** The full public-data environment: 978,284 Census adults and 1,000 Financial-Advisory clients, with each client's portfolio mix matched to their assets (PR #9). Without `scripts/download_data.py` the script falls back to the committed 150K sample, which gives harsher Census-level figures.

**Consistency check.** For the meeting brief's fields (age band, asset bucket, sector mix, marital status), this engine and `KEngine` give the same k for 100% of clients. The occupation-inference result below also agrees with `attribute_inference` (22% vs. a 13% baseline here, compared with 14–23% vs. 13% there).

**Holdings are matched on the full sector mix** (every sector weight, to the percent), which is what the "sectors" level sends, for example "Broad equity 50%; Fixed income 27%; Cash 23%". Until December 2026 both this analysis and `KEngine` matched only the largest sector and a concentration band ("Broad equity, 35–50%"), which overstated k; see [SECTOR_MIX_K.md](SECTOR_MIX_K.md). The numbers below are after that fix.

## 1. Broad details add up, and inside the firm one can be enough

We computed k for **every subset** of the quasi-identifiers: age, location, occupation, assets, holdings, marital status, and (for the firm's book) dependents. Each is taken at the coarse level that task policies actually send: age band, region, occupation group, asset bucket, and sector mix. The table shows the worst subset of each size, as % of clients with k < 10.

| Fields combined | Census (978K) | Firm book (1,000) | One advisor's book (150) |
|---|---|---|---|
| 1 | 5.3% | 64.4% | 86% |
| 2 | 24.9% | 92.7% | 100% |
| 3 | 38.7% | 100% | 100% |
| 4 | 54.3% | 100% | 100% |
| all | 68.6% | 100% | 100% |

![by size](../eval/figures_real/combinations_by_size.png)

- **Census.** The sector mix is the only coarse field that is risky alone (5.3%). Without holdings, even all five other coarse fields together put only 2.4% of clients below k = 10; with it, 68.6%.
- **Fine levels.** At the levels masking sends (exact age, local area, exact occupation), **local area + sector mix** puts 70.9% of clients below k = 10, **local area + occupation** 58.5%, and any four exact fields put essentially everyone there.
- **The firm's book.** Any outsider who knows someone is an LPL client compares against the book, not against Census. There, **the sector mix alone identifies 64% of clients**: portfolios are more varied than ages or regions, and a book of 1,000 has few exact duplicates.

### The network: which pairs are dangerous

![network](../eval/figures_real/combinations_network.png)

Within the firm's book:

| Pair | % of clients with k < 10 |
|---|---|
| Occupation group + sector mix | 93% |
| Age band + sector mix | 86% |
| Region + sector mix | 81% |
| Sector mix + dependents | 78% |
| Sector mix + marital status | 78% |
| Age band + occupation group (no holdings) | 35% |
| Region + occupation group (no holdings) | 24% |

Holdings are the hub. Without them, occupation is: age band + occupation group is the riskiest pair that does not involve holdings.

### Smallest identifying sets

For every client, we found the smallest field combinations that already make them identifiable.

| | Every client has one? | Smallest set size |
|---|---|---|
| Firm book | yes, 100% | 1 field for 65% of clients, 2 fields for 32%, 3 for 4% |
| Census | 69% of clients | 1 field (the sector mix) for 5%, 2 to 4 fields for most of the rest |

The most common minimal sets in the book are `holdings` alone (64% of clients), `age + location + occupation` (40%), `location + occupation + dependents` (36%) and `age + occupation + dependents` (35%). Against Census, the most common are `occupation + holdings` (20%) and `age + occupation + holdings` (13%). This list is a ready-made **deny list of combinations** for the task policies.

Files: `combinations_risk.csv` (all subsets), `combinations_pairs.csv`, `combinations_minimal_sets.csv`, `combinations_by_size.csv`.

## 2. Gap: the household field wasn't counted in k (fixed)

**Status:** fixed. `household` is a quasi-identifier with levels `exact` / `has_dependents` / `drop`. `KEngine` matches it on whatever the reference population records (Census: marital status; the firm's book: marital status and dependents). The adaptive policy holds 0% against Census, choosing "has dependents" or dropping holdings where needed.

When we found it, the meeting-brief policy sent `household="exact"` ("Married, 2 dependents") but `KEngine` ignored it. Meeting brief, % of clients with k < 10, rerun with the full sector mix:

| Household sent as | Census (978K) | Firm book (1,000) | One advisor's book (150) |
|---|---|---|---|
| Not counted (the k engine before the fix) | 12.1% | 86.0% | 93% |
| **As sent: marital + dependents** | n/a | **94.5%** | **100%** |
| Marital status only | 25.2% | 90.1% | 100% |
| "Has dependents" flag only | n/a | 91.2% | 100% |

"n/a" means Census has no dependents field, so an outside attacker can't match on it. The bold row matches `KEngine` (94.5%). Before the sector-mix fix, the same gap read 5.9% to 59.1% in the firm's book; with the full mix, holdings already identify most clients and household adds the rest.

![household](../eval/figures_real/combinations_household_gap.png)

## 3. Gap: k ≥ 10 can still reveal a withheld attribute

k counts how many people match. It doesn't check whether those people **all share the same hidden value**. If the 40 people matching a client are all in the top income band, the attacker learns the income without identifying the client. The standard fixes are l-diversity and t-closeness.

Among clients whose k is already ≥ 10 against Census, this is how often the crowd's most common value is the client's real value with at least 80% confidence:

| Sent | Withheld attribute | Disclosed despite k ≥ 10 | Attacker accuracy vs. baseline |
|---|---|---|---|
| Meeting brief (age band, assets, sector mix, marital) | occupation group | 5.9% | 22% vs. 13% |
| Meeting brief | income band | 13.2% | 46% vs. 34% |
| Concentration check (assets, sector mix) | income band | 14.2% | 40% vs. 33% |
| Five coarse fields | income band | 10.3% | 49% vs. 36% |

With the full sector mix, the crowds are smaller and more alike, so this effect is now clearly visible: about one in eight clients with k ≥ 10 still discloses their income band. The directory's wealth comes from a statistical match to the SCF, which likely understates how strongly real assets track income and occupation; with LPL data we would expect this to be larger. File: `combinations_homogeneity.csv`.

**Proposed fix:** add a second check next to the k floor. Within the matching crowd, no withheld sensitive attribute (income band, occupation group, asset bucket) may have one value above a set share, for example 80%.

## 4. Which fields predict hidden ones

`combinations_inference.csv` gives, for every pair of attributes, the share of uncertainty about one that knowing the other removes (normalized mutual information). The non-trivial links:
- region → state: 76%
- sector mix → asset bucket: 68% (an all-cash mix mostly means small assets)
- income band → asset bucket: 28%
- occupation → income band and age → marital status: about 13%

These are the edges an inference attacker uses. They suggest which withheld fields need the crowd-homogeneity check.

## How to defend against reconstruction

1. **Count every field that's sent, at the detail it's sent.** Household and the full sector mix are now counted; free-text mentions are handled by `KEngine.effective`.
2. **Send holdings coarser when the task allows it.** The largest sector and a concentration band carry most of what a concentration check needs and identify far fewer clients; [LINKING_DEFENSE.md](LINKING_DEFENSE.md) uses this form.
3. **Set the k floor against the firm's own book,** not Census. Inside the book, the sector mix alone identifies most clients.
4. **Keep a combination deny list from the minimal sets,** for example "never send the sector mix with the occupation group". It's cheap to check before the k search and easy for compliance to read.
5. **Add the crowd-homogeneity check** next to the k floor.
6. **Keep the ledger.** Combinations also form across requests: two safe requests that each send one field of a dangerous pair are caught only by the ledger, which already handles this.

## Limitations

- Census person records have marital status but not dependents, so the dependents risk is shown against the firm's book only.
- Wealth and portfolio data are statistically matched, which weakens inference links between financial fields and demographics.
- Portfolios are built from five instruments with whole-percent weights; real portfolios hold more positions, which would make the full mix even more identifying.
- k is an unweighted count of directory records, consistent with `KEngine` as used in `run_real.py`.
