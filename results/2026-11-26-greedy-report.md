# First splitting method: groups and sizes for a total budget (2026-11-26)

Runs: v1 `results/2026-11-26-greedy-<corpus>-s1/` (commit `ce6b29e`); v2
`results/2026-11-26-tree-<corpus>-s<seed>/` (commit `65d9dc9`), both from
`scripts/greedy_split.py`. Validation block, level 3, every record its own frame. The
reference runs are the budget curve `results/2026-11-26-curve-*` with the same seeds.

**Method** (`src/dtesrc/splitting.py`). Only the mining and scoring blocks are used for every
choice:

- *Units:* the 63 largest sources, plus one shared unit for the rest.
- *Similarity tree:* each unit gets a fingerprint of hashed byte 4-grams; average-linkage
  clustering on cosine similarity builds the tree.
- *Cost curves:* for every candidate group and dictionary size from 1 KiB to 512 KiB, FastCOVER
  is trained on the group's mining records (k ∈ {200, 800, 3200}, d = 6) and scored on its
  records in the 16 MB tuning sample.
- *v1:* the best fixed cut of the tree (1, 2, 4, …, 32 groups) with exact size allocation.
- *v2:* the best *frontier* of the tree. Each branch is either one group or split further, and
  the budget is divided exactly, by min-plus convolution up the tree.
- *Final step:* the chosen dictionaries are trained exactly as the baselines are (protocol
  grid), and validation is scored once.

**Columns.** "best simple split" is the best of the curve's 8–12 fixed strategies at that
budget (one per source, host or log type; budget split by bytes or evenly), chosen *with
hindsight on validation*. That makes it an optimistic baseline: the method has to choose
without seeing validation. Percentages are byte reductions, given as mean over seeds 1–3
(min..max).

## `ait-russellmitchell`

| B | v2 vs one dictionary of size B | best simple split vs the same | **v2 vs best simple split** | v2 groups (seeds 1/2/3) | best hindsight split vs one dictionary (seed 1) | v1 vs best simple split (seed 1) |
|---|---|---|---|---|---|---|
| 32 KiB | +7.3% (+6.1..+8.5) | +4.4% (+3.7..+5.4) | **+3.0%** (+1.9..+4.4) | 14 / 15 / 13 | +9.2% | +0.2% |
| 64 KiB | +9.7% (+9.4..+9.9) | +6.7% (+5.9..+8.1) | **+3.2%** (+2.0..+3.9) | 20 / 14 / 13 | +11.9% | −0.1% |
| 128 KiB | +15.0% (+13.8..+16.1) | +12.7% (+12.2..+13.0) | **+2.6%** (+1.8..+3.6) | 23 / 22 / 22 | +22.3% | −2.6% |
| 256 KiB | +14.7% (+13.6..+15.4) | +13.4% (+12.0..+14.2) | **+1.4%** (+0.8..+1.9) | 31 / 28 / 26 | +24.9% | −6.0% |
| 512 KiB | +17.6% (+15.8..+18.8) | +16.0% (+14.2..+17.4) | **+1.8%** (+1.6..+1.9) | 46 / 40 / 50 | +28.8% | −7.0% |

## `rcaeval-re3-tt-logs`

| B | v2 vs one dictionary of size B | best simple split vs the same | **v2 vs best simple split** | v2 groups (seeds 1/2/3) | best hindsight split vs one dictionary (seed 1) | v1 vs best simple split (seed 1) |
|---|---|---|---|---|---|---|
| 32 KiB | +6.7% (+3.2..+9.7) | +7.8% (+5.4..+12.2) | **−1.3%** (−2.9..+1.7) | 18 / 7 / 16 | +20.2% | −0.4% |
| 64 KiB | +10.1% (+9.6..+10.7) | +11.2% (+10.9..+11.3) | **−1.2%** (−1.9..−0.6) | 20 / 19 / 17 | +29.7% | −3.2% |
| 128 KiB | +16.6% (+16.0..+17.9) | +16.3% (+15.0..+17.7) | **+0.4%** (−0.2..+1.2) | 20 / 22 / 20 | +37.0% | +0.4% |
| 256 KiB | +14.3% (+13.3..+14.8) | +14.9% (+13.9..+15.4) | **−0.7%** (−0.8..−0.5) | 33 / 35 / 39 | +35.7% | +0.0% |
| 512 KiB | +14.9% (+14.4..+15.5) | +14.9% (+14.2..+15.5) | **+0.0%** (−0.1..+0.2) | 43 / 44 / 47 | +38.0% | +0.1% |

## Reading

- **v2 picks a good split by itself at every budget.** It beats one dictionary by 7–18% (AIT)
  and 7–17% (RE3-TT), with no strategy chosen by hand.
- **On AIT it beats even the best simple split chosen with hindsight,** at every budget and on
  every seed (+1.4% to +3.2% on average). At 32–64 KiB it closes over half of the gap to the
  hindsight split. At large budgets it closes only 10–25% of it.
- **On RE3-TT it matches the best simple split within about 1%,** slightly below it at small
  budgets. It does not reach into the large hindsight gap (13–23 points), which there comes
  mainly from drift between training and validation, not from the split.
- **v1 → v2:** clustering by byte similarity alone merged AIT's seven Suricata streams (51% of
  the bytes) behind one dictionary. Letting measured savings decide how far to split each
  branch fixes that (from −7% to +1.8% at 512 KiB).
- **Cost:** about 3–5 minutes per corpus and seed on this shared machine for all five budgets
  (127 candidate groups, about 800 trial dictionaries). Timings are not controlled.
