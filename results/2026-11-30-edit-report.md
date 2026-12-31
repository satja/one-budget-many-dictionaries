# Simple content edits on the splitting method's dictionaries (2026-11-30)

Runs: `results/2026-11-26-tree-<corpus>-s<seed>-edit/` (`scripts/edit_test.py` with `tools/dedit.c`,
commit `39036fa`); RESEARCH_DIRECTIONS.md step 2, applied inside the groups of v2 at 32–128 KiB.

The edit set, per group dictionary:
- content cut into about 64 chunks, each chunk's measured utility being the bytes lost when it
  is blanked;
- ordering edits;
- single replacements of the 20 weakest chunks by 3 candidate windows from the group's mining
  records, ranked by a cheap score (training-sample frequency of 8-grams the dictionary lacks);
- batch replacements: the weakest 10% / 25% of chunks, and `greedy` (every single replacement
  with a positive gain on the judge set).

Every variant is finalized with the group's training sample. The judge set is the group's
records in the 16 MB tuning sample. "original" reproduces v2 in all 18 cases. Cells: validation
byte reduction against v2, as mean over seeds 1–3 (min..max) [judge-set change].

## `ait-russellmitchell`

| B | re-finalized control | reversed (8 blocks) | most useful last (8 blocks) | replace weakest 10% | replace weakest 25% | greedy |
|---|---|---|---|---|---|---|
| 32 KiB | +0.29% (+0.2..+0.3) [+0.25] | −4.43% [−4.41] | −4.86% [−5.03] | +1.24% (−0.1..+3.0) [+1.13] | −7.23% (−11.5..−2.0) [−7.19] | +1.56% (+0.8..+2.2) [+1.76] |
| 64 KiB | +0.25% (+0.2..+0.3) [+0.20] | −4.23% [−3.93] | −2.64% [−2.98] | +0.74% (−1.3..+1.9) [+0.64] | −1.62% (−3.6..−0.4) [−1.85] | +0.56% (−1.7..+2.3) [+0.79] |
| 128 KiB | +0.20% (+0.2..+0.3) [+0.18] | −3.03% [−2.61] | −1.54% [−1.71] | +0.59% (+0.2..+1.0) [+0.59] | −3.55% (−7.0..−1.8) [−3.62] | −1.27% (−4.2..+1.3) [−0.72] |

## `rcaeval-re3-tt-logs`

| B | re-finalized control | reversed (8 blocks) | most useful last (8 blocks) | replace weakest 10% | replace weakest 25% | greedy |
|---|---|---|---|---|---|---|
| 32 KiB | +0.53% (+0.2..+0.9) [+0.46] | −2.78% [−3.13] | −2.27% [−2.61] | +1.32% (+0.8..+2.2) [+1.77] | −2.36% (−5.0..−0.2) [−1.85] | −0.04% (−0.2..+0.2) [+1.75] |
| 64 KiB | +0.53% (+0.4..+0.7) [+0.49] | −3.06% [−3.80] | −1.85% [−2.42] | +0.47% (+0.3..+0.6) [+0.43] | −2.83% (−4.7..−1.4) [−2.42] | +0.68% (+0.4..+1.0) [+1.18] |
| 128 KiB | +0.29% (+0.1..+0.4) [+0.24] | −0.91% [−1.67] | −1.77% [−2.22] | +0.17% (−0.8..+1.1) [+0.13] | −1.73% (−3.4..+0.6) [−1.21] | +0.12% (−0.8..+1.5) [+1.22] |

The 64-chunk ordering variants lose 15–22%, mostly because they break matches at the cuts (the
8-block variants above separate the two effects).

## Single replacements

7,000–8,000 per corpus, measured on the judge set with the original entropy tables. About 25–30%
save bytes; the median edit costs about 100–200 bytes. Rank correlation of the measured gain:
0.34–0.49 with the candidate's cheap score, and 0.59–0.75 with the weakness of the replaced chunk
(mostly: weak chunks cost little to lose).

## Reading

- **Few worthwhile edits exist with these candidates.** The best simple refinement (re-finalize,
  then replace the weakest 10% of chunks) gains about 0.5–1.5% at 32 KiB and less at larger
  budgets, with seed-to-seed swings of the same size. Replacing more (25%) hurts everywhere.
  Choosing edits on the judge set (`greedy`) overfits: its judge gains do not carry over to
  validation reliably.
- **FastCOVER's content order is good:** every reordering hurts, also with only 7 cuts.
- **The cheap score ranks edits only moderately** (about 0.35–0.5). Weak chunks are found well by
  measurement, but good replacements are not found by 8-gram frequency.
- By RESEARCH_DIRECTIONS.md, this is the case "few worthwhile edits exist: the candidates or the
  starting dictionary are the limit; prioritize mining (step 3)". Failure of a small local
  search does not show that better content cannot be built. But it gives no evidence yet that
  content selection beyond FastCOVER is a large lever here; the measured large levers remain the
  split, the per-group choice, and period-specific content at large budgets.
- Free small gain: re-finalizing FastCOVER's content with the training sample gives +0.2% to
  +0.5% on every run.
