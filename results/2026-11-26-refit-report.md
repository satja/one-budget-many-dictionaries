# Where the remaining room is: retraining a split on different data (2026-11-26)

Runs: `results/2026-11-26-tree-<corpus>-s<seed>-refit/` (`scripts/refit.py`, commit `a7a5ddf`).
The groups, dictionary sizes and FastCOVER parameters stay as v2 of the splitting method chose
them ([report](2026-11-26-greedy-report.md)); only each group's 100× training sample changes.
The `mining` variant reproduces v2 byte for byte in all 30 cases. Cells give the byte reduction
against v2, as mean over seeds 1–3 (min..max); positive = fewer bytes.

- `past`: uniform over mining + scoring (all data before validation)
- `recent`: half from the scoring block (the data just before validation), half from mining
- `scoring`: the scoring block only
- `hindsight`: the validation block itself (a ceiling, not a method; parameters not retuned)

## `ait-russellmitchell`

| B | past | recent | scoring | hindsight |
|---|---|---|---|---|
| 32 KiB | −10.7% (−21.2..−1.6) | −1.8% (−2.8..−0.2) | −0.6% (−1.7..+0.2) | +0.4% (−3.0..+3.3) |
| 64 KiB | −2.8% (−4.0..−1.0) | −1.9% (−2.8..−1.0) | +0.1% (−2.5..+2.6) | +2.8% (−0.3..+7.5) |
| 128 KiB | −2.6% (−3.2..−1.4) | −2.0% (−3.4..−1.2) | −0.9% (−3.4..+1.6) | +5.4% (+1.9..+8.0) |
| 256 KiB | −1.3% (−2.0..−0.6) | +1.3% (+0.4..+2.4) | +1.4% (+0.5..+2.1) | +10.3% (+8.7..+11.0) |
| 512 KiB | −1.3% (−2.6..−0.4) | +1.5% (+0.6..+2.0) | +3.0% (+0.7..+5.2) | +10.4% (+9.2..+11.1) |

## `rcaeval-re3-tt-logs`

| B | past | recent | scoring | hindsight |
|---|---|---|---|---|
| 32 KiB | −5.1% (−8.2..−3.3) | −3.9% (−7.3..−0.3) | −3.2% (−3.9..−2.2) | +6.9% (+4.8..+9.2) |
| 64 KiB | −3.4% (−5.3..−2.3) | −1.9% (−2.8..−1.0) | −2.2% (−4.7..−0.5) | +9.0% (+8.0..+9.8) |
| 128 KiB | −0.7% (−1.2..+0.3) | +1.2% (+0.1..+3.0) | −0.1% (−2.5..+1.9) | +15.8% (+13.2..+18.2) |
| 256 KiB | +0.3% (−1.2..+1.4) | +4.3% (+3.1..+5.4) | +2.8% (+0.2..+4.5) | +20.6% (+19.1..+21.9) |
| 512 KiB | +1.4% (+0.4..+2.8) | +5.8% (+4.6..+7.0) | +4.7% (+3.4..+6.5) | +23.6% (+21.8..+25.3) |

## Reading

- **Fresher training data helps only at large budgets:** +1.5% (AIT) and +4–6% (RE3-TT) at
  256–512 KiB with the recency-weighted sample. At 32–128 KiB it costs 1–5%.
- **More or other data is no free improvement:** with the same sample size and parameters, a
  sample spread over all past data is worse than the mining sample at small budgets, by up to
  21% on one AIT seed. FastCOVER's result swings a lot with the sample, and parameters tuned for
  one sample do not transfer to another.
- **At small budgets the data are not the limit:** even trained on the validation block itself,
  with the chosen parameters, AIT gains only 0.4% at 32 KiB (RE3-TT 7%). What limits small
  dictionaries is how the trainer chooses content and parameters, not which records it sees.
- **At large budgets, period-specific content dominates:** hindsight gives 10% (AIT) and 21–24%
  (RE3-TT); recency recovers about a seventh (AIT) to a quarter (RE3-TT) of it.
