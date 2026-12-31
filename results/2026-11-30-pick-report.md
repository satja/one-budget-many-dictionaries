# Per-group choice of training sample, judged on held-out recent data (2026-11-30)

Runs: `results/2026-11-26-tree-<corpus>-s<seed>-pick/` (`scripts/pick_variant.py`, commit `b20e7b4`).
v2's groups, sizes and FastCOVER parameters stay fixed. For every group, six candidate
dictionaries are trained: 3 sample seeds (run seed, +100, +200) × 2 sources (`mining`, as the
run; `recent`, half from the earlier half of the scoring block). The candidate that compresses
the group's records in the *later* half of the scoring block best is kept; validation is scored
once. The run's own candidate reproduces v2 byte for byte in all 30 cases. Mean over seeds 1–3
(min..max); positive = fewer bytes than v2.

| B | AIT: chosen vs v2 | AIT: groups choosing recent / another seed | RE3-TT: chosen vs v2 | RE3-TT: groups choosing recent / another seed |
|---|---|---|---|---|
| 32 KiB | +2.3% (+1.7..+3.2) | 12 / 20 of 31 | +0.8% (+0.6..+1.0) | 18 / 16 of 32 |
| 64 KiB | +2.4% (+1.8..+2.7) | 19 / 25 of 42 | +1.3% (+0.6..+2.1) | 34 / 29 of 50 |
| 128 KiB | +1.0% (−0.0..+1.7) | 32 / 30 of 64 | +2.3% (+1.8..+3.2) | 41 / 35 of 56 |
| 256 KiB | +2.6% (+2.0..+3.0) | 48 / 46 of 82 | +3.1% (+2.7..+3.6) | 67 / 51 of 100 |
| 512 KiB | +3.1% (+2.3..+3.6) | 82 / 67 of 133 | +3.4% (+2.7..+3.9) | 85 / 71 of 128 |

(Group counts are summed over the three seeds.)

## Reading

- **FastCOVER is very unstable per group:** across the three sample seeds, a group's bytes on
  the judge set differ by a median 4–10%, and by up to 40–130% for some groups.
- **Choosing per group on held-out recent data pays at every budget:** +0.8% to +3.4%, positive
  on 29 of 30 runs (one at −0.0%). Unlike a blanket recency-weighted sample, which costs 1–5% at
  small budgets (refit diagnostic), the per-group choice uses recency only where it wins on
  later data: about 40% of groups at 32 KiB and 60–65% at 512 KiB.
- Together with v2, the method is now about 5% (AIT) and 1–3% (RE3-TT) better than the best
  hindsight-chosen simple split at most budgets. The comparison is approximate: the gains are
  measured against different references, and the two steps compound.
