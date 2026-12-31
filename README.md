# One Budget, Many Dictionaries: Zstandard Compression for Mixed Log Streams

This repository contains the implementation and measurements for the paper.
The method divides a fixed dictionary budget among log sources while keeping
each record independently readable with a standard Zstandard decoder.

## Rebuild the paper offline

On Linux, use Python 3 with NumPy and Matplotlib, GNU coreutils, Make,
latexmk, pdfLaTeX, BibTeX, TikZ and the TeX Live packages required by acmart.
From the repository root, run

```bash
bash rebuild.sh
```

The script verifies the input checksums, regenerates the tables, figures
and reports, and builds `paper/main.pdf` from the archived measurements.
The offline build requires no raw logs and omits the author byline.

- [Measurement guide](paper/evidence.md) maps paper claims to records and calculations.
- [Reproduction notes](REPRODUCING.txt) describe the experiments and dataset sources.

The archived records retain the original experiment commit identifiers.
Machine names were redacted and the affected file hashes updated for this release.

## How Tree chooses dictionaries

Start with [`greedy_split.py`](scripts/greedy_split.py#L98) for the full training
pipeline in Section 3. The paper uses `--mode tree --min-gain 1 --pick`.
The [reproduction notes](REPRODUCING.txt) cover the processed logs and build
tools needed for training.

1. **Group similar sources.** [`fingerprint`](src/dtesrc/splitting.py#L29)
   counts hashed four-byte sequences. [`linkage_tree`](src/dtesrc/splitting.py#L109)
   builds a hierarchy in which each node is a candidate group.
2. **Measure the benefit of space.** [`cost_point`](scripts/greedy_split.py#L243)
   uses [`train` and `score`](src/dtesrc/bench.py#L104) to measure how many
   compressed bytes each group needs at each dictionary size.
3. **Choose groups and sizes.** [`tree_allocate`](src/dtesrc/splitting.py#L150)
   compares one shared dictionary with the best way to divide space between
   the two children. For predefined groups, [`allocate`](src/dtesrc/splitting.py#L75)
   optimizes sizes alone, as in [Labels](scripts/paper_ablation.py#L168).
4. **Train the final dictionaries.** The [1% guard](scripts/greedy_split.py#L292)
   keeps one dictionary if splitting saves too little on the scoring sample.
   [`final_group`](scripts/greedy_split.py#L366) tries six training samples per
   active group and keeps a re-finalized dictionary only if it improves compression.

For deployment, see [how the writer routes a record](scripts/paper_score.py#L67)
and [how it probes a new source](paper/score_revision.py#L56).

### Try the optimizer without logs

Each example curve maps dictionary size in bytes to compressed bytes.
Size zero means no dictionary. Run this from the repository root with NumPy
installed.

```bash
PYTHONPATH=src python3 - <<'PY'
from dtesrc.splitting import tree_allocate

costs = [
    {0: 10000, 1024: 6000},              # source 0
    {0: 10000, 1024: 5000},              # source 1
    {0: 20000, 1024: 14000, 2048: 12500}, # shared group 2
]
for budget in (1024, 2048):
    print(tree_allocate(2, [(0, 1)], costs, budget))
PY
```

At 1 KiB, sharing wins (14,000 compressed bytes). At 2 KiB, giving each
source 1 KiB wins (11,000 bytes). The function returns the minimum cost
and a list of `(node, dictionary size)` pairs.
