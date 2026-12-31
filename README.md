# One Budget, Many Dictionaries: Zstandard Compression for Mixed Log Streams

This repository contains the implementation and measurements for the paper.
The method divides a fixed dictionary budget among log sources while keeping
each record independently readable with a standard Zstandard decoder.

## Code

- [Training pipeline](scripts/greedy_split.py)
- [Source grouping and dictionary size allocation](src/dtesrc/splitting.py)
- [Zstandard training and scoring](src/dtesrc/bench.py)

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
