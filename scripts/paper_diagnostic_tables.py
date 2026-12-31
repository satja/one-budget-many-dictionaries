#!/usr/bin/env python3
"""Build the Y1-R5 corpus and validation tables from archived statistics and run records."""
import json
from statistics import mean

from dtesrc.paths import REPO_ROOT, RESULTS
from multidict_report import pct
from paper_tests_report import measurements

LABELS = {
    "ait-russellmitchell": "AIT", "loghub-bgl": "BGL", "mix-loghub": "Mix",
    "otel-demo-logs": "OTel", "rcaeval-re2-tt-logs": "RE2-TT",
    "rcaeval-re3-logs": "RE3-OB", "rcaeval-re3-tt-logs": "RE3-TT",
}
KIB = 128


def write_table(name, headers, rows):
    layout = "l" + "r" * (len(headers) - 1)
    lines = [r"\begin{tabular}{" + layout + "}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (REPO_ROOT / "paper/tables" / name).write_text("\n".join(lines) + "\n")


def corpus_row(corpus, label):
    stats = json.loads((RESULTS / "corpus_stats" / f"{corpus}.json").read_bytes())
    split = json.loads((REPO_ROOT / "splits/v1" / f"{corpus}.json").read_bytes())
    if stats["records_sha256"] != split["records_sha256"]:
        raise ValueError(f"{corpus}: different corpus versions")
    blocks = {b["name"]: b for b in split["blocks"]}
    train_n = sum(blocks[b]["n_records"] for b in ("mining", "scoring"))
    train_bytes = sum(blocks[b]["record_bytes"] for b in ("mining", "scoring"))
    test = blocks["test1"]
    return [label, f"{train_n:,}", f"{train_bytes / 2**20:,.1f}", f"{test['n_records']:,}",
            f"{test['record_bytes'] / 2**20:,.1f}", f"{stats['n_sources']:,}", f"{stats['mean']:.0f}"]


def budget_row(record):
    row, = [r for r in record["results"] if r["budget"] == KIB * 1024]
    return row


def validation_row(corpus, label):
    rows = [budget_row(r)["levels"] for r in measurements("levels", corpus)]
    levels = [mean(pct(r[level]["single"], r[level]["method"]) for r in rows) for level in ("1", "3", "9")]
    values = [label, *[f"{v:+.1f}" for v in levels]]
    if corpus == "rcaeval-re3-logs":  # No sources held out by its frozen split
        return values + ["---", "---"]
    unseen = [budget_row(r)["unseen"] for r in measurements("unseen", corpus)]
    for route in ("method", "method-probe"):
        gain = mean(pct(r["single"], r[route]) for r in unseen)
        values.append(f"{gain:+.1f}")
    return values


def main():
    write_table("corpora.tex", ["Corpus", "Train records", "MiB", "Test records", "MiB", "Sources", "B/rec."],
                [corpus_row(c, label) for c, label in LABELS.items()])
    write_table("validation.tex", ["Corpus", "L1", "L3", "L9", "Default route", "Probe"],
                [validation_row(c, label) for c, label in LABELS.items()])


if __name__ == "__main__":
    main()
