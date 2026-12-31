#!/usr/bin/env python3
"""Report the validation measurements from the December splitting-paper runs."""
import json
from collections import defaultdict

from dtesrc.paths import RESULTS
from multidict_report import cell, pct

CORPORA = ("ait-russellmitchell", "loghub-bgl", "mix-loghub", "otel-demo-logs",
           "rcaeval-re2-tt-logs", "rcaeval-re3-logs", "rcaeval-re3-tt-logs")
BUDGETS = (32, 64, 128, 256, 512)


def measurements(kind, corpus):
    prefix = "2026-11-30-v3"
    if corpus in ("loghub-bgl", "rcaeval-re3-tt-logs"):
        prefix = "2026-12-01-v3g"
    if kind == "unseen":
        prefix = "2026-12-01-unseen-v3"
    for seed in ((1,) if kind == "batch" else (1, 2, 3)):
        run = f"{prefix}-{corpus}-s{seed}-{kind}"
        record = json.loads((RESULTS / run / "record.json").read_text())
        if (record["data_scored"]["block"], record["dataset"]["corpus_id"], record["seed"]) != (
                "validation", corpus, seed):
            raise ValueError(f"unexpected block, corpus or seed in {run}")
        yield record


def budget_table(rows):
    return ["| comparison | " + " | ".join(f"{b} KiB" for b in BUDGETS) + " |",
            "|---|" + "---|" * len(BUDGETS),
            *["| " + label + " | " + " | ".join(cell(values[b]) for b in BUDGETS) + " |"
              for label, values in rows.items()]]


def level_or_unseen(kind, records):
    rows = defaultdict(lambda: defaultdict(list))
    for rec in records:
        by_budget = {r["budget"] // 1024: r for r in rec["results"]}
        for b in BUDGETS:
            r = by_budget[b]
            if kind == "levels":
                for level in ("1", "3", "9"):
                    data = r["levels"][level]
                    rows[f"level {level}"][b].append(pct(data["single"], data["method"]))
            else:
                u, s = r["unseen"], r["seen"]
                for label, ref, val in (
                    ("unseen, default route vs single", u["single"], u["method"]),
                    ("unseen, probe vs single", u["single"], u["method-probe"]),
                    ("unseen, probe vs default route", u["method"], u["method-probe"]),
                    ("unseen, probe vs method trained with all sources", u["reference-method"], u["method-probe"]),
                    ("seen, default route vs single", s["single"], s["method"]),
                ):
                    rows[label][b].append(pct(ref, val))
    return budget_table(rows)


def batch_table(record):
    sizes = record["batches"]
    lines = ["| budget | order | " + " | ".join(f"N = {n}" for n in sizes) + " |",
             "|---|---|" + "---|" * len(sizes)]
    configs = {r["config"]: r["bytes"] for r in record["results"]}
    for b in (32, 128):
        for order in record["orders"]:
            method = configs[f"method-{b}k"][order]
            single = configs[f"single-{b}k"][order]
            lines.append(f"| {b} KiB | {order} | " + " | ".join(
                cell([pct(single[str(n)]["compressed_bytes"], method[str(n)]["compressed_bytes"])])
                for n in sizes) + " |")
    lines += ["", "Batching without a dictionary compared with the 128 KiB splitting method "
              "at one record per frame (positive means the batch is smaller).", "",
              "| order | " + " | ".join(f"N = {n}" for n in sizes) + " |",
              "|---|" + "---|" * len(sizes)]
    base = configs["method-128k"]["arrival"]["1"]["compressed_bytes"]
    for order, batches in configs["none"].items():
        lines.append(f"| {order} | " + " | ".join(
            cell([pct(base, batches[str(n)]["compressed_bytes"])]) for n in sizes) + " |")
    return lines


def main():
    descriptions = {
        "levels": "Dictionaries trained at level 3. Each row compares the splitting method with one "
                  "dictionary of the same budget at the indicated compression level.",
        "batch": "Seed 1 at level 3. Each cell compares the splitting method with one dictionary at "
                 "the same budget, record order and batch limit. A dictionary change ends a frame. "
                 "Per-source order sorts records by source before batching.",
        "unseen": "Six corpora have held-out sources. The probe uses each new source's first eight "
                  "records to choose its route for subsequent records. The single dictionary excludes "
                  "held-out sources during training. The all-source reference includes them.",
    }
    for kind, description in descriptions.items():
        lines = [f"# Splitting-paper validation results ({kind})", "", description, "",
                 "Positive values mean fewer compressed bytes. " +
                 ("Values are from one run." if kind == "batch" else "Cells show the seed mean and range (seeds 1–3)."), ""]
        for corpus in CORPORA:
            if kind == "unseen" and corpus == "rcaeval-re3-logs":
                continue
            records = list(measurements(kind, corpus))
            lines += [f"## {corpus}", "", *(
                batch_table(records[0]) if kind == "batch" else level_or_unseen(kind, records)), ""]
        (RESULTS / f"2026-12-01-{kind}-report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
