"""Reproduce the supplemental allocation analysis from paired archived byte counts."""
import hashlib
import json
from collections import defaultdict
from statistics import median

import numpy as np

from cap_report import VARIANTS, choose, scores
from revision_report import (BUDGETS, DIGEST, FROZEN, HEADERS, LABELS, PLAN, RESULTS,
                             SEEDS, reductions, write_table)

SUPPLEMENT = PLAN.with_name("allocation-freeze.json")
COMMIT = "d082c9e81ac77f92e2428f7d58ec071305e961ad"
PRIMARY = {"single": "Single", "builtin": "Pool", "strongest": "Rules"}


def read_scores(corpus, block, digest):
    run = f"revision-allocation-{block}-{corpus}"
    rec = json.loads((RESULTS / run / "record.json").read_bytes())
    if (rec["run_id"] != run or rec["dataset"] != corpus or rec["data_scored"]["block"] != block or
            rec["freeze_sha256"] != digest or rec["frozen_commit"] != COMMIT or not rec["roundtrip"] or
            len(rec["subblocks"]) != 20 or tuple(rec["seeds"]) != SEEDS or
            rec["validation_match"] != (block == "validation")):
        raise ValueError(f"{run}: inconsistent record")
    return rec


def values(rec, k, tag):
    return np.array([[p[f"{k}/{tag}/{seed}"] for p in rec["subblocks"]] for seed in SEEDS])


def main():
    plan = json.loads(PLAN.read_bytes())
    supplement = json.loads(SUPPLEMENT.read_bytes())
    digest = hashlib.sha256(SUPPLEMENT.read_bytes()).hexdigest()
    if supplement["parent"] != FROZEN or supplement["parent_sha256"] != DIGEST:
        raise ValueError("unrecognized parent")
    rng = np.random.default_rng(plan["bootstrap"]["seed"])
    draws = plan["bootstrap"]["resamples"]
    seeds = rng.integers(3, size=(draws, 3))
    blocks = rng.integers(20, size=(draws, 20))
    table, overview, plain = [], [], []
    lines = ["# Supplemental allocation comparisons", "",
             f"Primary freeze {FROZEN}. Supplement {COMMIT}.",
             "The supplement evaluates previously trained alternatives on the same records.",
             "Sizes minimize total validation bytes across seeds up to each ceiling. Same-frontier",
             "comparisons instead keep the nominal size. Positive savings favour the first arm.",
             "The source-only comparison excludes Mix because its optimized partition uses hosts.",
             "Intervals use paired 95% resampling of seeds and time, conditional on the selected sizes.", ""]
    tallies = defaultdict(list)
    for corpus, label in LABELS.items():
        validation, test = [read_scores(corpus, b, digest) for b in ("validation", "reserve")]
        parent = json.loads((RESULTS / f"revision-reserve-{corpus}/record.json").read_bytes())
        if (parent["frozen_commit"] != FROZEN or parent["freeze_sha256"] != DIGEST or not parent["roundtrip"]
                or parent["records_sha256"] != test["records_sha256"] or parent["data_scored"] != test["data_scored"]
                or validation["binary_sha256"] != test["binary_sha256"]):
            raise ValueError("unaligned scores")
        original = {c["kib"]: c for c in plan["cells"] if c["corpus"] == corpus}
        options = defaultdict(dict)
        rows = {tag: [label, name] for tag, name in VARIANTS.items()}
        direct = [label]
        if label != "Mix":
            rows["source"] = [label, "Labels vs. SourceProp"]
        lines.extend([f"## {label}", "", "| Ceiling | Comparison | Sizes (KiB) | Mean % [95% interval] |",
                      "|---|---|---|---|"])
        cells = supplement["cells"][corpus]
        if tuple(c["kib"] for c in cells) != BUDGETS:
            raise ValueError("incomplete budget grid")
        for cell in cells:
            k, selected = cell["kib"], cell["selected"]
            tree = scores(parent, original[k], "method")
            for tag in VARIANTS:
                observed = values(validation, k, tag).sum(axis=1).tolist()
                if observed != [r["validation_bytes"] for r in cell["roles"][tag]]:
                    raise ValueError("failed rehearsal")
                options[tag][k] = observed
                if choose(options[tag]) != selected[tag]:
                    raise ValueError("selection does not match freeze")
            def compare(key, desc, lhs, rhs, sizes, grid=False):
                point, lo, hi = reductions(lhs, rhs, seeds, blocks)
                if label != "BGL":
                    tallies[key].append((point, lo, hi))
                lines.append(f"| {k} | {desc} | {sizes} | {point:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
                if key == "source" and label != "BGL":
                    n = f"{point:+.2f}"
                    direct.append(r"\textbf{" + n + "}" if lo > 0 or hi < 0 else n)
                if grid:
                    rows[key].append(f"{point:+.2f}" if abs(point) >= 0.005 else "0.00")
            for role, name in PRIMARY.items():
                options[role][k] = [r["validation_bytes"] for r in original[k]["roles"][role]]
                b = choose(options[role])
                compare(role, f"Tree vs {name}", tree, scores(parent, original[b], role), f"{k} / {b}")
            for tag, name in VARIANTS.items():
                b = selected[tag]
                compare(tag, f"Tree vs {name}", tree, values(test, b, tag), f"{k} / {b}", True)
                if tag in ("equal", "proportional"):
                    compare(tag + "-same", f"Tree vs {name}, same frontier", tree, values(test, k, tag), f"{k} / {k}")
            if label != "Mix":
                a, b = selected["label-dp"], selected["fixed"]
                for block, data in (("source", test), ("source-validation", validation)):
                    compare(block, "Labels vs SourceProp" + (" (validation)" if data is validation else ""),
                            values(data, a, "label-dp"), values(data, b, "fixed"), f"{a} / {b}", data is test)
        if len(direct) > 1:
            plain.append(direct)
        table.extend(rows.values())
        lines.append("")
    lines.extend(["## Mixed streams", "", "| Comparison | Cases | Median % | Positive | Above zero | Below zero |",
                  "|---|---|---|---|---|---|"])
    names = {**PRIMARY, **VARIANTS, "equal-same": "Even (same)", "proportional-same": "Volume (same)",
             "source": "Labels vs. SourceProp", "source-validation": "Labels vs. SourceProp (validation)"}
    for key, name in names.items():
        data = tallies[key]
        if len(data) != (25 if key.startswith("source") else 30):
            raise ValueError("incomplete summary")
        mean, lo, hi = zip(*data)
        stats = [str(n) for n in (sum(x > 0 for x in mean), sum(x > 0 for x in lo), sum(x < 0 for x in hi))]
        lines.append(f"| {name} | {len(data)} | {median(mean):+.4f} | " + " | ".join(stats) + " |")
        if key != "source-validation":
            overview.append([name, str(len(data)), f"{median(mean):+.2f}", *stats])
    write_table("allocation-labels.tex", ["Corpus", *HEADERS], plain)
    write_table("allocation-summary.tex", ["Reference", "Cases", "Median", "Wins", "Above", "Below"], overview)
    write_table("allocation-heldout.tex", ["Corpus", "Variant", *HEADERS], table)
    (RESULTS / "revision-allocation-report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
