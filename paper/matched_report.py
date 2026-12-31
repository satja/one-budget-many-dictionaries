"""Recompute the complete matched validation pool and cap/guard sensitivities."""
import hashlib
import json
import re
from statistics import mean

from dtesrc.paths import REPO_ROOT, RESULTS
from paper_diagnostic_tables import LABELS, write_table
from paper_tests_report import BUDGETS
from validation_report import read

PLAN = REPO_ROOT / "configs/y1r5-freeze.json"
SEEDS = (1, 2, 3)


def saving(reference, method):
    return mean(100 * (1 - m / b) for b, m in zip(reference, method))


def matched(corpus, cells):
    runs = [read(f"revision-fair-all-{corpus}-s{seed}") for seed in SEEDS]
    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    for seed, run in zip(SEEDS, runs):
        if (run["seed"], run["dataset"], run["pool"], run["source_plan_sha256"], run["roundtrip"]) != (
                seed, corpus, "all", digest, True):
            raise ValueError(f"{corpus} seed {seed}: mismatched baseline run")
    for cell in cells:
        kib = cell["kib"]
        rows = []
        for run in runs:
            selected = [r for r in run["results"] if r["kib"] == kib]
            expected = set(cell["validation_totals"]) - {"none"}
            if len(selected) != len(expected) or {r["comparator"] for r in selected} != expected:
                raise ValueError(f"{corpus} at {kib}: incomplete comparator grid")
            for r in selected:
                if len(r["subblocks"]) != 20 or sum(r["subblocks"]) != r["compressed_bytes"]:
                    raise ValueError("invalid sub-block totals")
                if sum(g.get("dictionary", {}).get("bytes", 0) for g in r["groups"]) > kib * 1024:
                    raise ValueError("oversized dictionary set")
            rows.append({r["comparator"]: r for r in selected})
        totals = cell["validation_totals"].copy()
        for key in rows[0]:
            if totals[key] != sum(row[key]["original_bytes"] for row in rows):
                raise ValueError("original comparator bytes disagree")
            totals["six/" + key] = sum(row[key]["compressed_bytes"] for row in rows)
        winner = min(totals, key=lambda k: (totals[k], k))
        if not winner.startswith("six/"):
            raise ValueError("winner needs an ordinary-training label in the table")
        key = winner[4:]
        values = [row[key]["compressed_bytes"] for row in rows]
        method = [r["validation_bytes"] for r in cell["roles"]["method"]]
        old = [r["validation_bytes"] for r in cell["roles"]["strongest"]]
        yield dict(corpus=corpus, kib=kib, comparator=winner, reference=values, method=method,
                   gain=saving(values, method), conventional_gain=saving(old, method))


def sensitivity(corpus, cells):
    rows = []
    for cap in (32, 128, 0):
        if cap == 0:
            prefix = "2026-11-30-v3"
        elif corpus in ("otel-demo-logs", "rcaeval-re3-logs") or (cap == 128 and corpus.startswith("rcaeval")):
            continue
        else:
            prefix = f"revision-cap{cap}"
        runs = [read(f"{prefix}-{corpus}-s{s}") for s in SEEDS]
        for s, run in zip(SEEDS, runs):
            if run["seed"] != s or run["dataset"]["corpus_id"] != corpus:
                raise ValueError("sensitivity seed or corpus mismatch")
            if cap and (run["settings"]["max_units"] != cap-1 or run["settings"]["min_gain_pct"] != 1):
                raise ValueError("cap or guard mismatch")
        effects = []
        for cell in cells:
            variant = [next(r["compressed_bytes"] for r in run["results"] if r["budget"] == 1024*cell["kib"])
                       for run in runs]
            effects.append(saving(variant, cell["method"]))
        if cap or any(effects):
            rows.append([LABELS[corpus], str(cap) if cap else "No guard", *[f"{v:+.2f}" for v in effects]])
    return rows


def rule_label(comparator):
    if comparator == "six/fastcover-tuned/recent":
        return "One dictionary"
    match = re.fullmatch(r"six/(?:default|tuned)/mining-(source|host|type)(\d*)-(equal|total)", comparator)
    if not match:
        raise ValueError(f"Unknown validation winner: {comparator}")
    key, cap, allocation = match.groups()
    group = {"source": "Source", "host": "Host", "type": "Log type"}[key]
    if cap:
        group += f"-{cap}"
    shares = "equal" if allocation == "equal" else "prop."
    return f"{group} {shares}"


def main():
    plan = json.loads(PLAN.read_bytes())
    summary, effects, report = [], [], []
    for corpus, label in LABELS.items():
        cells = list(matched(corpus, [c for c in plan["cells"] if c["corpus"] == corpus]))
        if tuple(c["kib"] for c in cells) != BUDGETS:
            raise ValueError(corpus)
        summary.append([label, *[rule_label(c["comparator"]) for c in cells]])
        effects.extend(sensitivity(corpus, cells))
        report.extend(cells)
    headers = [f"{k} KiB" for k in BUDGETS]
    write_table("matched.tex", ["Stream", *headers], summary)
    write_table("sensitivity.tex", ["Corpus", "Variant", *headers], effects)
    lines = ["# Matched validation comparison", "",
             "All choices minimize summed frame bytes over seeds 1–3. Positive means fewer tree bytes.",
             "", "| Corpus | KiB | selected comparator | conventional gain (%) | matched gain (%) |",
             "|---|---:|---|---:|---:|"]
    for c in report:
        lines.append(f"| {c['corpus']} | {c['kib']} | {c['comparator']} | {c['conventional_gain']:+.3f} | {c['gain']:+.3f} |")
    (RESULTS / "revision-matched-report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
