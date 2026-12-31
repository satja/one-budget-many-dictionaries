"""Post-hoc budget ceilings from archived per-budget winners. No corpus access."""
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from statistics import median

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from dtesrc.paths import REPO_ROOT
from matched_report import matched, PLAN as ORIGINAL, saving, SEEDS
from revision_report import (BUDGETS, DIGEST, FROZEN, HEADERS, LABELS, PLAN, RESULTS,
                             compact, read, reductions, write_table)

FIXED = "tuned/mining-source16-total"
VARIANTS = {"equal": "Even", "proportional": "Volume", "label-dp": "Labels", "fixed": "SourceProp"}


@lru_cache(maxsize=24)
def source_run(run, digest):
    if hashlib.sha256((RESULTS / run / "record.json").read_bytes()).hexdigest() != digest:
        raise ValueError(f"{run}: changed source")
    return read(run)["results"]


def calls(row):
    """Count original tuning once, plus every matched retraining attempt."""
    src = row["source"]
    original = source_run(src["run"], src["record_sha256"])[src["row"]]
    return (sum(len(g["tuning"]) for g in original.get("groups", [original])) +
            sum(len(g.get("pick", {}).get("attempts", [])) for g in row["groups"]))


def fit_keys(row):
    """Reuse identical training requests. Assume a dictionary ID can be reassigned."""
    src = row["source"]
    original = source_run(src["run"], src["record_sha256"])[src["row"]]
    name = row["comparator"]
    algo = "cover" if name.startswith("cover-") else "fastcover"
    sample = "suffix" if name == "fastcover-tuned/recent" else "mining+0"
    for old, new in zip(original.get("groups", [original]), row["groups"]):
        members = (row["grouping"].split(":")[0], old.get("members_sha256"))
        if row["grouping"] == "source:1":
            members = ("all", None)
        base = members, old["dict_size"], algo
        for trial in old["tuning"]:
            params = "default" if name.startswith("default/") else json.dumps(trial["params"], sort_keys=True)
            yield base, sample, params
        for trial in new.get("pick", {}).get("attempts", []):
            yield base, trial["tag"], json.dumps(old["params"], sort_keys=True)


def scores(rec, cell, role):
    rows = sorted((r for r in rec["rows"] if r["kib"] == cell["kib"]), key=lambda r: r["seed"])
    keys = [r["keys"][role] for r in rows]
    if tuple(r["seed"] for r in rows) != SEEDS or keys != [
            f"{ref['run']}/{ref['row']}" for ref in cell["roles"][role]]:
        raise ValueError("configuration differs from freeze")
    return np.array([[part[key]["compressed_bytes"] for part in rec["subblocks"]] for key in keys])


def choose(options):
    """Use one nominal size for all seeds, breaking ties towards smaller sizes."""
    return min(options, key=lambda k: (sum(options[k]), k))


def plot_savings(estimates):
    """Plot the unrounded paired estimates used in cap-reserve.tex."""
    streams = ("AIT", "RE3-TT", "RE2-TT", "RE3-OB", "OTel", "Mix", "BGL")
    references = (
        ("single", "Single", "o", "#176786", -0.24),
        ("builtin", "Pool", "s", "#B44F16", 0),
        ("strongest", "Rules", "D", "#503479", 0.24),
    )
    fig = Figure(figsize=(7.1, 3.65))
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    rows = np.arange(len(BUDGETS))
    for ax, stream in zip(axes.flat, streams):
        ax.set_title("BGL (control)" if stream == "BGL" else stream, fontsize=9, loc="left", pad=4)
        for row in rows[1::2]:
            ax.axhspan(row - 0.5, row + 0.5, color="#F1F3F4", zorder=0)
        ax.axvline(0, color="#52575C", linewidth=0.8, zorder=1)
        for tag, name, marker, color, offset in references:
            points, lower, upper = np.array([estimates[stream, k, tag] for k in BUDGETS]).T
            ax.errorbar(points, rows + offset, xerr=(points - lower, upper - points),
                        fmt=marker, color=color, label=name, markersize=3.1,
                        markeredgewidth=0.7, capsize=1.5, elinewidth=0.9)
        ax.set_yticks(rows)
        ax.set_yticklabels(BUDGETS)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xticks([-10, 0, 10, 20, 30])
        ax.set_xlim(-12, 31)
        ax.tick_params(axis="both", labelsize=7, length=0, pad=2, labelbottom=True)
        for spine in ax.spines.values():
            spine.set_visible(False)

    legend = axes[1, 3]
    legend.set_axis_off()
    handles, names = axes[0, 0].get_legend_handles_labels()
    legend.legend(handles, names, title="Reference", loc="center", frameon=False,
                  fontsize=8, title_fontsize=8, labelspacing=0.9)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.12, wspace=0.18, hspace=0.45)
    fig.text(0.012, 0.52, "Budget ceiling (KiB)", rotation=90, va="center", fontsize=8)
    fig.text(0.52, 0.015, "Test bytes saved by Tree (%)", ha="center", fontsize=8)
    with rc_context({"pdf.fonttype": 42}):
        fig.savefig(REPO_ROOT / "paper/figures/savings.pdf", metadata={"CreationDate": None})


def main():
    plan = json.loads(PLAN.read_bytes())
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != plan["source_sha256"]:
        raise ValueError("conventional freeze changed")
    original = json.loads(ORIGINAL.read_bytes())
    boot = plan["bootstrap"]
    rng = np.random.default_rng(boot["seed"])
    seeds = rng.integers(3, size=(boot["resamples"], 3))
    blocks = rng.integers(20, size=(boot["resamples"], 20))
    table, variants, costs, summary = [], [], [], []
    estimates = {}
    tally = defaultdict(list)
    single_check = []
    lines = ["# Budget ceilings, exploratory reanalysis", "",
             f"Archived freeze {FROZEN}. No new held-out scores.",
             "At cap B keep the tree at B. Each reference minimizes summed validation bytes",
             "over the available sizes up to B, breaking ties towards the smaller size.",
             "For a pool this is the minimum over its per-size winners. Positive savings favour the tree.",
             "Intervals use the frozen paired bootstrap. The cap rule was added after viewing the results.",
             "SourceProp uses six-sample tuned FastCOVER on up to 16 source groups with proportional shares.",
             "Even and Volume retain the frontier at their selected size. Labels optimizes sizes on labels.",
             "Calls count seed 1 including failed attempts. Sweep includes original tuning once per layout",
             "and all matched retraining. Distinct requests use grouping key, member list, size, trainer,",
             "parameters and sampling rule including seed offset. IDs can be reassigned in this estimate.",
             "Different sampling rules can still yield the same records.",
             "SourceProp and Sweep accumulate across sizes. Winner rebuilds one layout.", ""]
    for corpus, label in LABELS.items():
        rec = json.loads((RESULTS / f"revision-reserve-{corpus}/record.json").read_bytes())
        if (rec["freeze_sha256"] != DIGEST or rec["frozen_commit"] != FROZEN or rec["dataset"] != corpus
                or rec["data_scored"]["block"] != "reserve" or not rec["roundtrip"] or len(rec["subblocks"]) != 20):
            raise ValueError("inconsistent held-out records")
        cells = {c["kib"]: c for c in plan["cells"] if c["corpus"] == corpus}
        # Verify the per-size minima before taking the minimum across sizes.
        conventional = [c for c in original["cells"] if c["corpus"] == corpus]
        for best in matched(corpus, conventional):
            cell = cells[best["kib"]]
            if (best["comparator"] != cell["strongest"] or
                    best["reference"] != [v["validation_bytes"] for v in cell["roles"]["strongest"]]):
                raise ValueError("matched selection disagrees with freeze")
        fair = [read(f"revision-fair-all-{corpus}-s{i}") for i in SEEDS]
        ab = [read(f"revision-ablation-{corpus}-s{i}") for i in SEEDS]
        for runs in (fair, ab):
            if tuple(r["seed"] for r in runs) != SEEDS or not all(
                    r["roundtrip"] and (r["dataset"] if runs is fair else r["dataset"]["corpus_id"]) == corpus for r in runs):
                raise ValueError("bad validation records")
        trainer = json.loads((RESULTS / f"revision-trainer-{corpus}-s1/record.json").read_bytes())
        replay = {(r["kib"], r["role"]): r["calls"] for r in trainer["results"]}
        counts = {(r["kib"], r["comparator"]): calls(r) for r in fair[0]["results"]}
        keys = {(r["kib"], r["comparator"]): list(fit_keys(r)) for r in fair[0]["results"]}
        if {key: len(v) for key, v in keys.items()} != counts:
            raise ValueError("incomplete fit identities")
        if len(counts) != len(fair[0]["results"]):
            raise ValueError("duplicate layout")
        spacing = r"\addlinespace[2.5pt] " if table else ""
        refs = {
            "single": [f"{spacing}{label} (Single)"],
            "builtin": [f"{label} (Pool)"],
            "strongest": [rf"{label} (\textbf{{Rules}})"],
        }
        val = {tag: [label, name] for tag, name in VARIANTS.items()}
        cost = [label]
        pools = defaultdict(dict)
        lines.extend([f"## {label}", "", "### Held-out reductions (%)", "",
                      "| Cap KiB | Pool | Selected KiB | Rule | Mean [95% interval] |", "|---|---|---|---|---|"])
        details = ["", "### Validation reductions (%) and trainer calls", "",
                   "| Cap KiB | Even KiB / % | Volume KiB / % | Labels KiB / % | SourceProp KiB / % | "
                   "Tree | Winner | SourceProp | Sweep at cap only | Sweep |", "|" + "---|" * 10]
        for k in BUDGETS:
            cell = cells[k]
            method = scores(rec, cell, "method")
            training = [r["validation_bytes"] for r in cell["roles"]["method"]]
            if counts[k, cell["strongest"][4:]] != replay[k, "strongest"]:
                raise ValueError("winner call count differs from serial replay")
            for tag in ("nominal", "strongest", "builtin", "single"):
                role = "strongest" if tag == "nominal" else tag
                pools[tag][k] = [r["validation_bytes"] for r in cell["roles"][role]]
                size = k if tag == "nominal" else choose(pools[tag])
                name = cells[size].get(role, "tuned/mining-source1-total")
                point, lo, hi = reductions(method, scores(rec, cells[size], role), seeds, blocks)
                if label != "BGL":
                    tally[tag].append((point, lo, hi))
                lines.append(f"| {k} | {tag} | {size} | {name} | {point:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
                if tag in refs:
                    estimates[label, k, tag] = point, lo, hi
                    refs[tag].append(f"{size} / {compact(point)} [{compact(lo)}, {compact(hi)}]")
            # Only validation has the six-sample version of the tuned single dictionary.
            six = []
            for run, ref in zip(fair, cell["roles"]["single"]):
                r, = [r for r in run["results"] if r["kib"] == k and
                      r["comparator"] == "tuned/mining-source1-total"]
                if r["source"] != ref or r["original_bytes"] != ref["validation_bytes"]:
                    raise ValueError("unmatched Single training run")
                six.append(r["compressed_bytes"])
            pools["six-single"][k] = six
            if label != "BGL":
                single_check.append([saving(pools[t][choose(pools[t])], training)
                                     for t in ("single", "six-single")])
            row = [str(k)]
            for tag in VARIANTS:
                values = []
                for run in fair if tag == "fixed" else ab:
                    if tag == "fixed":
                        r, = [r for r in run["results"] if r["kib"] == k and r["comparator"] == FIXED]
                    else:
                        r, = [r for r in run["results"] if r["budget"] == k*1024 and r["variant"] == tag]
                    values.append(r["compressed_bytes"])
                pools[tag][k] = values
                size = choose(pools[tag])
                effect = saving(pools[tag][size], training)
                if label != "BGL":
                    tally[tag].append((effect, None, None))
                row.append(f"{size} / {effect:+.3f}")
                val[tag].append(f"{effect:+.2f}" if abs(effect) >= 0.005 else "0.00")
            exact = sum(n for (b, rule), n in counts.items() if b == k)
            sweep = sum(n for (b, rule), n in counts.items() if b <= k)
            fixed = sum(n for (b, rule), n in counts.items() if b <= k and rule == FIXED)
            winner = replay[choose(pools["strongest"]), "strongest"]
            row.extend(map(str, (replay[k, "method"], winner, fixed, exact, sweep)))
            details.append("| " + " | ".join(row) + " |")
            cost.append(f"{fixed:,} / {sweep:,}")
        tree_grid = sum(t["phase"] == "curve" or t["phase"].startswith("method/")
                        for t in trainer["trials"])
        label_grid = ab[0]["curve_calls"] + sum(g["calls"] for r in ab[0]["results"]
                                                 if r["variant"] == "label-dp" for g in r["groups"])
        unique = len({key for group in keys.values() for key in group})
        fixed_unique = len({key for (_, name), group in keys.items() if name == FIXED for key in group})
        # Pair one representative serial replay with the five-size search totals.
        timings = {r["role"]: f"{r['seconds']:.1f}" for r in trainer["results"] if r["kib"] == 128}
        summary.append([label, timings["strongest"], timings["method"],
                        *[f"{n:,}" for n in (fixed, label_grid, tree_grid, unique, sweep)]])
        cost.extend([f"{label_grid:,}", f"{tree_grid:,}", f"{unique:,}"])
        lines.extend(details + ["", f"All five budgets with shared curves, seed 1. "
                                f"Labels {label_grid:,} calls, tree {tree_grid:,} calls. "
                                f"Distinct requests for the fixed rule {fixed_unique:,}, full sweep {unique:,}.", ""])
        table.extend(refs.values())
        variants.extend(val.values())
        costs.append(cost)
    lines.extend(["## Six mixed streams across five budgets", "",
                  "| Reference | Median % | Positive | Entirely above zero | Entirely below zero |",
                  "|---|---|---|---|---|"])
    for tag, values in tally.items():
        if len(values) != 30:
            raise ValueError("incomplete grid")
        points, lower, upper = zip(*values)
        ci = "– | –" if tag in VARIANTS else f"{sum(x > 0 for x in lower)} | {sum(x < 0 for x in upper)}"
        lines.append(f"| {tag} | {median(points):+.4f} | {sum(x > 0 for x in points)} | {ci} |")
    if len(single_check) != 30:
        raise ValueError("incomplete Single comparison")
    ordinary, six = map(median, zip(*single_check))
    lines.extend(["", "### Single on validation only", "",
                  "Median Tree savings on the same 30 mixed-stream validation cases,",
                  "with each version of Single selecting its own size up to the ceiling.",
                  f"Without six-sample search: {ordinary:+.4f}%. With search and re-finalization: {six:+.4f}%."])
    (RESULTS / "revision-cap-report.md").write_text("\n".join(lines)+"\n")
    write_table("cap-reserve.tex", ["Corpus"] + HEADERS, table)
    plot_savings(estimates)
    write_table("cap-validation.tex", ["Corpus", "Variant"] + HEADERS, variants)
    write_table("training-summary.tex", ["Corpus", "Winner (s)", "Tree (s)", "SourceProp", "Labels",
                                         "Tree", "Distinct", "Sweep"], summary)
    write_table("cap-cost.tex", ["Corpus"] + HEADERS + ["Labels", "Tree", "Distinct"], costs)


if __name__ == "__main__":
    main()
