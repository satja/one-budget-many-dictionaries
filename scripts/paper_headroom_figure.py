#!/usr/bin/env python3
"""Plot the seven validation budget curves from the archived tuned FastCOVER runs."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (32, 64, 128, 256, 512)
CORPORA = {
    "ait-russellmitchell": "AIT", "rcaeval-re3-tt-logs": "RE3-TT",
    "rcaeval-re2-tt-logs": "RE2-TT", "rcaeval-re3-logs": "RE3-OB",
    "otel-demo-logs": "OTel", "mix-loghub": "Mix", "loghub-bgl": "BGL",
}


def gain(reference, value):
    return 100 * (reference - value) / reference


def curves(corpus):
    prefix = "2026-11-26-curve" if corpus in ("ait-russellmitchell", "rcaeval-re3-tt-logs") else "2026-11-30-curve"
    single_curve, split_curve, hindsight_curve = [], [], []
    for kib in BUDGETS:
        singles, candidates = [], []
        for seed in (1, 2, 3):
            run = f"{prefix}-{corpus}-{kib}k-s{seed}"
            rec = json.loads((ROOT / "results" / run / "record.json").read_bytes())
            if (rec["data_scored"]["block"], rec["dataset"]["corpus_id"], rec["development_size"], rec["seed"]) != (
                    "validation", corpus, kib * 1024, seed):
                raise ValueError(f"{run}: validation grid mismatch")
            rows = {r["label"]: r for r in rec["results"]}
            singles.append(rows["mining-source1-total"]["compressed_bytes"])
            candidates.append({key: r["compressed_bytes"] for key, r in rows.items()
                               if r["training"] == "mining" and r["n_groups"] > 1 and r["budget"] in ("total", "equal")})
            if seed == 1:
                hindsight = rows["hindsight-source1-total"]["compressed_bytes"]
        if not all(c.keys() == candidates[0].keys() for c in candidates):
            raise ValueError(f"{corpus}, {kib} KiB: split candidates differ across seeds")
        # Match multidict_report.py: one strategy per budget, ranked against the same-size single.
        winner = max(sorted(candidates[0]), key=lambda k: mean(gain(s, c[k]) for s, c in zip(singles, candidates)))
        if kib == 32:
            reference = singles
        single_curve.append(mean(gain(base, s) for base, s in zip(reference, singles)))
        split_curve.append(mean(gain(base, c[winner]) for base, c in zip(reference, candidates)))
        hindsight_curve.append(gain(reference[0], hindsight))
    return single_curve, split_curve, hindsight_curve


def main():
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 4, figsize=(7.1, 3.35), sharex=True, sharey=True)
    styles = [("One dictionary", "#30363b", "o", "-"), ("Best simple split", "#126483", "s", "-"),
              ("Hindsight dictionary", "#a24a16", "^", "--")]
    for ax, (corpus, title) in zip(grid.flat, CORPORA.items()):
        for values, (label, color, marker, style) in zip(curves(corpus), styles):
            ax.plot(range(5), values, label=label, color=color, marker=marker, linestyle=style,
                    linewidth=1.25, markersize=3)
        ax.axhline(0, color="0.62", linewidth=0.65, zorder=0)
        ax.grid(axis="y", color="0.88", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_yticks([-10, 0, 10, 20, 30])
        ax.set_xticks(range(5))
        ax.set_xticklabels(BUDGETS)
        ax.tick_params(labelbottom=True, labelsize=7)
    legend = grid.flat[-1]
    legend.axis("off")
    legend.legend(*grid.flat[0].get_legend_handles_labels(), loc="center left", frameon=False,
                  borderaxespad=0, fontsize=7)
    fig.subplots_adjust(left=.085, right=.985, bottom=.14, top=.92, wspace=.23, hspace=.65)
    fig.text(.5, .012, "Total dictionary budget (KiB)", ha="center")
    fig.text(.013, .53, "Validation bytes saved (%)", va="center", rotation="vertical")
    out = ROOT / "paper/figures/headroom.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
