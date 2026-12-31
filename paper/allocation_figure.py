"""Show the selected sizes and held-out cost on Online Boutique."""
import hashlib
import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dtesrc.paths import REPO_ROOT, RESULTS
from paper_tests_report import BUDGETS
from cap_report import choose


def main():
    corpus = "rcaeval-re3-logs"
    rec = json.loads((RESULTS / f"revision-reserve-{corpus}/record.json").read_bytes())
    plan = REPO_ROOT / "paper/revision-freeze.json"
    if rec["data_scored"]["block"] != "reserve" or rec["freeze_sha256"] != hashlib.sha256(plan.read_bytes()).hexdigest():
        raise ValueError("unexpected scores")
    validation = {cell["kib"]: [ref["validation_bytes"] for ref in cell["roles"]["strongest"]]
                  for cell in json.loads(plan.read_bytes())["cells"] if cell["corpus"] == corpus}
    selected = [choose({b: v for b, v in validation.items() if b <= cap}) for cap in BUDGETS]
    counts = rec["data_scored"]["end"] - rec["data_scored"]["start"]
    labels = {"method": "Tree", "strongest": "Equal per service"}
    lines = ["# Online Boutique, reserve", "", "Actual serialized sizes and frame bytes per record.",
             "", "| KiB | Seed | Arm | Allocated KiB | Installed bytes | Frame bytes/record |",
             "|---|---|---|---:|---:|---:|"]
    fig, axes = plt.subplots(2, 1, figsize=(3.34, 2.67), sharex=True, gridspec_kw={"height_ratios": [1.35,1]})
    for i, (role, label) in enumerate(labels.items()):
        costs, sizes = [], []
        for kib in BUDGETS:
            rows = [r for r in rec["rows"] if r["kib"] == kib]
            if [r["seed"] for r in rows] != [1,2,3]:
                raise ValueError(kib)
            cost, size = [], []
            for row in rows:
                key = row["keys"][role]
                run, idx = key.rsplit("/", 1)
                result = json.loads((RESULTS / run / "record.json").read_bytes())["results"][int(idx)]
                if role == "strongest" and result["comparator"] != "tuned/mining-source-equal":
                    raise ValueError("reference changed")
                nbytes = sum(g.get("dictionary", {}).get("bytes", 0) for g in result["groups"])
                allocated = sum(g["dict_size"] for g in result["groups"]) / 1024
                if nbytes > 1024*allocated or allocated > kib:
                    raise ValueError("dictionary accounting")
                size.append(nbytes/1024)
                cost.append(sum(part[key]["compressed_bytes"] for part in rec["subblocks"])/counts)
                lines.append(f"| {kib} | {row['seed']} | {label} | {allocated:g} | {nbytes} | {cost[-1]:.5f} |")
            costs.append(mean(cost))
            sizes.append(mean(size))
        for ax, values in zip(axes, (costs, sizes)):
            ax.plot(range(5), values, color=("#135D77", "#AC471B")[i], marker=("o", "s")[i],
                    linestyle=("-", "--")[i], markersize=4, linewidth=1.35, label=("Tree (proposed)", "Equal, full")[i], clip_on=False)
            if role == "strongest":
                capped = [values[BUDGETS.index(b)] for b in selected]
                ax.plot(range(5), capped, color="#533477", marker="^", markerfacecolor="white",
                        markersize=4, linewidth=1.2, linestyle=":", label="Equal, capped", clip_on=False)
    for ax in axes:
        ax.tick_params(labelsize=7.5, length=2, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".86", linewidth=.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Frame bytes\nper record", fontsize=8)
    axes[0].set_yticks([47,48,49,50])
    axes[0].set_ylim(46.7,50.2)
    axes[1].set_ylabel("Installed\nKiB", fontsize=8)
    axes[1].set_ylim(0,540)
    axes[1].set_yticks([0,256,512])
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels(BUDGETS)
    axes[1].set_xlabel("Serialized budget (KiB)", fontsize=8, labelpad=2)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.43,1.35), ncol=3, fontsize=7, frameon=False,
                   columnspacing=.75, handletextpad=.35, handlelength=1.2)
    fig.subplots_adjust(left=.205, right=.95, top=.865, bottom=.16, hspace=.16)
    fig.savefig(REPO_ROOT / "paper/figures/allocation.pdf", metadata={"CreationDate": None})
    (RESULTS / "revision-allocation-example.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
