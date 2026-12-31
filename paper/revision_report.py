"""Rebuild the held-out tables and diagnostics from the archived measurements only."""
import argparse
import hashlib
import json

import numpy as np

from dtesrc.paths import REPO_ROOT, RESULTS
from matched_report import saving, SEEDS
from paper_diagnostic_tables import LABELS, write_table
from paper_tests_report import BUDGETS
from validation_report import read

PLAN = REPO_ROOT / "paper/revision-freeze.json"
DIGEST = hashlib.sha256(PLAN.read_bytes()).hexdigest()
FROZEN = "eda8d5d713c475f29602f49c0015a57fa241643f"
HEADERS = [f"{k} KiB" for k in BUDGETS]


def reductions(method, reference, seeds, blocks):
    """Resample the same paired seeds and time intervals for both arms."""
    observed = 100 * (1 - method.sum(axis=1) / reference.sum(axis=1)).mean()
    s, b = seeds[:, :, None], blocks[:, None, :]
    denom = reference[s, b].sum(axis=2)
    if np.any(denom == 0):
        raise ValueError("bootstrap draw without reference bytes")
    values = (100 * (1 - method[s, b].sum(axis=2) / denom)).mean(axis=1)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return observed, lo, hi


def compact(x):
    return f"{x:+.2f}" if abs(x) < 0.05 else f"{x:+.1f}"


def streams():
    rows = []
    for corpus, label in list(LABELS.items()) + [("loghub-hdfs-v2", "HDFS-v2")]:
        sp = json.loads((REPO_ROOT / f"splits/v1/{corpus}.json").read_bytes())
        blocks = {b["name"]: b for b in sp["blocks"]}
        row = [label, f"{sp['source_holdout']['distinct_sources']:,}"]
        row += [f"{blocks[k]['n_records']:,}" for k in ("mining", "scoring", "validation")]
        row.append(f"{blocks['validation']['record_bytes']/2**20:,.1f}")
        if corpus in LABELS:
            row += [f"{blocks['reserve']['n_records']:,}", f"{blocks['reserve']['record_bytes']/2**20:,.1f}"]
        else:
            row += ["---", "---"]
        rows.append(row)
    write_table("blocks.tex", ["Corpus", "Sources", "Mining", "Scoring", "Validation", "Val. MiB", "Test", "Test MiB"], rows)


def comparison(block):
    plan = json.loads(PLAN.read_bytes())
    settings = plan["bootstrap"]
    rng = np.random.default_rng(settings["seed"])
    seeds = rng.integers(3, size=(settings["resamples"], 3))
    blocks = rng.integers(20, size=(settings["resamples"], 20))
    table, probes, tally = [], [], []
    lines = [f"# Y1-R5 revision, {block}", "", f"Freeze {FROZEN}.",
             "Mean percentage savings and paired 95% bootstrap intervals over seeds and time.",
             "Positive means fewer bytes for the tree.", ""]
    for corpus, label in LABELS.items():
        rec = json.loads((RESULTS / f"revision-{block}-{corpus}/record.json").read_bytes())
        if (rec["freeze_sha256"] != DIGEST or rec["frozen_commit"] != FROZEN or rec["dataset"] != corpus
                or rec["data_scored"]["block"] != block or not rec["roundtrip"] or len(rec["subblocks"]) != 20):
            raise ValueError(f"{corpus}: inconsistent scores")
        lines.extend([f"## {label}", "", "| KiB | selected comparator | best built-in | vs selected | vs built-in | vs tuned single |",
                      "|---|---|---|---|---|---|"])
        tex = {"strongest": [label + " (all)"], "builtin": [label + " (one)"]}
        for c in (c for c in plan["cells"] if c["corpus"] == corpus):
            rows = sorted((r for r in rec["rows"] if r["kib"] == c["kib"]), key=lambda r: r["seed"])
            if tuple(r["seed"] for r in rows) != SEEDS:
                raise ValueError("incomplete seed grid")
            def counts(role):
                for i, row in enumerate(rows):
                    ref = c["roles"][role][i]
                    if row["keys"][role] != f"{ref['run']}/{ref['row']}":
                        raise ValueError("configuration differs from freeze")
                return np.array([[p[r["keys"][role]]["compressed_bytes"] for p in rec["subblocks"]]
                                 for r in rows])
            method = counts("method")
            cells = []
            for role in ("strongest", "builtin", "single"):
                point, lo, hi = reductions(method, counts(role), seeds, blocks)
                tally.append((label, role, point, lo, hi))
                cells.append(f"{point:+.3f}% [{lo:+.3f}, {hi:+.3f}]")
                if role in tex:
                    tex[role].append(f"{compact(point)} [{compact(lo)}, {compact(hi)}]")
            lines.append(f"| {c['kib']} | {c['strongest']} | {c['builtin']} | " + " | ".join(cells) + " |")
        table.extend(tex.values())
        lines.append("")
        if corpus in plan["holdout"]:
            data = rec["holdout"]
            n = sum(p[0]["method"]["n_records"] for p in data)
            if not all(sum(p[i][role]["n_records"] for p in data) == n
                       for i in range(3) for role in ("single", "method", "method-probe")):
                raise ValueError("inconsistent holdout coverage")
            def subset(role):
                return np.array([[p[i][role]["compressed_bytes"] for p in data] for i in range(3)])
            row = [label, f"{n:,}"]
            for route in ("method", "method-probe"):
                effect = reductions(subset(route), subset("single"), seeds, blocks)
                lines.append(f"128 KiB source holdout, {n:,} records, {route} vs single "
                             f"{effect[0]:+.3f}% [{effect[1]:+.3f}, {effect[2]:+.3f}].")
                row.append(f"{effect[0]:+.1f} [{effect[1]:+.1f}, {effect[2]:+.1f}]")
            probes.append(row)
            lines.append("")
    for group in ("mixed", "control"):
        for role in ("strongest", "builtin", "single"):
            values = [(p, lo, hi) for label, key, p, lo, hi in tally
                      if key == role and (label == "BGL") == (group == "control")]
            lines.append(f"{group} vs {role}, {len(values)} cells. {sum(p>0 for p,_,_ in values)} positive means, "
                         f"{sum(lo>0 for _,lo,_ in values)} intervals above zero, "
                         f"{sum(hi<0 for _,_,hi in values)} below zero.")
    if block == "reserve":
        streams()
        write_table("reserve.tex", ["Corpus", *HEADERS], table)
        write_table("probe.tex", ["Corpus", "Records", "Default route", "Probe"], probes)
    (RESULTS / f"revision-{block}-report.md").write_text("\n".join(lines)+"\n")


def ablations():
    plan = json.loads(PLAN.read_bytes())
    wins = {"equal": 0, "proportional": 0, "label-dp": 0}
    rows, lines = [], ["# Allocation ablations on validation", "", "Mean percentage of bytes saved by the tree relative to each variant.", ""]
    for corpus, label in LABELS.items():
        runs = [read(f"revision-ablation-{corpus}-s{s}") for s in SEEDS]
        cells = [c for c in plan["cells"] if c["corpus"] == corpus]
        for i, r in enumerate(runs):
            ref = cells[0]["roles"]["method"][i]
            if (r["source_sha256"] != ref["record_sha256"] or r["seed"] != i+1 or not r["roundtrip"]
                    or len(r["results"]) != 15 or r["dataset"]["corpus_id"] != corpus):
                raise ValueError("inconsistent ablation")
        for variant, name in (("equal", "Even"), ("proportional", "Volume"), ("label-dp", "Labels")):
            row = [label, name]
            for c in cells:
                baseline = []
                for r in runs:
                    v, = [v for v in r["results"] if v["variant"] == variant and v["budget"] == 1024*c["kib"]]
                    if (len(v["subblocks"]) != 20 or sum(v["subblocks"]) != v["compressed_bytes"]
                            or sum(g["size"] for g in v["groups"]) > v["budget"]):
                        raise ValueError("invalid ablation accounting")
                    baseline.append(v["compressed_bytes"])
                tree = [ref["validation_bytes"] for ref in c["roles"]["method"]]
                delta = saving(baseline, tree)
                if label != "BGL" and delta > 0:
                    wins[variant] += 1
                row.append(f"{delta:+.2f}" if abs(delta) >= 0.005 else "0.00")
            rows.append(row)
    write_table("ablation.tex", ["Corpus", "Variant", *HEADERS], rows)
    lines += ["| Corpus | Variant | " + " | ".join(HEADERS) + " |", "|---|---|---:|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    lines.append("")
    for variant, count in wins.items():
        lines.append(f"Mixed cells with positive mean saving vs {variant} at full precision: {count}/30.")
    ait = read("2026-11-30-v3-ait-russellmitchell-s1")["results"][0]
    lines += ["", "## AIT, 32 KiB, seed 1", "", "| Group | Mining bytes | Allocated KiB |", "|---|---:|---:|"]
    for i, g in enumerate(ait["groups"]):
        lines.append(f"| {i+1} | {g['mining_bytes']} | {g['dict_size']//1024} |")
    (RESULTS / "revision-ablation-report.md").write_text("\n".join(lines)+"\n")


def control():
    corp = "loghub-hdfs-v2"
    arms = [[read(f"revision-{name}-{corp}-s{s}") for s in SEEDS] for name in ("control", "single")]
    for j, arm in enumerate(arms):
        for i, r in enumerate(arm):
            if (r["dataset"]["corpus_id"] != corp or r["seed"] != i+1 or not r["settings"]["pick"]
                    or r["settings"]["max_units"] != (0 if j else 63) or (not j and r["settings"]["min_gain_pct"] != 1)):
                raise ValueError("control mismatch")
    rows = []
    for kib in BUDGETS:
        groups = [[next(r for r in run["results"] if r["budget"] == 1024*kib) for run in arm] for arm in arms]
        data = [[r["compressed_bytes"] for r in arm] for arm in groups]
        if not all(r["n_groups"] == 1 for r in groups[1]):
            raise ValueError("expected single root")
        rows.append([str(kib), ", ".join(str(r["n_dictionaries"]) for r in groups[0]), f"{saving(data[1], data[0]):+.2f}"])
    write_table("control.tex", ["KiB", "Dictionaries by seed", "Saving (\\%)"], rows)
    lines = ["# HDFS-v2 validation, tree vs root-only search", "",
             "| KiB | Dictionaries by seed | Saving (%) |", "|---|---|---:|"]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    lines += ["", "## Coarse allocation and final training at 512 KiB", "",
              "| Seed | Root KiB | Predicted tree gain (%) | Judge records | Final tree bytes on judge | Final root bytes on judge | Tree saving on validation (%) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for i, (tree, root) in enumerate(zip(*arms)):
        t, r = tree["results"][-1], root["results"][-1]
        if tree["groups"][-1]["cost"] != root["groups"][-1]["cost"]:
            raise ValueError("root curve differs")
        def judge(row):
            picks = [g["pick"] for g in row["groups"] if "pick" in g]
            return (sum(p["judge_records"] for p in picks),
                    sum(min(min(p["judge_bytes"].values()), p["refinalized_judge_bytes"]) for p in picks))
        n, tj = judge(t)
        m, rj = judge(r)
        if n != m:
            raise ValueError("unequal judge coverage")
        effect = 100 * (1 - t["compressed_bytes"]/r["compressed_bytes"])
        lines.append(f"| {i+1} | {r['groups'][0]['dict_size']//1024} | {t['guard']['estimated_gain_pct']:.3f} | {n} | {tj} | {rj} | {effect:+.3f} |")
    (RESULTS / "revision-control-report.md").write_text("\n".join(lines)+"\n")



def codecs():
    table = []
    lines = ["# Independent record codecs on validation, seed 1", "", "128 KiB model cap. Payload excludes the external boundary index.",
             "Both PBC variants use the 256-record run if both succeed, otherwise the 96-record run.",
             "", "| Corpus | Codec | Samples | Model bytes | Payload bytes | Ratio | Status |",
             "|---|---|---:|---:|---:|---:|---|"]
    for corpus, label in LABELS.items():
        r = read(f"revision-codecs-{corpus}-s1")
        small = read(f"revision-small-pbc-{corpus}-s1")
        op = read(f"revision-onpair-{corpus}-s1")
        if (r["sample_sha256"] != op["sample_sha256"] or any(
                r[k] != op[k] or r[k] != small[k] for k in ("records_sha256", "raw_bytes", "n_records", "budget", "seed"))):
            raise ValueError("mismatched codec inputs")
        row = [label]
        use_small = not all(x["roundtrip"] for x in r["results"][1:])
        for data, trials in ((r, r["results"]), (small, small["results"]), (op, [dict(op, codec="onpair")])):
            for x in trials:
                n = data["training_records"]
                if x["roundtrip"]:
                    model = x["model_bytes"]
                    ratio = r["raw_bytes"]/x["compressed_bytes"]
                    over = model > r["budget"]
                    status = "over budget" if over else "fits"
                    lines.append(f"| {label} | {x['codec']} | {n} | {model} | {x['compressed_bytes']} | {ratio:.3f} | {status} |")
                    cell = f"{ratio:.2f}" + (r"$^\dagger$" if over else "")
                else:
                    cell = "---"
                    lines.append(f"| {label} | {x['codec']} | {n} | | | | {x['error']} |")
                if not x["codec"].startswith("pbc") or (data is small) == use_small:
                    row.append(cell)
        tree = read(f"2026-12-04-y1r5-speed-{corpus}-s1")
        v, = [v for v in tree["results"] if v["budget"] == 128*1024]
        row.append(f"{r['raw_bytes']/v['method']['compressed_bytes']:.2f}")
        if len(row) != 6:
            raise ValueError("incomplete codec row")
        table.append(row)
    write_table("codecs.tex", ["Corpus", "FSST", "PBC", "PBC-FSST", "OnPair", "Tree"], table)
    (RESULTS / "revision-codecs-report.md").write_text("\n".join(lines)+"\n")


def trainer():
    rows = []
    for corpus, label in LABELS.items():
        rec = json.loads((RESULTS / f"revision-trainer-{corpus}-s1/record.json").read_bytes())
        if rec["freeze_sha256"] != DIGEST or rec["dataset"] != corpus or rec["seed"] != 1:
            raise ValueError("profile mismatch")
        for role, name in (("method", "Tree"), ("strongest", "Selected"), ("single", "One")):
            row = [label, name]
            for kib in BUDGETS:
                r, = [r for r in rec["results"] if r["kib"] == kib and r["role"] == role]
                row.append(f"{r['calls']} / {r['seconds']:.1f}")
            rows.append(row)
    write_table("trainer.tex", ["Corpus", "Arm", *HEADERS], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = {"reserve": lambda: comparison("reserve"), "validation": lambda: comparison("validation"),
             "ablations": ablations, "control": control, "codecs": codecs, "trainer": trainer}
    parser.add_argument("tasks", nargs="*", default=[t for t in tasks if t != "validation"])
    for task in parser.parse_args().tasks:
        tasks[task]()
