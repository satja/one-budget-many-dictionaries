#!/usr/bin/env python3
"""Summarize the runs of scripts/multidict_curve.sh into one Markdown report.

    uv run scripts/multidict_report.py 2026-11-26-curve          # all corpora found

Writes results/<prefix>-report.md and prints it. For every total dictionary budget B:
the single dictionary of size B (bytes, and its reduction against one 32 KiB dictionary),
then every split strategy as its reduction against the single dictionary of the same B and
seed (mean over seeds, with min..max). Positive = fewer bytes.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from statistics import mean

from dtesrc.paths import RESULTS


def pct(ref: int, val: int) -> float:
    return 100 * (ref - val) / ref


def cell(v: list[float]) -> str:
    if not v:
        return ""
    if len(v) == 1:
        return f"{v[0]:+.1f}%"
    return f"{mean(v):+.1f}% ({min(v):+.1f}..{max(v):+.1f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix")
    args = ap.parse_args()
    pat = re.compile(rf"^{re.escape(args.prefix)}-(.+)-(\d+)k-s(\d+)$")
    runs: dict[str, dict[tuple[int, int], dict]] = defaultdict(dict)
    commits = set()
    for d in sorted(RESULTS.glob(f"{args.prefix}-*")):
        m = pat.match(d.name)
        if m and (d / "record.json").exists():
            rec = json.loads((d / "record.json").read_text())
            runs[m.group(1)][(int(m.group(2)) * 1024, int(m.group(3)))] = rec
            commits.add(rec["provenance"]["git_commit"][:12])
    trainers = {rec.get("trainer", "tuned") for recs in runs.values() for rec in recs.values()}
    if len(trainers) != 1:
        raise SystemExit("expected runs from exactly one trainer")
    trainer = {"default": "default FastCOVER (`zstd --train`)", "tuned": "tuned FastCOVER"}[trainers.pop()]
    hindsight = any(r["training"] == "hindsight"
                    for recs in runs.values() for rec in recs.values() for r in rec["results"])
    seed_note = " Hindsight rows use seed 1 and its mining-trained single dictionary." if hindsight else ""
    L = [f"# Budget curve: one dictionary vs several ({args.prefix})", "",
         f"Runs: `results/{args.prefix}-<corpus>-<B>k-s<seed>/` (`scripts/multidict_curve.sh`), "
         f"commit(s) {', '.join(f'`{c}`' for c in sorted(commits))}. Validation block, level 3, {trainer} "
         "per dictionary. `total`: B split over the groups by mining bytes (1 KiB floor); "
         "`equal`: split evenly. Cells: reduction against the single dictionary of the same B and seed, "
         f"mean over seeds (min..max).{seed_note}", ""]
    for corpus, recs in sorted(runs.items()):
        budgets = sorted({b for b, _ in recs})
        seeds = sorted({s for _, s in recs})
        single = {(b, s): next(r["compressed_bytes"] for r in rec["results"]
                               if r["training"] == "mining" and r["n_groups"] == 1)
                  for (b, s), rec in recs.items()}
        ref32 = {s: single[(32768, s)] for s in seeds if (32768, s) in single}
        rows: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for (b, s), rec in recs.items():
            for r in rec["results"]:
                if r["n_groups"] == 1 and r["training"] == "mining":
                    continue
                key = (r["training"], r["grouping"], r["budget"] if r["n_groups"] > 1 else "", r["n_groups"])
                rows[key][b].append(pct(single[(b, s)], r["compressed_bytes"]))
        L += [f"## `{corpus}` (seeds {', '.join(map(str, seeds))})", "",
              "| strategy | groups | " + " | ".join(f"B = {b // 1024} KiB" for b in budgets) + " |",
              "|---|---|" + "---|" * len(budgets)]
        L.append("| one dictionary of size B: bytes, seed 1 | 1 | " +
                 " | ".join(f"{single[(b, 1)]:,}" if (b, 1) in single else "" for b in budgets) + " |")
        L.append("| one dictionary of size B vs one of 32 KiB | 1 | " +
                 " | ".join(cell([pct(ref32[s], single[(b, s)]) for s in seeds if (b, s) in single and s in ref32])
                            for b in budgets) + " |")
        for key in sorted(rows, key=lambda k: (k[0] != "mining", k[3], k[1], k[2])):
            training, grouping, budget, n = key
            name = f"{'hindsight ' if training == 'hindsight' else ''}{grouping}{' ' + budget if budget else ''}"
            L.append(f"| {name} | {n} | " + " | ".join(cell(rows[key].get(b, [])) for b in budgets) + " |")
        best = []
        for b in budgets:
            cand = [(mean(v[b]), k) for k, v in rows.items() if k[0] == "mining" and v.get(b)]
            best.append(f"{max(cand)[1][1]} {max(cand)[1][2]} {max(cand)[0]:+.1f}%" if cand else "")
        L += ["| **best realistic split** | | " + " | ".join(best) + " |", ""]
    out = RESULTS / f"{args.prefix}-report.md"
    out.write_text("\n".join(L).rstrip() + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
