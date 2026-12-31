#!/usr/bin/env python3
"""Other compression levels: a splitting run's dictionaries and the single dictionary at levels 1-9.

    uv run scripts/level_test.py results/2026-11-30-v3-ait-russellmitchell-s1 --curve 2026-11-26-curve

The dictionaries stay as trained and finalized (at the protocol level, 3); only the level used
to compress the validation block changes (compiled harness, one frame per record). For every
budget of the run: no dictionary, the run's dictionaries (each record routed to its group's),
and the budget curve's single dictionary of the same size and seed. Level 3 must reproduce the
scored bytes (checked). Writes results/<run>-levels/record.json and summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from dtesrc.harness import Routing, block_records, curve_single, write_assign, write_records, zbench
from dtesrc.paths import RESULTS
from dtesrc.provenance import hardware, provenance
from dtesrc.splits import load


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--curve", nargs="+", required=True, help="budget-curve prefix(es) for the single dictionary")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 3, 9])
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true", help="keep the record and assignment files")
    args = ap.parse_args()
    src = json.loads((args.run / "record.json").read_text())
    corpus, seed, proto_level = src["dataset"]["corpus_id"], src["seed"], src["compression_level"]
    v = load(corpus, src["dataset"]["split_version"])["validation"]
    run_id = args.run_id or f"{args.run.name}-levels"
    out = RESULTS / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --run-id")
    art = out / "artifacts"
    art.mkdir(parents=True)
    t_run = time.perf_counter()
    load_start = os.getloadavg()

    routing = Routing(src)
    recs, srcs = block_records(corpus, v.start, v.end)
    rpath = art / "validation.txt"
    write_records(recs, np.arange(len(recs)), rpath)
    units = routing.units(srcs)
    n = len(recs)
    del recs
    none_a = write_assign(np.full(n, -1), art / "none.assign")
    one_a = write_assign(np.zeros(n, dtype=int), art / "single.assign")

    none = {L: zbench(rpath, none_a, [], L)["compressed_bytes"] for L in args.levels}
    raw = zbench(rpath, none_a, [], args.levels[0])["raw_bytes"]
    results = []
    for r in src["results"]:
        B = r["budget"]
        dicts, d_of_unit = routing.dictionaries(r)
        ma = write_assign(d_of_unit[units], art / f"method-{B}.assign")
        cs = curve_single(args.curve, corpus, B, seed)
        row = {"budget": B, "levels": {}}
        for L in args.levels:
            mb = zbench(rpath, ma, dicts, L)["compressed_bytes"]
            sb = zbench(rpath, one_a, [cs[0]], L)["compressed_bytes"] if cs else None
            if L == proto_level and (mb != r["compressed_bytes"] or (cs and sb != cs[1])):
                raise SystemExit(f"B={B}: level {L} does not reproduce the scored bytes")
            row["levels"][str(L)] = {"none": none[L], "method": mb, "single": sb}
        results.append(row)
        print(f"B={B // 1024} KiB: " + ", ".join(
            f"L{L} {100 * (x['single'] - x['method']) / x['single']:+.1f}%" for L, x in row["levels"].items() if x["single"]),
              flush=True)

    record = {"run_id": run_id, "kind": "measurement", "script": "scripts/level_test.py", "source_run": src["run_id"],
              "dataset": src["dataset"], "seed": seed, "data_scored": src["data_scored"], "raw_bytes": raw,
              "levels": args.levels, "dictionary_level": proto_level, "curve_prefixes": args.curve,
              "results": results, "hardware": hardware(),
              "load_average": {"start": [round(x, 2) for x in load_start], "end": [round(x, 2) for x in os.getloadavg()]},
              "provenance": provenance("scripts/level_test.py"), "wall_seconds": round(time.perf_counter() - t_run, 1)}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    L_ = [f"# {run_id}", "", f"Dictionaries of `{src['run_id']}` (trained at level {proto_level}) and the single "
          f"dictionary of the same size, compressing the validation block at other levels; commit "
          f"`{record['provenance']['git_commit'][:12]}`. Cells: method vs single dictionary (byte reduction); "
          f"in brackets the single dictionary vs none.", "",
          "| B | " + " | ".join(f"level {L}" for L in args.levels) + " |", "|---|" + "---|" * len(args.levels)]
    for row in results:
        cells = []
        for L in args.levels:
            x = row["levels"][str(L)]
            cells.append(f"{100 * (x['single'] - x['method']) / x['single']:+.1f}% "
                         f"({100 * (x['none'] - x['single']) / x['none']:+.1f}%)" if x["single"] else "")
        L_.append(f"| {row['budget'] // 1024} KiB | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(L_) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
