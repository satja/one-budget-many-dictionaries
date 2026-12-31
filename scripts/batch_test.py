#!/usr/bin/env python3
"""Batching instead of (or besides) dictionaries: several records per frame.

    uv run scripts/batch_test.py results/2026-11-30-v3-ait-russellmitchell-s1 --curve 2026-11-26-curve

A shipper that may hold records back can compress up to N of them in one frame; that gives
zstd context without a dictionary, at the cost of latency and of decompressing a whole frame
to read one record. For the validation block, compiled harness, protocol level: frames of up
to N consecutive records (joined by '\\n') with

- no dictionary, the budget curve's single dictionary of size B, and the run's dictionaries
  (a frame never mixes two dictionaries; it ends where the group changes);
- two orders: ``arrival`` (time order, all sources interleaved) and ``per-source`` (each
  source's records in time order, sources one after another: one buffer per source).

N = 1 is one frame per record and must reproduce the scored bytes (checked).
Writes results/<run>-batch/record.json and summary.md.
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
    ap.add_argument("--budgets", type=int, nargs="+", default=[32768, 131072])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true", help="keep the record and assignment files")
    args = ap.parse_args()
    src = json.loads((args.run / "record.json").read_text())
    corpus, seed, level = src["dataset"]["corpus_id"], src["seed"], src["compression_level"]
    v = load(corpus, src["dataset"]["split_version"])["validation"]
    run_id = args.run_id or f"{args.run.name}-batch"
    out = RESULTS / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --run-id")
    art = out / "artifacts"
    art.mkdir(parents=True)
    t_run = time.perf_counter()
    load_start = os.getloadavg()

    routing = Routing(src)
    recs, srcs = block_records(corpus, v.start, v.end)
    units = routing.units(srcs)
    n = len(recs)
    code = {s: i for i, s in enumerate(sorted(set(srcs)))}
    orders = {"arrival": np.arange(n), "per-source": np.argsort(np.array([code[s] for s in srcs]), kind="stable")}
    paths = {}
    for o, idx in orders.items():
        paths[o] = art / f"{o}.txt"
        write_records(recs, idx, paths[o])
    del recs

    configs = [("none", None, np.full(n, -1), [], None)]
    by_budget = {r["budget"]: r for r in src["results"]}
    for B in args.budgets:
        cs = curve_single(args.curve, corpus, B, seed)
        if cs:
            configs.append((f"single-{B // 1024}k", B, np.zeros(n, dtype=int), [cs[0]], cs[1]))
        if B in by_budget:
            dicts, d_of_unit = routing.dictionaries(by_budget[B])
            configs.append((f"method-{B // 1024}k", B, d_of_unit[units], dicts, by_budget[B]["compressed_bytes"]))

    results = []
    raw = None
    for name, B, assign, dicts, scored in configs:
        row = {"config": name, "budget": B, "n_dictionaries": len(dicts), "bytes": {}}
        for o, idx in orders.items():
            a = write_assign(assign[idx], art / f"{name}-{o}.assign")
            row["bytes"][o] = {}
            for N in args.batches:
                res = zbench(paths[o], a, dicts, level, 1, N)
                raw = res["raw_bytes"]
                if N == 1 and scored is not None and res["compressed_bytes"] != scored:
                    raise SystemExit(f"{name} {o}: N=1 gives {res['compressed_bytes']} != scored {scored}")
                row["bytes"][o][str(N)] = {"compressed_bytes": res["compressed_bytes"], "n_frames": res["n_frames"]}
        results.append(row)
        print(f"{name}: " + "; ".join(f"{o} " + " ".join(f"N{N}={x['compressed_bytes']:,}" for N, x in b.items())
                                       for o, b in row["bytes"].items()), flush=True)

    record = {"run_id": run_id, "kind": "measurement", "script": "scripts/batch_test.py", "source_run": src["run_id"],
              "dataset": src["dataset"], "seed": seed, "data_scored": src["data_scored"], "raw_bytes": raw,
              "compression_level": level, "batches": args.batches, "orders": list(orders), "curve_prefixes": args.curve,
              "results": results, "hardware": hardware(),
              "load_average": {"start": [round(x, 2) for x in load_start], "end": [round(x, 2) for x in os.getloadavg()]},
              "provenance": provenance("scripts/batch_test.py"), "wall_seconds": round(time.perf_counter() - t_run, 1)}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    L = [f"# {run_id}", "", f"Validation block of `{corpus}` ({raw:,} record bytes), up to N records per frame, level "
         f"{level}; commit `{record['provenance']['git_commit'][:12]}`. Cells: byte reduction against one frame per "
         f"record without a dictionary.", "",
         "| configuration | order | " + " | ".join(f"N = {N}" for N in args.batches) + " |",
         "|---|---|" + "---|" * len(args.batches)]
    base = results[0]["bytes"]["arrival"]["1"]["compressed_bytes"]
    for row in results:
        for o, b in row["bytes"].items():
            L.append(f"| {row['config']} | {o} | " + " | ".join(
                f"{100 * (base - b[str(N)]['compressed_bytes']) / base:+.1f}%" for N in args.batches) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
