#!/usr/bin/env python3
"""Speed and memory of a splitting run's dictionaries in the compiled harness (build/bin/zbench).

    uv run scripts/speed.py results/2026-11-30-v3-ait-russellmitchell-s1 --curve 2026-11-26-curve

For every budget of a ``greedy_split.py`` tree run: the validation block compressed one record
per frame with (a) the run's dictionaries, each record routed to its group's dictionary,
(b) one dictionary of the same size (the budget curve's single dictionary, same seed) and
(c) no dictionary. All dictionaries are preloaded (CDict/DDict) before timing; the best of
``--repeat`` passes is reported, single-threaded. Compressed bytes must equal the Python
scoring of the same runs (checked). Memory: dictionary bytes and the loaded CDict/DDict sizes.

Speeds depend on the machine and its load; ``load_average`` is recorded with every run.
Writes results/<run_id>/record.json and summary.md.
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
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true",
                    help="keep samples and trial dictionaries in the ignored artifacts/ folder")
    args = ap.parse_args()
    src = json.loads((args.run / "record.json").read_text())
    corpus, seed = src["dataset"]["corpus_id"], src["seed"]
    level = src["compression_level"]
    sp = load(corpus, src["dataset"]["split_version"])
    v = sp["validation"]
    run_id = args.run_id or f"{args.run.name}-speed"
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
    del recs

    def assign_file(name: str, idx: np.ndarray) -> Path:
        return write_assign(idx, art / f"{name}.assign")

    none_assign = assign_file("none", np.full(len(units), -1))
    none = zbench(rpath, none_assign, [], level, args.repeat)
    results = []
    for r in src["results"]:
        B, label = r["budget"], f"{r['budget'] // 1024}k"
        dicts, d_of_unit = routing.dictionaries(r)
        method = zbench(rpath, assign_file(f"method-{label}", d_of_unit[units]), dicts, level, args.repeat)
        if method["compressed_bytes"] != r["compressed_bytes"]:
            raise SystemExit(f"{label}: harness {method['compressed_bytes']} != scored {r['compressed_bytes']}")
        single = None
        cs = curve_single(args.curve, corpus, B, seed)
        if cs:
            single = zbench(rpath, assign_file(f"single-{label}", np.zeros(len(units), dtype=int)), [cs[0]],
                            level, args.repeat)
            if single["compressed_bytes"] != cs[1]:
                raise SystemExit(f"{label}: single dictionary {single['compressed_bytes']} != scored {cs[1]}")
        results.append({"budget": B, "method": method, "single": single})
        print(f"B={label}: method {method['compress_MBps']:.0f}/{method['decompress_MBps']:.0f} MB/s "
              f"({method['n_dictionaries']} dicts, {method['ddict_memory_bytes'] / 1024:.0f} KiB DDict), "
              + (f"single {single['compress_MBps']:.0f}/{single['decompress_MBps']:.0f} MB/s" if single else "no single"),
              flush=True)
    rpath.unlink()
    for p in art.glob("*.assign"):
        p.unlink()
    record = {"run_id": run_id, "kind": "measurement", "script": "scripts/speed.py", "source_run": src["run_id"],
              "dataset": src["dataset"], "seed": seed, "data_scored": src["data_scored"], "repeat": args.repeat,
              "none": none, "results": results, "hardware": hardware(),
              "load_average": {"start": [round(x, 2) for x in load_start], "end": [round(x, 2) for x in os.getloadavg()],
                               "note": "speeds are only comparable on an otherwise idle machine"},
              "provenance": provenance("scripts/speed.py"), "wall_seconds": round(time.perf_counter() - t_run, 1)}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    L = [f"# {run_id}", "", f"Validation block of `{corpus}`, one frame per record, preloaded dictionaries, "
         f"best of {args.repeat}, single thread; commit `{record['provenance']['git_commit'][:12]}`; "
         f"load average {record['load_average']['start']} → {record['load_average']['end']}. "
         f"No dictionary: {none['compress_MBps']:.0f} / {none['decompress_MBps']:.0f} MB/s.", "",
         "| B | method: dictionaries | dictionary bytes | CDict + DDict memory | compress MB/s | decompress MB/s "
         "| single: compress MB/s | decompress MB/s | CDict + DDict memory |", "|---|---|---|---|---|---|---|---|---|"]
    for row in results:
        m_, s_ = row["method"], row["single"] or {}
        L.append(f"| {row['budget'] // 1024} KiB | {m_['n_dictionaries']} | {m_['dictionary_bytes']:,} | "
                 f"{(m_['cdict_memory_bytes'] + m_['ddict_memory_bytes']) / 2**20:.1f} MiB | {m_['compress_MBps']:.0f} | "
                 f"{m_['decompress_MBps']:.0f} | {s_.get('compress_MBps', 0):.0f} | {s_.get('decompress_MBps', 0):.0f} | "
                 f"{(s_.get('cdict_memory_bytes', 0) + s_.get('ddict_memory_bytes', 0)) / 2**20:.1f} MiB |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
