#!/usr/bin/env python3
"""Sources never seen in training: how the split's dictionaries serve them.

    uv run scripts/unseen_test.py results/2026-12-01-unseen-v3-rcaeval-re3-tt-logs-s1 \\
        --curve 2026-12-01-unseen-curve --reference-run results/2026-11-30-v3-rcaeval-re3-tt-logs-s1 \\
        --reference-curve 2026-11-26-curve

RUN is a ``greedy_split.py --exclude-heldout`` run: the split's held-out sources (splits v1, about
20% of the sources of corpora with at least 10) took no part in any choice or training sample.
Its validation records from held-out sources are compressed (compiled harness, one frame per
record, protocol level) with

- no dictionary;
- ``single``: one dictionary of size B, also trained without held-out sources (``--curve``:
  ``multidict.py --exclude-heldout`` runs);
- ``method``: the run's dictionaries, an unknown source routed as the run routes it (rest
  group, else the largest unit);
- ``method-probe``: the same for each unknown source's first ``--probe`` records; then, for
  the rest of its records, whichever dictionary (or none) compressed those first records best
  (an online rule that looks only at records already sent);

and, if given, the ``--reference-run`` / ``--reference-curve`` dictionaries trained with the
held-out sources included (the same records as seen sources). Seen-source validation records
are scored too, with the run's dictionaries and the single dictionary.
Writes results/<run>-unseen/record.json and summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from dtesrc.bench import compressor, load_protocol
from dtesrc.harness import Routing, block_records, curve_single, write_assign, write_records, zbench
from dtesrc.paths import RESULTS
from dtesrc.provenance import hardware, provenance
from dtesrc.splits import load


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--curve", nargs="+", required=True, help="prefix(es) of single-dictionary runs without held-out sources")
    ap.add_argument("--reference-run", type=Path)
    ap.add_argument("--reference-curve", nargs="+")
    ap.add_argument("--probe", type=int, default=8)
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true", help="keep the record and assignment files")
    args = ap.parse_args()
    src = json.loads((args.run / "record.json").read_text())
    if not src["settings"].get("exclude_heldout"):
        raise SystemExit("needs a greedy_split.py --exclude-heldout run")
    corpus, seed, level = src["dataset"]["corpus_id"], src["seed"], src["compression_level"]
    proto = load_protocol()
    sp = load(corpus, src["dataset"]["split_version"])
    v = sp["validation"]
    run_id = args.run_id or f"{args.run.name}-unseen"
    out = RESULTS / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --run-id")
    art = out / "artifacts"
    art.mkdir(parents=True)
    t_run = time.perf_counter()
    load_start = os.getloadavg()

    routing = Routing(src)
    ref = Routing(json.loads((args.reference_run / "record.json").read_text())) if args.reference_run else None
    recs, srcs = block_records(corpus, v.start, v.end)
    held = np.array([sp.heldout(s) for s in srcs], dtype=bool)
    if routing.known_any(s for s, h in zip(srcs, held) if h):
        raise SystemExit("a held-out source is a unit of the run")
    sets = {"unseen": np.flatnonzero(held), "seen": np.flatnonzero(~held)}
    paths = {}
    for k, idx in sets.items():
        paths[k] = art / f"{k}.txt"
        write_records(recs, idx, paths[k])
    units = routing.units(srcs)
    by_src = defaultdict(list)                 # unseen source -> its record indices, time order
    for i in sets["unseen"]:
        by_src[srcs[i]].append(int(i))
    print(f"{corpus} s{seed}: {len(sets['unseen']):,} unseen-source records from {len(by_src)} sources, "
          f"{len(sets['seen']):,} seen", flush=True)

    def bench(k: str, assign: np.ndarray, dicts: list[Path]) -> int:
        a = write_assign(assign[sets[k]], art / "a.assign")
        return zbench(paths[k], a, dicts, level)["compressed_bytes"]

    n = len(recs)
    results = []
    raw = {k: int(sum(len(recs[i]) for i in idx)) for k, idx in sets.items()}
    none = {k: bench(k, np.full(n, -1), []) for k in sets}
    for r in src["results"]:
        B = r["budget"]
        dicts, d_of_unit = routing.dictionaries(r)
        assign = d_of_unit[units]
        row = {"budget": B, "n_dictionaries": len(dicts), "unseen": {"none": none["unseen"]}, "seen": {"none": none["seen"]}}
        cs = curve_single(args.curve, corpus, B, seed)
        for k in sets:
            row[k]["method"] = bench(k, assign, dicts)
            if cs:
                row[k]["single"] = bench(k, np.zeros(n, dtype=int), [cs[0]])
        # probe: first records of each unknown source with the default route, then the best on them
        cands = [None] + [p.read_bytes() for p in dicts]
        ccs = [compressor(proto, d)[0] for d in cands]
        probe = assign.copy()
        switched = 0
        for s, idx in by_src.items():
            first = idx[:args.probe]
            if len(idx) <= args.probe:
                continue
            cost = [sum(len(c.compress(recs[i])) for i in first) for c in ccs]
            best = int(np.argmin(cost)) - 1          # -1: no dictionary
            if best != assign[first[0]]:
                switched += 1
            probe[idx[args.probe:]] = best
        row["unseen"]["method-probe"] = bench("unseen", probe, dicts)
        row["probe_switched_sources"] = switched
        if ref:
            rb = next(x for x in ref.record["results"] if x["budget"] == B)
            rd, rdu = ref.dictionaries(rb)
            row["unseen"]["reference-method"] = bench("unseen", rdu[ref.units(srcs)], rd)
        if args.reference_curve:
            rc = curve_single(args.reference_curve, corpus, B, seed)
            if rc:
                row["unseen"]["reference-single"] = bench("unseen", np.zeros(n, dtype=int), [rc[0]])
        results.append(row)
        u = row["unseen"]
        print(f"B={B // 1024} KiB unseen: " + ", ".join(f"{k} {x:,}" for k, x in u.items()), flush=True)

    record = {"run_id": run_id, "kind": "measurement", "script": "scripts/unseen_test.py", "source_run": src["run_id"],
              "reference_run": ref.record["run_id"] if ref else None, "dataset": src["dataset"], "seed": seed,
              "data_scored": dict(src["data_scored"], subsets={k: len(x) for k, x in sets.items()}),
              "unseen_sources": len(by_src), "raw_bytes": raw, "probe_records": args.probe,
              "compression_level": level, "curve_prefixes": args.curve, "reference_curve": args.reference_curve,
              "results": results, "hardware": hardware(),
              "load_average": {"start": [round(x, 2) for x in load_start], "end": [round(x, 2) for x in os.getloadavg()]},
              "provenance": provenance("scripts/unseen_test.py"), "wall_seconds": round(time.perf_counter() - t_run, 1)}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    keys = ["single", "method", "method-probe", "reference-single", "reference-method"]
    L = [f"# {run_id}", "", f"Validation records of `{corpus}` from {len(by_src)} sources held out of training "
         f"({raw['unseen']:,} bytes; seen sources {raw['seen']:,} bytes), one frame per record, level {level}; commit "
         f"`{record['provenance']['git_commit'][:12]}`. Cells: byte reduction against no dictionary.", "",
         "| B | " + " | ".join(f"unseen: {k}" for k in keys) + " | seen: single | seen: method |",
         "|---|" + "---|" * (len(keys) + 2)]
    for row in results:
        u, s_ = row["unseen"], row["seen"]
        f = lambda d, k: f"{100 * (d['none'] - d[k]) / d['none']:+.1f}%" if k in d and d["none"] else ""  # noqa: E731
        L.append(f"| {row['budget'] // 1024} KiB | " + " | ".join(f(u, k) for k in keys)
                 + f" | {f(s_, 'single')} | {f(s_, 'method')} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
