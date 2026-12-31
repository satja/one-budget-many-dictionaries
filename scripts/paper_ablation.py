#!/usr/bin/env python3
"""Compare allocation rules on fixed tree groups, and DP on a fixed label partition."""
import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from dtesrc.bench import compressor, load_protocol, train, write_samples
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.harness import Routing
from dtesrc.paths import RESULTS
from dtesrc.provenance import file_sha256, hardware, provenance
from dtesrc.routing import Grouping, split_budget
from dtesrc.splits import load
from dtesrc.splitting import allocate
from greedy_split import MIN_SAMPLE_MULTIPLE, SELECT_D, SELECT_K, grid, uniform_positions
from paper_fair_baselines import select_dictionary


def resize(groups, budget, mode):
    """Keep inactive routes at zero so only the sizes of active dictionaries change."""
    active = [g for g in groups if g["dict_size"]]
    if not active:
        return [0] * len(groups)
    weights = [g["mining_bytes"] if mode == "proportional" else 1 for g in active]
    sizes = iter(split_budget(budget, weights))
    return [next(sizes) if g["dict_size"] else 0 for g in groups]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="archived tree run ID")
    args = parser.parse_args()
    src = RESULTS / args.run / "record.json"
    rec = json.loads(src.read_bytes())
    corpus, seed = rec["dataset"]["corpus_id"], rec["seed"]
    split, proto = load(corpus), load_protocol()
    m, sc, v = (split[b] for b in ("mining", "scoring", "validation"))
    if (rec["data_scored"]["block"] != "validation" or rec["dataset"]["records_sha256"] != split.records_sha256
            or rec["settings"].get("exclude_heldout") or not rec["settings"]["pick"]):
        raise ValueError("need a matching full-source tree run")
    meta = provenance("scripts/paper_ablation.py")
    if meta["git_commit"] == "unknown" or meta["git_commit"].endswith("-dirty"):
        raise ValueError("commit the code first")
    out = RESULTS / f"revision-ablation-{corpus}-s{seed}"
    if (out / "summary.md").exists():
        return
    out.mkdir(exist_ok=True)
    cdir = corpus_dir(corpus)
    records = list(islice(iter_records(cdir), v.end))
    lens = np.fromiter(map(len, records), dtype=np.int64, count=v.end)
    names = {}
    codes = np.fromiter((names.setdefault(s, len(names)) for _, s in islice(iter_meta(cdir), v.end)),
                        dtype=np.int32, count=v.end)
    totals = np.bincount(codes[m.start:m.end], weights=lens[m.start:m.end], minlength=len(names))
    mining = Counter({s: int(totals[i]) for s, i in names.items() if totals[i]})
    labels = Grouping("host" if corpus == "mix-loghub" else "source:16", mining)
    label_ids = np.array([labels.of(s) for s in names], dtype=np.int32)[codes]
    routing = Routing(rec)
    units = routing.units(list(names))[codes]
    half = sc.start + sc.n_records // 2
    limit = proto["tuning"]["score_max_bytes"]
    feedback = sc.start + uniform_positions(lens[sc.start:sc.end], limit, seed)
    judge = half + uniform_positions(lens[half:sc.end], limit, seed)
    multiple = proto["training_sample"]["target_bytes_per_dict_byte"]
    level = proto["compression_level"]
    full_grid = grid(proto["tuning"]["fastcover_grid"])
    coarse_grid = [dict(k=k, d=SELECT_D, f=20, accel=1) for k in SELECT_K]

    def tune(positions, feedback_records, size, params, tmp):
        sample = positions[uniform_positions(lens[positions], size * multiple, seed)]
        write_samples((records[i] for i in sample), tmp / "train")
        best, calls = None, 0
        for param in params:
            if param["k"] > size:
                continue
            calls += 1
            try:
                train("fastcover", size, 32768, level, tmp / "train", tmp / "candidate", param)
            except RuntimeError as err:
                if "Src size is incorrect" not in str(err):
                    raise
                continue
            enc, _ = compressor(proto, (tmp / "candidate").read_bytes())
            cost = sum(len(enc.compress(r)) for r in feedback_records)
            if best is None or cost < best[0]:
                best = (cost, param)
        return best, calls

    def inputs(ids, i):
        pos = m.start + np.flatnonzero(ids[m.start:m.end] == i)
        return pos, [records[k] for k in feedback[ids[feedback] == i]]

    def label_curves(tmp):
        curves, calls = [], 0
        enc, _ = compressor(proto, None)
        for i, volume in enumerate(labels.bytes):
            pos, fb = inputs(label_ids, i)
            curve = {0: sum(len(enc.compress(r)) for r in fb)}
            size = 1024
            while size <= max(b["budget"] for b in rec["results"]):
                if size > 1024 and size * MIN_SAMPLE_MULTIPLE > volume:
                    break
                best, count = tune(pos, fb, size, coarse_grid, tmp)
                calls += count
                if best:
                    curve[size] = best[0]
                size *= 2
            curves.append(curve)
        return curves, calls

    def evaluate(ids, sizes, budget, variant, tmp):
        start = perf_counter()
        entries = []
        counts = np.zeros(len(v.subblock_starts), dtype=np.int64)
        checked = 0
        for i, size in enumerate(sizes):
            entry = dict(size=size, calls=0)
            data = None
            if size:
                pos, fb = inputs(ids, i)
                best, entry["calls"] = tune(pos, fb, size, full_grid, tmp)
                if best:
                    data, pick = select_dictionary(records, lens, pos,
                        sc.start + np.flatnonzero(ids[sc.start:half] == i), judge[ids[judge] == i],
                        size, best[1], "fastcover", seed, 32768+i, proto, tmp)
                    entry.update(params=best[1], pick=pick, calls=entry["calls"]+len(pick["attempts"]))
                    dest = out / "dicts" / variant / str(budget) / f"g{i}.dict"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    entry["dictionary"] = dict(path=str(dest.relative_to(RESULTS)), bytes=len(data),
                                               sha256=file_sha256(dest))
            enc, dec = compressor(proto, data)
            for j, (lo, hi) in enumerate(v.subblocks()):
                for idx in lo + np.flatnonzero(ids[lo:hi] == i):
                    frame = enc.compress(records[idx])
                    if dec.decompress(frame) != records[idx]:
                        raise ValueError("round trip failed")
                    counts[j] += len(frame)
                    checked += 1
            entries.append(entry)
        if checked != v.n_records or sum(sizes) > budget:
            raise ValueError("invalid allocation or coverage")
        print(corpus, seed, budget, variant, counts.sum(), flush=True)
        return dict(budget=budget, variant=variant, groups=entries, compressed_bytes=int(counts.sum()),
                    subblocks=counts.tolist(), workflow_seconds=perf_counter()-start)

    rows = []
    with TemporaryDirectory(dir=out) as td:
        tmp = Path(td)
        curves, curve_calls = label_curves(tmp)
        for row in rec["results"]:
            budget = row["budget"]
            by_unit = np.full(len(rec["units"]), -1, dtype=np.int32)
            for i, node in enumerate(row["frontier_nodes"]):
                by_unit[routing.nodes[node]] = i
            if np.any(by_unit < 0):
                raise ValueError("incomplete frontier")
            gids = by_unit[units]
            for mode in ("equal", "proportional"):
                sizes = resize(row["groups"], budget, mode)
                rows.append(evaluate(gids, sizes, budget, mode, tmp))
            _, sizes = allocate(curves, budget)
            rows.append(evaluate(label_ids, sizes, budget, "label-dp", tmp))
    result = dict(run_id=out.name, source_run=args.run, source_sha256=file_sha256(src),
                  dataset=rec["dataset"], data_scored=rec["data_scored"], seed=seed, results=rows,
                  label_grouping=labels.spec, label_curves=curves, curve_calls=curve_calls,
                  roundtrip=True, provenance=meta, hardware=hardware(), compression_level=level,
                  protocol_version=proto["protocol_version"], frame=proto["frame"])
    (out / "record.json").write_text(json.dumps(result, indent=1)+"\n")
    lines = [f"# {out.name}", "", f"Validation, commit {meta['git_commit']}.",
             "", "| KiB | rule | frame bytes |", "|---|---|---:|"]
    lines.extend(f"| {r['budget']//1024} | {r['variant']} | {r['compressed_bytes']} |" for r in rows)
    (out / "summary.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
