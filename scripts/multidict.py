#!/usr/bin/env python3
"""Several dictionaries for one stream: each record compressed with its source group's dictionary.

    uv run scripts/multidict.py ait-russellmitchell                       # default groupings
    uv run scripts/multidict.py rcaeval-re3-tt-logs --groupings source:1 source:4 source

A diagnostic for the "several dictionaries" option (ROADMAP January): how many bytes does
routing records to per-group dictionaries save over one dictionary, and how much of that
needs more total dictionary bytes?

- groupings (``src/dtesrc/routing.py``): ``source:1`` is the single dictionary (the
  baseline); ``source:4`` gives the three largest sources their own dictionary and the
  rest one shared dictionary; ``host``/``type`` group by host or by log type.
  Groups are fixed from the mining block's bytes.
- budgets: ``total`` splits the size (default: the development size, 32 KiB) over the
  groups in proportion to their mining bytes (at least 1 KiB each); ``equal`` splits it
  evenly; ``each`` gives every group the full size. ``--size B --budgets total equal`` with
  several B traces the budget curve (scripts/multidict_curve.sh).
- training: ``mining`` takes each group's training sample from the mining block and its
  tuning feedback from the scoring block, exactly as the baselines do but restricted to
  the group's records; ``hindsight`` takes both from the evaluated block (validation),
  like run_baseline.py --oracle.

``--trainer default`` replaces the tuned trainer by one run of libzstd's own parameter search,
as `zstd --train` does (protocol ``fastcover_default``; nothing scored on the tuning sample).
``--exclude-heldout`` drops the split's held-out sources from training and tuning.

Within a group everything follows the protocol: a uniform sample of 100x the
dictionary size (seeded, ``sample_indices`` over the group's records; with one group it
is the baseline's sample), tuned FastCOVER over the protocol grid, each grid point scored
on the group's records in the 16 MB uniform tuning sample. The reported bytes are the
whole validation block, every record its own frame. A group without training records,
or whose trainer fails on every grid point, compresses without a dictionary.

Writes results/<run_id>/record.json and summary.md; chosen dictionaries go to
results/<run_id>/dicts/, samples and grid candidates to the ignored artifacts/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dtesrc.bench import DictIds, combined_subblocks, group_subblock_starts, load_protocol, score, train, write_samples
from dtesrc.corpus import corpus_dir, iter_meta, iter_records, load_manifest
from dtesrc.paths import RESULTS
from dtesrc.provenance import file_sha256, hardware, provenance
from dtesrc.routing import Grouping, split_budget
from dtesrc.splits import load, sample_indices

MAX_MEMBERS = 50   # keys listed per group in the record (all are hashed)
DEFAULT_GROUPINGS = ["source:1", "source:2", "source:4", "source:8", "source:16", "host", "type:4", "type:8", "type:16"]


def grid(spec: dict) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, v)) for v in itertools.product(*(spec[k] for k in keys))]


def uniform_positions(lens: np.ndarray, target: int, seed: int) -> np.ndarray:
    """Positions (into ``lens``) of the protocol's uniform sample of about ``target`` bytes."""
    n = len(lens)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(n, math.ceil(target / (int(lens.sum()) / n)))
    return np.asarray(sample_indices(n, k, seed), dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus")
    ap.add_argument("--split", default="v1")
    ap.add_argument("--groupings", nargs="+", default=DEFAULT_GROUPINGS)
    ap.add_argument("--budgets", nargs="+", default=["total", "each"], choices=("total", "equal", "each"))
    ap.add_argument("--training", nargs="+", default=["mining", "hindsight"], choices=("mining", "hindsight"))
    ap.add_argument("--size", type=int, help="dictionary size (default: protocol development size)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4, help="groups trained in parallel")
    ap.add_argument("--trainer", default="tuned", choices=("tuned", "default"),
                    help="tuned: FastCOVER over the protocol grid, scored on the tuning sample (default); "
                         "default: one run of libzstd's own search as `zstd --train` does (protocol fastcover_default)")
    ap.add_argument("--exclude-heldout", action="store_true",
                    help="unseen-source experiment: drop the split's held-out sources from training and tuning "
                         "(validation still scores every record; held-out sources go to the grouping's rest group)")
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true",
                    help="keep samples and trial dictionaries in the ignored artifacts/ folder")
    args = ap.parse_args()

    proto = load_protocol()
    size = args.size or proto["development_size"]
    multiple = proto["training_sample"]["target_bytes_per_dict_byte"]
    tun = proto["tuning"]
    level = proto["compression_level"]
    roundtrip = proto["evaluation"]["roundtrip_check"]
    sp = load(args.corpus, args.split)
    blocks = {b: sp[b] for b in ("mining", "scoring", "validation")}
    end = blocks["validation"].end
    run_id = args.run_id or f"{dt.date.today().isoformat()}-multidict-{args.corpus}-s{args.seed}"
    out = RESULTS / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --run-id")
    (out / "dicts").mkdir(parents=True)
    art = out / "artifacts"
    art.mkdir()
    t_run = time.perf_counter()
    load_start = os.getloadavg()

    # pass 1: source and length of every record up to the end of validation
    cdir = corpus_dir(args.corpus)
    names: dict[str, int] = {}
    codes = np.empty(end, dtype=np.int32)
    lens = np.empty(end, dtype=np.int64)
    for i, ((_, src), rec) in enumerate(zip(iter_meta(cdir), iter_records(cdir))):
        if i >= end:
            break
        codes[i] = names.setdefault(src, len(names))
        lens[i] = len(rec)
    srcs = list(names)
    print(f"scanned {end:,} records, {len(srcs)} sources", flush=True)

    m = blocks["mining"]
    held = np.array([args.exclude_heldout and sp.heldout(s) for s in srcs], dtype=bool)
    if args.exclude_heldout:
        print(f"excluding {int(held.sum())} held-out sources from training and tuning", flush=True)
    mining_bytes: Counter[str] = Counter()
    per_code = np.bincount(codes[m.start:m.end], weights=lens[m.start:m.end], minlength=len(srcs))
    for c, b in enumerate(per_code):
        if b and not held[c]:
            mining_bytes[srcs[c]] = int(b)
    groupings = [Grouping(s, mining_bytes) for s in args.groupings]

    train_block = {"mining": "mining", "hindsight": "validation"}
    feedback_block = {"mining": tun["score_block"], "hindsight": "validation"}

    # feedback samples: the protocol's uniform tuning sample of each feedback block
    feedback_pos = {}
    for mode in args.training:
        b = blocks[feedback_block[mode]]
        bl = lens[b.start:b.end]
        fp = (b.start + uniform_positions(bl, tun["score_max_bytes"], args.seed)
              if bl.sum() > tun["score_max_bytes"] else np.arange(b.start, b.end))
        feedback_pos[mode] = fp[~held[codes[fp]]] if mode == "mining" else fp

    # training-sample positions of every configuration and group
    configs, skipped = [], []
    for mode in args.training:
        b = blocks[train_block[mode]]
        for g in groupings:
            gid_of_code = np.array([g.of(s) for s in srcs], dtype=np.int32)
            gid = gid_of_code[codes[b.start:b.end]]
            if mode == "mining":
                gid = np.where(held[codes[b.start:b.end]], -1, gid)
            for budget in args.budgets:
                if budget in ("each", "equal") and len(g) == 1:
                    continue
                try:
                    sizes = (split_budget(size, g.bytes) if budget == "total" else
                             split_budget(size, [1] * len(g)) if budget == "equal" else [size] * len(g))
                except ValueError as e:   # too many groups for the floor
                    skipped.append({"training": mode, "grouping": g.spec, "budget": budget, "reason": str(e)})
                    print(f"skipped {mode} {g.spec} {budget}: {e}", flush=True)
                    continue
                groups = []
                for i, s in enumerate(sizes):
                    where = np.flatnonzero(gid == i)
                    pick = where[uniform_positions(lens[b.start:b.end][where], s * multiple, args.seed)]
                    groups.append({"size": s, "train_pos": b.start + pick})
                configs.append({"mode": mode, "grouping": g, "gid_of_code": gid_of_code,
                                "budget": budget, "groups": groups})

    need = np.zeros(end, dtype=bool)
    for c in configs:
        for gr in c["groups"]:
            need[gr["train_pos"]] = True
    for p in feedback_pos.values():
        need[p] = True
    v = blocks["validation"]
    need[v.start:v.end] = True

    # pass 2: the records needed
    recs: dict[int, bytes] = {}
    for i, rec in enumerate(iter_records(cdir)):
        if i >= end:
            break
        if need[i]:
            recs[i] = rec
    print(f"loaded {len(recs):,} records", flush=True)

    results = []
    for ci, c in enumerate(configs):
        g: Grouping = c["grouping"]
        label = f"{c['mode']}-{g.spec.replace(':', '')}-{c['budget']}"
        cart = art / label
        cart.mkdir()
        ids = DictIds(proto)
        fb = feedback_pos[c["mode"]]
        fb_gid = c["gid_of_code"][codes[fb]]
        val_gid = c["gid_of_code"][codes[v.start:v.end]]

        def run_group(i: int) -> dict:
            gr = c["groups"][i]
            s = gr["size"]
            spath = cart / f"g{i}-samples.txt"
            n, nbytes = write_samples((recs[p] for p in gr["train_pos"]), spath)
            feedback = [recs[p] for p in fb[fb_gid == i]]
            positions = np.flatnonzero(val_gid == i)
            evalrecs = [recs[v.start + int(p)] for p in positions]
            mem = g.members[i]
            entry = {"group": g.names[i], "n_members": len(mem), "members": mem[:MAX_MEMBERS],
                     "members_sha256": hashlib.sha256("\n".join(mem).encode()).hexdigest(),
                     "mining_bytes": g.bytes[i], "dict_size": s,
                     "train_records": n, "train_bytes": nbytes, "feedback_records": len(feedback),
                     "eval_records": len(evalrecs)}
            best, tried = None, []
            if n and args.trainer == "default":
                p = dict(proto["fastcover_default"])
                p.pop("description", None)
                path = cart / f"g{i}-default.dict"
                try:
                    rep = train("fastcover", s, ids(), level, spath, path, p)
                    tried.append({"params": {k: rep.get(k, p.get(k)) for k in ("k", "d", "f", "accel")},
                                  "dict_id": rep["dict_id"], "train_seconds": rep["train_seconds"]})
                    best = (0, tried[-1]["params"], path, rep)
                except RuntimeError as e:
                    tried.append({"params": p, "error": str(e)[:200]})
            elif n:
                for p in (p for p in grid(tun["fastcover_grid"]) if p["k"] <= s):
                    path = cart / f"g{i}-k{p['k']}-d{p['d']}.dict"
                    try:
                        rep = train("fastcover", s, ids(), level, spath, path, p)
                    except RuntimeError as e:
                        tried.append({"params": p, "error": str(e)[:200]})
                        continue
                    sb = score(feedback, proto, path.read_bytes())["compressed_bytes"] if feedback else 0
                    tried.append({"params": p, "dict_id": rep["dict_id"], "train_seconds": rep["train_seconds"],
                                  "score_bytes": sb})
                    if best is None or sb < best[0]:
                        best = (sb, p, path, rep)
            entry["tuning"] = tried
            d = None
            if best:
                _, p, path, rep = best
                final = out / "dicts" / label / f"g{i}.dict"
                final.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, final)
                d = final.read_bytes()
                entry.update(params=p, dictionary={"path": final.relative_to(RESULTS).as_posix(), "bytes": len(d),
                                                   "dict_id": rep["dict_id"], "sha256": file_sha256(final)})
            ev = score(evalrecs, proto, d, group_subblock_starts(v, positions), roundtrip)
            ev.pop("by_length_class", None)
            entry["eval"] = ev
            return entry

        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.jobs) as ex:
            entries = list(ex.map(run_group, range(len(g))))
        total = sum(e["eval"]["compressed_bytes"] for e in entries)
        res = {"label": label, "training": c["mode"], "grouping": g.spec, "budget": c["budget"],
               "n_groups": len(g), "dict_bytes_total": sum(e.get("dictionary", {}).get("bytes", 0) for e in entries),
               "compressed_bytes": total, "subblocks": combined_subblocks(entries), "raw_bytes": sum(e["eval"]["raw_bytes"] for e in entries),
               "n_records": sum(e["eval"]["n_records"] for e in entries),
               "seconds": round(time.perf_counter() - t0, 1), "groups": entries}
        assert res["n_records"] == v.n_records
        results.append(res)
        print(f"[{ci + 1}/{len(configs)}] {label}: {total:,} bytes, {len(g)} groups, "
              f"{res['dict_bytes_total']:,} dictionary bytes ({res['seconds']}s)", flush=True)

    man = load_manifest(cdir)
    record = {
        "run_id": run_id, "kind": "diagnostic", "script": "scripts/multidict.py",
        "dataset": {"corpus_id": args.corpus, "records_sha256": sp.records_sha256, "split_version": args.split},
        "data_scored": {"block": "validation", "start": v.start, "end": v.end, "n_records": v.n_records,
                        "subblock_starts": v.subblock_starts},
        "seed": args.seed, "development_size": size, "sample_multiple": multiple, "trainer": args.trainer,
        "exclude_heldout": args.exclude_heldout,
        "protocol_version": proto["protocol_version"], "compression_level": level, "frame_settings": proto["frame"],
        "zstd": {"libzstd": man["provenance"]["environment"]["libzstd"]},
        "hardware": hardware(),
        "load_average": {"start": [round(x, 2) for x in load_start], "end": [round(x, 2) for x in os.getloadavg()]},
        "provenance": provenance("scripts/multidict.py"),
        "wall_seconds": round(time.perf_counter() - t_run, 1),
        "skipped": skipped,
        "results": results,
    }
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    write_summary(out, record)
    print((out / "summary.md").read_text())


def write_summary(out, record: dict) -> None:
    rows = record["results"]
    L = [f"# {record['run_id']}", "",
         f"Corpus `{record['dataset']['corpus_id']}`, validation block ({record['data_scored']['n_records']:,} records), "
         f"seed {record['seed']}, level {record['compression_level']}, tuned FastCOVER per group, "
         f"commit `{record['provenance']['git_commit'][:12]}`. "
         "Reference per training mode: one dictionary of the same size (`source:1`).", "",
         "| training | grouping | budget | groups | dictionary bytes | compressed bytes | vs one dictionary |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        ref = next((x["compressed_bytes"] for x in rows if x["training"] == r["training"]
                    and x["n_groups"] == 1 and x["budget"] == "total"), None)
        vs = f"{100 * (ref - r['compressed_bytes']) / ref:+.1f}%" if ref else ""
        L.append(f"| {r['training']} | {r['grouping']} | {r['budget']} | {r['n_groups']} | {r['dict_bytes_total']:,} | "
                 f"{r['compressed_bytes']:,} | {vs} |")
    L += ["", "Budget `total`: the size split over the groups by mining bytes (1 KiB floor); `equal`: split "
          "evenly; `each`: the size per group. Positive = fewer bytes than one dictionary."]
    (out / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
