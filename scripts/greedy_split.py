#!/usr/bin/env python3
"""First splitting method: choose groups and dictionary sizes for a total budget B.

    uv run scripts/greedy_split.py ait-russellmitchell                  # B = 32..512 KiB, seed 1
    uv run scripts/greedy_split.py rcaeval-re3-tt-logs --seed 2

Method (``src/dtesrc/splitting.py``), using only the mining and scoring blocks:

1. units: the ``--max-units`` sources with the most mining bytes, the rest one shared unit;
   fingerprint = hashed byte 4-gram frequencies of a 256 KiB uniform sample of each unit's
   mining records; average-linkage clustering on cosine similarity gives a binary tree;
2. cost curves: for every node of the tree (``--mode tree``, v2; or every group of the cuts
   at ``--cuts`` group counts, ``--mode cuts``, v1) and every ladder size (1 KiB, 2 KiB, ...,
   the largest budget; at most 1/20 of the group's mining bytes), FastCOVER trained on a
   uniform 100x sample of the group's mining records with k in {200, 800, 3200} (k <= size),
   d = 6, scored on the group's records in the protocol's 16 MB tuning sample of the
   scoring block; the best k gives the cost. Size 0 = no dictionary;
3. for each budget B: v2 picks the cheapest frontier of the tree (each frontier node one
   group) and its sizes exactly, by min-plus convolution up the tree (``tree_allocate``);
   v1 picks the cheapest sizes per cut and the cheapest cut. Guard (``--min-gain P``, tree
   mode): if the chosen frontier's estimated cost is less than P% below that of one
   dictionary (the root at its best size within B), keep the one dictionary. Choosing the
   cheapest of many frontiers on the same tuning sample is optimistic; on BGL the split's
   estimated gain was 0.4-0.8% and it lost on validation.
4. v3 (``--pick``): per chosen group, 5 more candidates with the tuned parameters (sample
   seeds +100 and +200, and a ``recent`` sample with half its bytes from the earlier half of
   the scoring block, for each of the 3 seeds); the one that compresses the group's records in
   a 16 MB uniform sample of the *later* half of the scoring block best is kept (ties: the
   run's own). Its content is then re-finalized with its own training sample
   (``build/bin/dedit``) and the re-finalized copy is kept if it is better on the same judge.

The chosen dictionaries are then trained as the baselines are (the same 100x sample,
FastCOVER tuned over the protocol grid on the same tuning records) and the validation block
is scored once, every record with its group's dictionary (or none). Compare with the budget
curve (scripts/multidict_curve.sh) of the same seed.

Writes results/<run_id>/record.json and summary.md; final dictionaries to dicts/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dtesrc.bench import DictIds, combined_subblocks, group_subblock_starts, load_protocol, score, train, write_samples
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.paths import REPO_ROOT, RESULTS
from dtesrc.provenance import file_sha256, hardware, provenance
from dtesrc.splits import load, sample_indices
from dtesrc.splitting import allocate, average_linkage, fingerprint, linkage_tree, tree_allocate, tree_members

BUDGETS = [32768, 65536, 131072, 262144, 524288]
SELECT_K = (200, 800, 3200)
SELECT_D = 6
FINGERPRINT_BYTES = 256 * 1024
MIN_SAMPLE_MULTIPLE = 20   # ladder sizes up to group mining bytes / 20
PICK_SEED_OFFSETS = (0, 100, 200)
DEDIT = REPO_ROOT / "build" / "bin" / "dedit"


class LockedIds(DictIds):
    """DictIds safe to call from several training threads."""

    def __init__(self, proto: dict):
        super().__init__(proto)
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            return super().__call__()


def uniform_positions(lens: np.ndarray, target: int, seed: int) -> np.ndarray:
    n = len(lens)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(n, math.ceil(target / (int(lens.sum()) / n)))
    return np.asarray(sample_indices(n, k, seed), dtype=np.int64)


def grid(spec: dict) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, v)) for v in itertools.product(*(spec[k] for k in keys))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus")
    ap.add_argument("--split", default="v1")
    ap.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-units", type=int, default=63)
    ap.add_argument("--mode", default="tree", choices=("tree", "cuts"),
                    help="tree: best frontier of the similarity tree (v2); cuts: best fixed cut (v1)")
    ap.add_argument("--cuts", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--pick", action="store_true",
                    help="v3: per group, choose among 6 candidates (3 sample seeds x mining/recent) on the later half "
                         "of the scoring block, then keep a re-finalized copy if it is better there")
    ap.add_argument("--min-gain", type=float, default=0.0,
                    help="tree mode: keep one dictionary (the root at its best size within B) unless the chosen "
                         "frontier's estimated cost is at least this many percent below it (default 0: off)")
    ap.add_argument("--exclude-heldout", action="store_true",
                    help="unseen-source experiment: the split's held-out sources take no part in any choice or "
                         "training sample; in validation they are routed like any unknown source (rest unit, "
                         "else the largest unit)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true",
                    help="keep samples and trial dictionaries in the ignored artifacts/ folder")
    args = ap.parse_args()

    proto = load_protocol()
    multiple = proto["training_sample"]["target_bytes_per_dict_byte"]
    tun = proto["tuning"]
    level = proto["compression_level"]
    sp = load(args.corpus, args.split)
    m, sc, v = sp["mining"], sp["scoring"], sp["validation"]
    end = v.end
    run_id = args.run_id or f"{dt.date.today().isoformat()}-greedy-{args.corpus}-s{args.seed}"
    out = RESULTS / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --run-id")
    (out / "dicts").mkdir(parents=True)
    art = out / "artifacts"
    art.mkdir()
    t_run = time.perf_counter()
    load_start = os.getloadavg()
    cdir = corpus_dir(args.corpus)

    # pass 1: source and length of every record
    names: dict[str, int] = {}
    codes = np.empty(end, dtype=np.int32)
    lens = np.empty(end, dtype=np.int64)
    for i, ((_, src), rec) in enumerate(zip(iter_meta(cdir), iter_records(cdir))):
        if i >= end:
            break
        codes[i] = names.setdefault(src, len(names))
        lens[i] = len(rec)
    srcs = list(names)
    per_code = np.bincount(codes[m.start:m.end], weights=lens[m.start:m.end], minlength=len(srcs)).astype(np.int64)
    held = np.array([args.exclude_heldout and sp.heldout(x) for x in srcs], dtype=bool)
    per_code[held] = 0
    if args.exclude_heldout:
        print(f"excluding {int(held.sum())} held-out sources", flush=True)

    # units: the largest sources, the rest shared
    ranked = sorted((c for c in range(len(srcs)) if per_code[c] > 0), key=lambda c: (-per_code[c], srcs[c]))
    own = ranked[:args.max_units] if len(ranked) > args.max_units + 1 else ranked
    unit_of_code = np.full(len(srcs), len(own), dtype=np.int32)       # unseen sources -> rest unit
    for u, c in enumerate(own):
        unit_of_code[c] = u
    has_rest = len(own) < len(ranked)
    n_units = len(own) + (1 if has_rest else 0)
    if not has_rest:
        unit_of_code[unit_of_code == len(own)] = 0                    # no rest unit: unseen -> largest
    unit_names = [srcs[c] for c in own] + (["*rest*"] if has_rest else [])
    train_unit_of_code = unit_of_code.copy()           # for every choice and sample: held-out -> no unit
    train_unit_of_code[held] = n_units
    m_units = train_unit_of_code[codes[m.start:m.end]]
    unit_bytes = np.bincount(m_units, weights=lens[m.start:m.end], minlength=n_units).astype(np.int64)

    # pass 2a: fingerprint samples
    fp_pos = {}
    for u in range(n_units):
        where = np.flatnonzero(m_units == u)
        fp_pos[u] = m.start + where[uniform_positions(lens[m.start:m.end][where], FINGERPRINT_BYTES, args.seed)]
    want = np.zeros(end, dtype=bool)
    for p in fp_pos.values():
        want[p] = True
    got = {}
    for i, rec in enumerate(iter_records(cdir)):
        if i >= m.end:
            break
        if want[i]:
            got[i] = rec
    fps = np.stack([fingerprint([got[p] for p in fp_pos[u]]) for u in range(n_units)])
    del got
    sim = fps @ fps.T
    levels = average_linkage(sim)
    cuts = {k: levels[k - 1] for k in sorted(set(args.cuts)) if k <= n_units} if args.mode == "cuts" else {}
    merges = linkage_tree(sim)
    nodes = tree_members(n_units, merges)
    print(f"{len(srcs)} sources, {n_units} units, mode {args.mode}", flush=True)

    # groups (unique member sets) and their ladders
    groups: dict[tuple[int, ...], dict] = {}
    candidates = [m for part in cuts.values() for m in part] if args.mode == "cuts" else nodes
    for members in candidates:
        key = tuple(members)
        if key not in groups:
            gb = int(unit_bytes[list(members)].sum())
            ladder = [s for s in (1024 << i for i in range(20)) if s <= max(args.budgets)
                      and (s == 1024 or s * MIN_SAMPLE_MULTIPLE <= gb)]
            groups[key] = {"members": list(members), "mining_bytes": gb, "ladder": ladder}
    gkeys = list(groups)
    print(f"{len(gkeys)} distinct groups, {sum(len(g['ladder']) for g in groups.values())} ladder points", flush=True)

    # training samples and tuning records
    in_group = {}
    for key in gkeys:
        mask = np.isin(m_units, groups[key]["members"])
        in_group[key] = np.flatnonzero(mask)
    sample_pos = {}
    for key in gkeys:
        where = in_group[key]
        gl = lens[m.start:m.end][where]
        for s in groups[key]["ladder"]:
            sample_pos[(key, s)] = m.start + where[uniform_positions(gl, s * multiple, args.seed)]
    scl = lens[sc.start:sc.end]
    fb = (sc.start + uniform_positions(scl, tun["score_max_bytes"], args.seed)
          if scl.sum() > tun["score_max_bytes"] else np.arange(sc.start, sc.end))
    want = np.zeros(end, dtype=bool)
    for p in sample_pos.values():
        want[p] = True
    want[fb] = True
    want[v.start:v.end] = True
    recs: dict[int, bytes] = {}
    for i, rec in enumerate(iter_records(cdir)):
        if i >= end:
            break
        if want[i]:
            recs[i] = rec
    fb_units = train_unit_of_code[codes[fb]]
    feedback = {key: [recs[p] for p in fb[np.isin(fb_units, groups[key]["members"])]] for key in gkeys}
    print(f"loaded {len(recs):,} records", flush=True)

    # cost curves
    ids = LockedIds(proto)
    t0 = time.perf_counter()

    def cost_point(task):
        key, s = task
        gi = gkeys.index(key)
        spath = art / f"sel-g{gi}-{s}.txt"
        n, _ = write_samples((recs[p] for p in sample_pos[(key, s)]), spath)
        best = None
        tried = []
        for k in (k for k in SELECT_K if k <= s):
            path = art / f"sel-g{gi}-{s}-k{k}.dict"
            p = {"k": k, "d": SELECT_D, "f": 20, "accel": 1}
            try:
                train("fastcover", s, ids(), level, spath, path, p)
            except RuntimeError as e:
                tried.append({"k": k, "error": str(e)[:120]})
                continue
            c = score(feedback[key], proto, path.read_bytes())["compressed_bytes"]
            path.unlink()
            tried.append({"k": k, "cost": c})
            if best is None or c < best:
                best = c
        spath.unlink()
        return key, s, best, tried

    for key in gkeys:
        groups[key]["cost"] = {0: score(feedback[key], proto, None)["compressed_bytes"]}
        groups[key]["select"] = {}
    tasks = [(key, s) for key in gkeys for s in groups[key]["ladder"]]
    with ThreadPoolExecutor(args.jobs) as ex:
        for key, s, best, tried in ex.map(cost_point, tasks):
            if best is not None:
                groups[key]["cost"][s] = best
            groups[key]["select"][s] = tried
    select_seconds = round(time.perf_counter() - t0, 1)
    print(f"cost curves: {len(tasks)} points in {select_seconds}s", flush=True)

    # allocation per budget
    choices = []
    for B in args.budgets:
        per_cut = {}
        if args.mode == "cuts":
            best = None
            for k, part in cuts.items():
                costs = [groups[tuple(mem)]["cost"] for mem in part]
                total, sizes = allocate(costs, B)
                per_cut[k] = {"estimated_cost": total, "sizes": sizes}
                if best is None or total < best[0]:
                    best = (total, k, sizes)
            ch = {"budget": B, "cut": best[1], "part": cuts[best[1]], "sizes": best[2], "estimated_cost": best[0]}
        else:
            total, frontier = tree_allocate(n_units, merges, [groups[tuple(nodes[v])]["cost"] for v in range(len(nodes))], B)
            root = len(nodes) - 1
            rcost, rsize = min((c, sz) for sz, c in groups[tuple(nodes[root])]["cost"].items() if sz <= B)
            gain = 100 * (rcost - total) / rcost
            guard = {"min_gain_pct": args.min_gain, "estimated_gain_pct": round(gain, 3),
                     "root_estimated_cost": rcost, "root_size": rsize, "fell_back": False}
            if len(frontier) > 1 and gain < args.min_gain:
                frontier, total, guard["fell_back"] = [(root, rsize)], rcost, True
            ch = {"budget": B, "cut": len(frontier), "part": [nodes[v] for v, _ in frontier],
                  "sizes": [sz for _, sz in frontier], "frontier_nodes": [v for v, _ in frontier], "estimated_cost": total,
                  "guard": guard}
        ch["per_cut"] = per_cut
        choices.append(ch)
        print(f"B={B // 1024} KiB: {len(ch['part'])} groups, sizes {[s // 1024 for s in ch['sizes']]} KiB", flush=True)

    # v3 (--pick): extra candidate samples and the held-out judge (later half of the scoring block)
    half = sc.start + sc.n_records // 2
    all_units = train_unit_of_code[codes]
    pick_pos, judge_pos = {}, {}
    if args.pick:
        if not DEDIT.exists():
            raise SystemExit("build/bin/dedit missing: run scripts/build_tools.sh")
        hl = lens[half:sc.end]
        judge_all = (half + uniform_positions(hl, tun["score_max_bytes"], args.seed)
                     if hl.sum() > tun["score_max_bytes"] else np.arange(half, sc.end))

        def block_pick(lo, hi, mem, target, sd):
            where = lo + np.flatnonzero(np.isin(all_units[lo:hi], mem))
            return where[uniform_positions(lens[where], target, sd)]

        for ch in choices:
            for mem, s in zip(ch["part"], ch["sizes"]):
                key = tuple(mem)
                if not s or (key, s) in pick_pos:
                    continue
                judge_pos[key] = judge_all[np.isin(all_units[judge_all], mem)]
                target = s * multiple
                cands = {}
                for off in PICK_SEED_OFFSETS:
                    sd = args.seed + off
                    if off:
                        cands[("mining", off)] = block_pick(m.start, m.end, mem, target, sd)
                    cands[("recent", off)] = np.sort(np.concatenate([block_pick(m.start, m.end, mem, target // 2, sd),
                                                                     block_pick(sc.start, half, mem, target - target // 2, sd)]))
                pick_pos[(key, s)] = cands
        want = np.zeros(end, dtype=bool)
        for cands in pick_pos.values():
            for p_ in cands.values():
                want[p_] = True
        for p_ in judge_pos.values():
            want[p_] = True
        want[list(recs)] = False
        for i, rec in enumerate(iter_records(cdir)):
            if i >= end:
                break
            if want[i]:
                recs[i] = rec
        print(f"pick: {sum(len(c) for c in pick_pos.values())} extra candidates, judge {len(judge_all):,} records", flush=True)

    def judge_bytes(key, d):
        return score([recs[int(p_)] for p_ in judge_pos[key]], proto, d)["compressed_bytes"]

    # final: protocol training of the chosen dictionaries, validation scored once
    v_units = unit_of_code[codes[v.start:v.end]]
    results = []
    for ch in choices:
        part = ch["part"]
        label = f"{ch['budget'] // 1024}k"
        fids = LockedIds(proto)
        gid_of_unit = np.empty(n_units, dtype=np.int32)
        for gi, mem in enumerate(part):
            gid_of_unit[mem] = gi
        v_gid = gid_of_unit[v_units]

        def final_group(gi: int) -> dict:
            mem, s = part[gi], ch["sizes"][gi]
            key = tuple(mem)
            positions = np.flatnonzero(v_gid == gi)
            evalrecs = [recs[v.start + int(p)] for p in positions]
            entry = {"members": [unit_names[u] for u in mem][:50], "n_members": len(mem), "dict_size": s,
                     "mining_bytes": groups[key]["mining_bytes"], "estimated_cost": groups[key]["cost"].get(s)}
            d = None
            if s:
                spath = art / f"final-{label}-g{gi}.txt"
                n, nb = write_samples((recs[p] for p in sample_pos[(key, s)]), spath)
                best, tried = None, []
                for p in (p for p in grid(tun["fastcover_grid"]) if p["k"] <= s):
                    path = art / f"final-{label}-g{gi}-k{p['k']}-d{p['d']}.dict"
                    try:
                        rep = train("fastcover", s, fids(), level, spath, path, p)
                    except RuntimeError as e:
                        tried.append({"params": p, "error": str(e)[:120]})
                        continue
                    c = score(feedback[key], proto, path.read_bytes())["compressed_bytes"]
                    tried.append({"params": p, "score_bytes": c, "train_seconds": rep["train_seconds"]})
                    if best is None or c < best[0]:
                        best = (c, p, path, rep)
                entry.update(train_records=n, train_bytes=nb, tuning=tried)
                if best and args.pick:
                    _, p, path, rep = best
                    own_j = judge_bytes(key, path.read_bytes())
                    cand_res = {"mining+0": own_j}
                    chosen = (own_j, "mining+0", path, rep, spath)
                    for (src_, off), pos_ in pick_pos[(key, s)].items():
                        tag = f"{src_}+{off}"
                        cs = art / f"final-{label}-g{gi}-{tag}.txt"
                        write_samples((recs[int(q)] for q in pos_), cs)
                        cp = art / f"final-{label}-g{gi}-{tag}.dict"
                        try:
                            crep = train("fastcover", s, fids(), level, cs, cp, p)
                        except RuntimeError:
                            continue
                        jb = judge_bytes(key, cp.read_bytes())
                        cand_res[tag] = jb
                        if jb < chosen[0]:
                            chosen = (jb, tag, cp, crep, cs)
                    jb, tag, cpath, crep, cs = chosen
                    content = art / f"final-{label}-g{gi}-chosen.content"
                    subprocess.run([str(DEDIT), "content", str(cpath), str(content)], check=True, capture_output=True)
                    rf = art / f"final-{label}-g{gi}-refinal.dict"
                    rid = fids()
                    subprocess.run([str(DEDIT), "finalize", "--size", str(s), "--dict-id", str(rid), "--level", str(level),
                                    str(content), str(cs), str(rf)], check=True, capture_output=True)
                    rj = judge_bytes(key, rf.read_bytes())
                    refinal = rj < jb
                    entry["pick"] = {"judge_records": len(judge_pos[key]), "judge_bytes": cand_res, "chosen": tag,
                                     "refinalized_judge_bytes": rj, "refinalized": refinal}
                    if refinal:
                        crep = dict(crep, dict_id=rid)
                        cpath = rf
                    best = (best[0], p, cpath, crep)
                if best:
                    _, p, path, rep = best
                    final = out / "dicts" / label / f"g{gi}.dict"
                    final.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, final)
                    d = final.read_bytes()
                    entry.update(params=p, dictionary={"path": final.relative_to(RESULTS).as_posix(), "bytes": len(d),
                                                       "dict_id": rep["dict_id"], "sha256": file_sha256(final)})
            ev = score(evalrecs, proto, d, group_subblock_starts(v, positions), proto["evaluation"]["roundtrip_check"])
            ev.pop("by_length_class", None)
            entry["eval"] = ev
            return entry

        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.jobs) as ex:
            entries = list(ex.map(final_group, range(len(part))))
        for f in art.glob(f"final-{label}-*"):
            f.unlink()
        total = sum(e["eval"]["compressed_bytes"] for e in entries)
        assert sum(e["eval"]["n_records"] for e in entries) == v.n_records
        results.append({"budget": ch["budget"], "cut": ch["cut"], "frontier_nodes": ch.get("frontier_nodes"), "n_groups": len(part),
                        "n_dictionaries": sum(1 for e in entries if e.get("dictionary")),
                        "dict_bytes_total": sum(e.get("dictionary", {}).get("bytes", 0) for e in entries),
                        "estimated_cost": ch["estimated_cost"], "compressed_bytes": total, "subblocks": combined_subblocks(entries),
                        "raw_bytes": sum(e["eval"]["raw_bytes"] for e in entries),
                        "seconds": round(time.perf_counter() - t0, 1), "per_cut": ch["per_cut"], "guard": ch.get("guard"),
                        "groups": entries})
        print(f"B={label}: {total:,} bytes ({results[-1]['n_dictionaries']} dictionaries)", flush=True)

    record = {
        "run_id": run_id, "kind": "method",
        "method": "greedy-split " + ("v3 (tree frontier, per-group pick, re-finalize)" + (f", guard {args.min_gain:g}%" if args.min_gain else "")
                                     if args.pick else
                                     "v2 (tree frontier)" if args.mode == "tree" else "v1 (cuts)"), "script": "scripts/greedy_split.py",
        "dataset": {"corpus_id": args.corpus, "records_sha256": sp.records_sha256, "split_version": args.split},
        "data_scored": {"block": "validation", "start": v.start, "end": v.end, "n_records": v.n_records,
                        "subblock_starts": v.subblock_starts},
        "seed": args.seed, "settings": {"mode": args.mode, "pick": args.pick, "min_gain_pct": args.min_gain, "exclude_heldout": args.exclude_heldout,
                                        "excluded_sources": int(held.sum()), "pick_seed_offsets": PICK_SEED_OFFSETS, "max_units": args.max_units, "cuts": list(cuts), "select_k": SELECT_K,
                                        "select_d": SELECT_D, "fingerprint_bytes": FINGERPRINT_BYTES,
                                        "ngram": 4, "min_sample_multiple": MIN_SAMPLE_MULTIPLE,
                                        "sample_multiple": multiple},
        "units": [{"name": unit_names[u], "mining_bytes": int(unit_bytes[u])} for u in range(n_units)],
        "mode": args.mode, "cuts": {str(k): part for k, part in cuts.items()}, "tree_merges": merges,
        "groups": [{"members": g["members"], "mining_bytes": g["mining_bytes"],
                    "cost": {str(s): c for s, c in g["cost"].items()}, "select": {str(s): t for s, t in g["select"].items()}}
                   for g in groups.values()],
        "select_seconds": select_seconds,
        "protocol_version": proto["protocol_version"], "compression_level": level, "frame_settings": proto["frame"],
        "hardware": hardware(),
        "load_average": {"start": [round(x, 2) for x in load_start], "end": [round(x, 2) for x in os.getloadavg()]},
        "provenance": provenance("scripts/greedy_split.py"),
        "wall_seconds": round(time.perf_counter() - t_run, 1),
        "results": results,
    }
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    L = [f"# {run_id}", "", f"Corpus `{args.corpus}`, validation block, seed {args.seed}, {record['method']}, "
         f"commit `{record['provenance']['git_commit'][:12]}`.", "",
         "| budget | cut | groups | dictionaries | dictionary bytes | compressed bytes |", "|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['budget'] // 1024} KiB | {r['cut']} | {r['n_groups']} | {r['n_dictionaries']} | "
                 f"{r['dict_bytes_total']:,} | {r['compressed_bytes']:,} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
