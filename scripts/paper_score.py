#!/usr/bin/env python3
"""Score the fixed Y1-R5 configurations, once per chronological sub-block."""
import argparse
import csv
import fcntl
import hashlib
import json
import subprocess
from collections import defaultdict
from functools import lru_cache
from itertools import islice

from dtesrc.bench import load_protocol, score
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.harness import Routing
from dtesrc.paths import REPO_ROOT, RESULTS
from dtesrc.provenance import CODE_PATHS, file_sha256, git_commit, hardware, provenance
from dtesrc.routing import KEYS, REST, parse
from dtesrc.splits import SPLITS, load
from freeze_paper import CORPORA, PLAN, SEEDS, archive

ROLES = ("method", "strongest", "builtin", "single")
PREFIX = "2026-12-03-y1r5"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)


def folder(block, corpus):
    return RESULTS / f"{PREFIX}-{block}-{corpus}"


def preflight(block):
    head = git_commit()
    if head == "unknown" or head.endswith("-dirty"):
        raise ValueError("the scorer, settings and method must be committed")
    if git("show", f"HEAD:{PLAN.relative_to(REPO_ROOT)}") != PLAN.read_text().strip():
        raise ValueError("uncommitted freeze")
    # Documentation and result commits may land while the frozen scoring code stays identical.
    frozen = git("log", "-1", "--format=%H", "--", str(PLAN.relative_to(REPO_ROOT)))
    if git("diff", "--name-only", frozen, "--", *CODE_PATHS, "splits/v1"):
        raise ValueError("the method, scorer, freeze or split changed after sealing the plan")
    if block == "validation":
        return frozen
    with (SPLITS / "test_blocks.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["split_version"] == "v1" and r["block"] == "test1"]
    if row["status"] != "spent" or not row["planned_for"].startswith("Y1-R5 ") or not row["spent_date"]:
        raise ValueError("test1 must be spent for Y1-R5 first")
    if row["method_commit"] != frozen:
        raise ValueError("the ledger must identify the exact rehearsed freeze commit")
    if git("diff", "--name-only", "HEAD", "--", "splits/test_blocks.csv"):
        raise ValueError("commit the ledger first")
    for corpus in CORPORA:
        rec = json.loads((folder("validation", corpus) / "record.json").read_bytes())
        if rec["freeze_sha256"] != file_sha256(PLAN) or rec["frozen_commit"] != frozen or not rec["validation_match"]:
            raise ValueError(f"{corpus}: missing matching rehearsal")
    return frozen


def load_config(ref):
    rec, digest = archive(ref["run"])
    if digest != ref["record_sha256"]:
        raise ValueError("archived run changed: " + ref["run"])
    row = rec["results"][ref["row"]]
    groups = row.get("groups", [row])
    dictionaries = []
    for group in groups:
        d = group.get("dictionary")
        data = (RESULTS / d["path"]).read_bytes() if d else None
        if d:
            if hashlib.sha256(data).hexdigest() != d["sha256"]:
                raise ValueError(f"dictionary changed: {d['path']}")
        dictionaries.append(data)
    if "frontier_nodes" in row:
        routing = Routing(rec)
        # Each frontier node owns exactly its descendant units.
        by_unit = {u: g for g, node in enumerate(row["frontier_nodes"]) for u in routing.nodes[node]}
        def route(source):
            return by_unit[routing.uidx.get(source, routing.rest)]
    elif "grouping" in row:
        key = KEYS[parse(row["grouping"])[0]]
        by_name = {g["group"]: i for i, g in enumerate(groups)}
        fallback = by_name.get(REST, 0)
        def route(source):
            return by_name.get(key(source), fallback)
    else:
        def route(source):
            return 0
    return dictionaries, lru_cache(maxsize=None)(route)


def measure(records, sources, config, proto):
    dictionaries, route = config
    grouped = defaultdict(list)
    for rec, source in zip(records, sources, strict=True):
        grouped[route(source)].append(rec)
    total = {"compressed_bytes": 0, "frame_header_bytes": 0, "raw_bytes": 0, "n_records": 0,
             "literal_bytes_regenerated": 0}
    sections = defaultdict(int)
    lengths = defaultdict(lambda: defaultdict(int))
    for group, items in grouped.items():
        stats = score(items, proto, dictionaries[group], roundtrip=True)
        for k in total:
            total[k] += stats[k]
        for k, v in stats["sections"].items():
            sections[k] += v
        for bucket, metrics in stats["by_length_class"].items():
            for k, v in metrics.items():
                lengths[bucket][k] += v
    total["sections"] = sections
    total["by_length_class"] = lengths
    total["compressed_bytes_excl_header"] = total["compressed_bytes"] - total["frame_header_bytes"]
    return total


def score_corpus(block, corpus, frozen, out):
    plan = json.loads(PLAN.read_bytes())
    stamp = {"freeze_sha256": file_sha256(PLAN), "frozen_commit": frozen}
    final = out / "record.json"
    if final.exists():
        r = json.loads(final.read_bytes())
        if any(r[k] != v for k, v in stamp.items()):
            raise ValueError("existing run used another freeze")
        return r
    rows, configs, refs = [], {}, {}
    for cell in plan["cells"]:
        if cell["corpus"] != corpus:
            continue
        for seed in SEEDS:
            keys = {}
            for role in ROLES:
                ref = cell["roles"][role][seed - 1]
                key = f"{ref['run']}/{ref['row']}"
                if key not in configs:
                    configs[key] = load_config(ref)
                    refs[key] = ref
                keys[role] = key
            rows.append(dict(kib=cell["kib"], seed=seed, keys=keys))
    split = load(corpus, plan["split"])
    b = split[block]
    raw_expected = next(x["record_bytes"] for x in split.raw["blocks"] if x["name"] == block)
    cdir = corpus_dir(corpus)
    records = islice(iter_records(cdir), b.start, b.end)
    metadata = islice(iter_meta(cdir), b.start, b.end)
    parts = []
    proto = load_protocol()
    for i, (start, end) in enumerate(b.subblocks()):
        checkpoint = out / f"part-{i:02}.json"
        size = end - start
        items = list(islice(records, size))
        sources = [s for _, s in islice(metadata, size)]
        if len(items) != size or len(sources) != size:
            raise ValueError("truncated corpus")
        if checkpoint.exists():
            part = json.loads(checkpoint.read_bytes())
            if part["stamp"] != stamp or (start, end) != (part["start"], part["end"]):
                raise ValueError("mismatched checkpoint")
        else:
            part = dict(stamp=stamp, start=start, end=end,
                        scores={k: measure(items, sources, config, proto) for k, config in configs.items()})
            save(checkpoint, part)
        parts.append(part["scores"])
        print(f"{corpus} {block} {i+1}/{len(b.subblock_starts)}", flush=True)
    for key, ref in refs.items():
        scores = [p[key] for p in parts]
        if sum(x["raw_bytes"] for x in scores) != raw_expected or sum(x["n_records"] for x in scores) != b.n_records:
            raise ValueError("block coverage mismatch")
        if block == "validation" and sum(x["compressed_bytes"] for x in scores) != ref["validation_bytes"]:
            raise ValueError("validation total differs for " + key)
    if block == "validation":
        for row in rows:
            seed = row["seed"]
            suffix = "" if seed == 1 else f"-s{seed}"
            date = "2026-11-24" if corpus == "loghub-bgl" else "2026-11-25"
            old, _ = archive(f"{date}-headroom-{corpus}-budget{suffix}")
            if tuple(old["data_scored"]["subblock_starts"]) != b.subblock_starts:
                raise ValueError(f"{corpus}: validation boundaries differ from the original baseline")
            single, = [r for r in old["results"] if r["method"] == "fastcover-tuned" and
                       r["dict_size"] == 1024 * row["kib"]]
            expected = single["eval"]["subblocks"]
            for key in row["keys"].values():
                if [p[key]["raw_bytes"] for p in parts] != expected["raw_bytes"]:
                    raise ValueError(f"{key}: sub-block raw bytes differ from the archived baseline")
            key = row["keys"]["single"]
            if [p[key]["compressed_bytes"] for p in parts] != expected["compressed_bytes"]:
                raise ValueError(f"{key}: single dictionary bytes differ inside a sub-block")
    r = dict(**stamp, run_id=out.name, dataset=corpus, records_sha256=split.records_sha256,
             data_scored=dict(block=block, start=b.start, end=b.end, subblock_starts=b.subblock_starts),
             validation_match=(block == "validation"), protocol_version=proto["protocol_version"],
             compression_level=proto["compression_level"], frame=proto["frame"], roundtrip=True,
             seeds=list(SEEDS), provenance=provenance("scripts/paper_score.py"), hardware=hardware(),
             rows=rows, subblocks=parts)
    save(final, r)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("validation", "test1"))
    parser.add_argument("corpus", choices=CORPORA)
    args = parser.parse_args()
    frozen = preflight(args.block)
    out = folder(args.block, args.corpus)
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = score_corpus(args.block, args.corpus, frozen, out)
        table = ["| KiB | seed | method bytes | selected baseline bytes |", "|---|---|---|---|"]
        for row in r["rows"]:
            totals = [sum(p[row["keys"][k]]["compressed_bytes"] for p in r["subblocks"])
                      for k in ("method", "strongest")]
            table.append(f"| {row['kib']} | {row['seed']} | {totals[0]:,} | {totals[1]:,} |")
        (out / "summary.md").write_text(f"# {out.name}\n\n" + "\n".join(table) + "\n")
        for p in out.glob("part-*.json"):
            p.unlink()


if __name__ == "__main__":
    main()
