"""One supplemental replay of four existing Y1-R5 arms. Never trains or selects on test."""
import argparse
import csv
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dtesrc.bench import load_protocol
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.harness import ZBENCH, zbench
from dtesrc.paths import RESULTS
from dtesrc.provenance import CODE_PATHS, file_sha256, hardware, provenance
from dtesrc.splits import load
from freeze_paper import CORPORA, SEEDS, BUDGETS, archive, row_ref
from paper_score import git, load_config, save
from revision_report import FROZEN, DIGEST

PLAN = Path("paper/allocation-freeze.json")
LEDGER = Path("splits/test_blocks.csv")
FIXED = "tuned/mining-source16-total"
TAGS = ("equal", "proportional", "label-dp", "fixed")


def find(run, **fields):
    rec = archive(run)[0]
    i, = [i for i, row in enumerate(rec["results"]) if all(row[k] == v for k, v in fields.items())]
    return i


def build():
    """Seal the entire grid so identical-frontier comparisons remain possible."""
    plan = dict(paper="Y1-R5", block="reserve", parent=FROZEN, parent_sha256=DIGEST,
                selection="For each arm minimize summed validation bytes up to cap, ties smaller. "
                          "Also compare equal and proportional on identical frontiers at nominal sizes. "
                          "Compare Labels directly to fixed on source:16, excluding Mix and BGL from mixed summary.",
                cells={})
    for corpus in CORPORA:
        cells = []
        for kib in BUDGETS:
            roles = {tag: [] for tag in TAGS}
            for seed in SEEDS:
                ab = f"revision-ablation-{corpus}-s{seed}"
                fair = f"revision-fair-all-{corpus}-s{seed}"
                a, f = archive(ab)[0], archive(fair)[0]
                tree = a["source_run"]
                if (a["source_sha256"] != archive(tree)[1] or a["dataset"]["corpus_id"] != corpus
                        or f["dataset"] != corpus or a["dataset"]["records_sha256"] != f["records_sha256"]
                        or any(r["seed"] != seed or not r["roundtrip"] or r["data_scored"]["block"] != "validation"
                               for r in (a, f))):
                    raise ValueError("invalid input record")
                size = kib * 1024
                for tag in TAGS:
                    if tag == "fixed":
                        ref = row_ref(fair, find(fair, kib=kib, comparator=FIXED), size)
                        route = ref.copy()
                    else:
                        ref = row_ref(ab, find(ab, budget=size, variant=tag), size)
                        if tag == "label-dp":
                            key = "tuned/mining-host-total" if corpus == "mix-loghub" else FIXED
                            route = row_ref(fair, find(fair, kib=kib, comparator=key), size)
                            if f["results"][route["row"]]["grouping"] != a["label_grouping"]:
                                raise ValueError("wrong label key")
                        else:
                            route = row_ref(tree, find(tree, budget=size), size)
                    ref["route"] = route
                    roles[tag].append(ref)
            cells.append(dict(kib=kib, roles=roles))
            cells[-1]["selected"] = {tag: min(cells, key=lambda c: (
                sum(r["validation_bytes"] for r in c["roles"][tag]), c["kib"]))["kib"] for tag in TAGS}
        plan["cells"][corpus] = cells
    return plan


def folder(block, corpus):
    return RESULTS / f"revision-allocation-{block}-{corpus}"


def preflight(block):
    frozen = git("log", "-1", "--format=%H", "--", str(PLAN))
    if (not frozen or git("diff", "--name-only", frozen, "--", str(PLAN), "paper/score_allocation.py",
                          "paper/revision_report.py", "paper/revision-freeze.json", "splits/v1", *CODE_PATHS)
            or git("diff", "--name-only", FROZEN, "--", "paper/revision-freeze.json", *CODE_PATHS,
                   "splits/v1", ":(exclude)scripts/README.md")
            or json.loads(PLAN.read_bytes()) != build()):
        raise ValueError("freeze changed")
    stamp = dict(frozen_commit=frozen, freeze_sha256=file_sha256(PLAN), binary_sha256=file_sha256(ZBENCH))
    if block == "reserve":
        with LEDGER.open() as f:
            row, = [r for r in csv.DictReader(f) if r["split_version"] == "v1" and r["block"] == "reserve"]
        if (row["status"] != "spent" or row["method_commit"] != FROZEN or not row["planned_for"].startswith("Y1-R5 ")
                or "allocation supplement " + frozen not in row["notes"] or git("diff", "--name-only", "HEAD", "--", str(LEDGER))):
            raise ValueError("missing supplemental authorization")
        for corpus in CORPORA:
            rec = json.loads((folder("validation", corpus) / "record.json").read_bytes())
            if (not rec["validation_match"] or rec["dataset"] != corpus or rec["data_scored"]["block"] != "validation"
                    or not all(rec[k] == v for k, v in stamp.items())):
                raise ValueError("missing rehearsal")
    return stamp


def configurations(cells, checksum):
    for cell in cells:
        for tag, refs in cell["roles"].items():
            for seed, ref in zip(SEEDS, refs, strict=True):
                run, digest = archive(ref["run"])
                row = run["results"][ref["row"]]
                dataset = run if tag == "fixed" else run["dataset"]
                if digest != ref["record_sha256"] or dataset["records_sha256"] != checksum:
                    raise ValueError("archive mismatch")
                original, route = load_config(ref["route"])
                paths, lut = [], []
                for group in row["groups"]:
                    d = group.get("dictionary")
                    lut.append(len(paths) if d else -1)
                    if d:
                        path = RESULTS / d["path"]
                        if file_sha256(path) != d["sha256"] or path.stat().st_size != d["bytes"]:
                            raise ValueError("dictionary mismatch")
                        paths.append(path)
                if len(original) != len(lut) or sum(p.stat().st_size for p in paths) > ref["budget"]:
                    raise ValueError("invalid grouping or budget")
                key = f"{cell['kib']}/{tag}/{seed}"
                yield key, (paths, route, lut, row["subblocks"])


def measure(tmp, path, key, cfg, names, ids, level, block, i, raw):
    paths, route, lut, expected = cfg
    indices = np.array([lut[route(s)] for s in names], dtype=np.int16)[ids]
    assign = tmp / key.replace("/", "-")
    assign.write_bytes(np.array([f"{j}\n".encode() for j in range(len(paths))] + [b"-1\n"])[indices]
                       .tobytes().replace(b"\0", b""))
    r = zbench(path, assign, paths, level)
    if (not r["roundtrip"] or r["n_records"] != len(ids) or r["n_frames"] != len(ids) or r["raw_bytes"] != raw
            or r["zstd_version"] != "1.5.7" or (block == "validation" and expected[i] != r["compressed_bytes"])):
        raise ValueError(f"{key} sub-block {i} coverage or validation mismatch")
    return key, r["compressed_bytes"]


def run(block, corpus, out, meta, stamp, workers):
    final = out / "record.json"
    if final.exists():
        rec = json.loads(final.read_bytes())
        if not all(rec[k] == v for k, v in stamp.items()) or rec["run_id"] != out.name:
            raise ValueError("different existing measurement")
        return rec
    split = load(corpus)
    b = split[block]
    proto = load_protocol()
    configs = dict(configurations(json.loads(PLAN.read_bytes())["cells"][corpus], split.records_sha256))
    records = islice(iter_records(corpus_dir(corpus)), b.start, b.end)
    sources = islice(iter_meta(corpus_dir(corpus)), b.start, b.end)
    parts = []
    with TemporaryDirectory(dir=out) as td, ThreadPoolExecutor(workers) as pool:
        tmp = Path(td)
        path = tmp / "records"
        for i, (start, end) in enumerate(b.subblocks()):
            checkpoint = out / f"part-{i:02}.json"
            n = end - start
            names = {}
            ids = np.fromiter((names.setdefault(s, len(names)) for _, s in islice(sources, n)), dtype=np.int32, count=n)
            data = b"\n".join(islice(records, n)) + b"\n"
            if data.count(b"\n") != n:
                raise ValueError("truncated input")
            raw = len(data) - n
            if checkpoint.exists():
                part = json.loads(checkpoint.read_bytes())
                if (part["stamp"] != stamp or (start, end) != (part["start"], part["end"])
                        or part["raw_bytes"] != raw or set(part["scores"]) != set(configs)):
                    raise ValueError("incompatible checkpoint")
            else:
                path.write_bytes(data)
                jobs = [pool.submit(measure, tmp, path, key, cfg, names, ids, proto["compression_level"],
                                    block, i, raw) for key, cfg in configs.items()]
                part = dict(stamp=stamp, start=start, end=end, raw_bytes=raw, scores=dict(j.result() for j in jobs))
                save(checkpoint, part)
            parts.append(part)
            print(block, corpus, i+1, flush=True)
    total = next(x["record_bytes"] for x in split.raw["blocks"] if x["name"] == block)
    if sum(p["raw_bytes"] for p in parts) != total or len(parts) != 20:
        raise ValueError("coverage mismatch")
    rec = dict(**stamp, run_id=out.name, dataset=corpus, records_sha256=split.records_sha256, seeds=list(SEEDS),
               data_scored=dict(block=block, start=b.start, end=b.end, subblock_starts=b.subblock_starts),
               validation_match=block == "validation", roundtrip=True, provenance=meta, hardware=hardware(),
               protocol_version=proto["protocol_version"], compression_level=proto["compression_level"],
               frame=proto["frame"], zstd_version="1.5.7", subblocks=[p["scores"] for p in parts], raw_bytes=total)
    save(final, rec)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("freeze", "validation", "reserve"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.block == "freeze":
        plan = build()
        for corpus, cells in plan["cells"].items():
            if len(dict(configurations(cells, load(corpus).records_sha256))) != 60:
                raise ValueError("incomplete grid")
        if PLAN.exists() and json.loads(PLAN.read_bytes()) != plan:
            raise ValueError("a different plan already exists")
        save(PLAN, plan)
        return
    stamp = preflight(args.block)
    meta = provenance("paper/score_allocation.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise ValueError("commit code first")
    for corpus in CORPORA:
        out = folder(args.block, corpus)
        out.mkdir(exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rec = run(args.block, corpus, out, meta, stamp, args.workers)
            summary = [f"# {out.name}", "", f"Supplement to {FROZEN}. Freeze {stamp['frozen_commit']}.",
                       "All frames round-tripped. Each row gives one arm at its nominal size.", "",
                       "| KiB / variant / seed | Frame bytes |", "|---|---:|"]
            for key in rec["subblocks"][0]:
                summary.append(f"| {key} | {sum(p[key] for p in rec['subblocks'])} |")
            (out / "summary.md").write_text("\n".join(summary)+"\n")
            for path in out.glob("part-*.json"):
                path.unlink()


if __name__ == "__main__":
    main()
