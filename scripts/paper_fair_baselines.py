#!/usr/bin/env python3
"""Apply the learned method's six-sample selector to fixed baseline layouts on validation."""
import argparse
import fcntl
import json
import subprocess
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from dtesrc.bench import compressor, load_protocol, train, write_samples
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.paths import RESULTS
from dtesrc.provenance import file_sha256, git_commit, hardware, provenance
from dtesrc.routing import Grouping
from dtesrc.splits import load
from freeze_paper import CORPORA, PLAN, SEEDS, archive, collect
from greedy_split import DEDIT, PICK_SEED_OFFSETS, uniform_positions


def select_dictionary(records, lens, train_pos, recent_pos, judge_pos, size, params, algo,
                      seed, did, proto, tmp):
    target = proto["training_sample"]["target_bytes_per_dict_byte"] * size
    level = proto["compression_level"]
    def sample(pos, count, sd):
        return pos[uniform_positions(lens[pos], count, sd)]

    judge = [records[i] for i in judge_pos]
    def judge_bytes(data):
        enc, _ = compressor(proto, data)
        return sum(len(enc.compress(r)) for r in judge)

    best = None
    attempts = []
    for offset in PICK_SEED_OFFSETS:
        for mode in ("mining", "recent"):
            sd = seed + offset
            if mode == "mining":
                pos = sample(train_pos, target, sd)
            else:
                pos = np.concatenate((sample(train_pos, target // 2, sd),
                                      sample(recent_pos, target - target // 2, sd)))
            samples, path = tmp / "samples", tmp / "candidate.dict"
            write_samples((records[i] for i in pos), samples)
            tag = f"{mode}+{offset}"
            try:
                rep = train(algo, size, did, level, samples, path, params)
            except RuntimeError as err:
                attempts.append(dict(tag=tag, error=str(err)))
                continue
            data = path.read_bytes()
            cost = judge_bytes(data)
            attempts.append(dict(tag=tag, judge_bytes=cost, trainer_seconds=rep["wall_seconds"]))
            if best is None or cost < best[0]:
                best = (cost, tag, data)
                samples.replace(tmp / "chosen-samples")
    if best is None:
        raise RuntimeError(f"all six retraining attempts failed: {attempts}")
    cost, tag, data = best
    path.write_bytes(data)
    content, finalized = tmp / "content", tmp / "refinal.dict"
    subprocess.run([DEDIT, "content", path, content], capture_output=True, check=True)
    subprocess.run([DEDIT, "finalize", "--size", str(size), "--dict-id", str(did),
                    "--level", str(level), content, tmp / "chosen-samples", finalized],
                   capture_output=True, check=True)
    refinal = finalized.read_bytes()
    after = judge_bytes(refinal)
    return (refinal if after < cost else data), dict(attempts=attempts, chosen=tag,
            judge_records=len(judge), refinalized=after < cost, refinal_judge_bytes=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=CORPORA)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--pool", choices=("finalists", "all"), default="all")
    args = parser.parse_args()
    commit = git_commit()
    if commit == "unknown" or commit.endswith("-dirty"):
        raise SystemExit("commit the experiment code before measuring")
    cells = [x for x in json.loads(PLAN.read_bytes())["cells"] if x["corpus"] == args.corpus]
    out = RESULTS / f"revision-fair-{args.pool}-{args.corpus}-s{args.seed}"
    out.mkdir(exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "summary.md").exists():
        return
    stamp = dict(commit=commit, plan=file_sha256(PLAN), seed=args.seed, corpus=args.corpus)
    checkpoint = out / "partial.json"
    rows = []
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        if saved["stamp"] != stamp:
            raise ValueError(f"{out}: checkpoint belongs to a different experiment")
        rows = saved["rows"]
    done = {(r["kib"], r["comparator"]) for r in rows}
    proto = load_protocol()
    split = load(args.corpus)
    m, sc, v = (split[b] for b in ("mining", "scoring", "validation"))
    cdir = corpus_dir(args.corpus)
    records = list(islice(iter_records(cdir), v.end))
    lens = np.fromiter(map(len, records), dtype=np.int64, count=v.end)
    names = {}
    codes = np.fromiter((names.setdefault(s, len(names)) for _, s in islice(iter_meta(cdir), v.end)),
                        dtype=np.int32, count=v.end)
    totals = np.bincount(codes[m.start:m.end], weights=lens[m.start:m.end], minlength=len(names))
    mining = Counter({s: int(totals[i]) for s, i in names.items() if totals[i]})
    half = sc.start + sc.n_records // 2
    judge = half + uniform_positions(lens[half:sc.end], proto["tuning"]["score_max_bytes"], args.seed)

    with TemporaryDirectory(dir=out) as td:
        tmp = Path(td)
        for cell in sorted(cells, key=lambda x: x["kib"] != 128):
            _, candidates = collect(args.corpus, cell["kib"], args.seed)
            choices = (set(candidates) if args.pool == "all" else
                       {cell["strongest"], cell["builtin"], "tuned/mining-source1-total"})
            priority = [cell["strongest"], "tuned/mining-source1-total", cell["builtin"]]
            for name in dict.fromkeys(priority + sorted(choices)):
                if name == "none" or (cell["kib"], name) in done:
                    continue
                ref = candidates[name]
                src, digest = archive(ref["run"])
                pinned = next((r for role in cell["roles"].values() for r in role
                               if r["run"] == ref["run"]), None)
                if (pinned and pinned["record_sha256"] != digest) or (
                        src["data_scored"]["block"] != "validation"
                        or src["dataset"]["records_sha256"] != split.records_sha256
                        or src["compression_level"] != proto["compression_level"]
                        or name not in cell["validation_totals"]):

                    raise ValueError(ref["run"])
                row = src["results"][ref["row"]]
                grouping = Grouping(row.get("grouping", "source:1"), mining)
                gids = np.array([grouping.of(s) for s in names])[codes]
                groups = row.get("groups", [row])
                if len(groups) != len(grouping):
                    raise ValueError("group count differs from archive")
                begin = perf_counter()
                checked = 0
                subblocks = np.zeros(len(v.subblock_starts), dtype=np.int64)
                entries = []
                for i, g in enumerate(groups):
                    if "group" in g and g["group"] != grouping.names[i]:
                        raise ValueError("routes differ from archive")
                    data = None
                    entry = dict(group=grouping.names[i], dict_size=g["dict_size"])
                    if "params" in g:
                        algo = "cover" if name.startswith("cover-") else "fastcover"
                        data, pick = select_dictionary(records, lens,
                            m.start + np.flatnonzero(gids[m.start:m.end] == i),
                            sc.start + np.flatnonzero(gids[sc.start:half] == i), judge[gids[judge] == i],
                            g["dict_size"], g["params"], algo, args.seed, 32768+i, proto, tmp)
                        entry["pick"] = pick
                        if data:
                            path = out / "dicts" / str(cell["kib"]) / name / f"g{i}.dict"
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(data)
                            entry["dictionary"] = dict(path=str(path.relative_to(RESULTS)),
                                                       bytes=len(data), sha256=file_sha256(path))
                    enc, dec = compressor(proto, data)
                    for j, (lo, hi) in enumerate(v.subblocks()):
                        for idx in lo + np.flatnonzero(gids[lo:hi] == i):
                            record = records[idx]
                            frame = enc.compress(record)
                            if dec.decompress(frame) != record:
                                raise ValueError("round trip failed")
                            checked += 1
                            subblocks[j] += len(frame)
                    entries.append(entry)
                if checked != v.n_records:
                    raise ValueError("incomplete validation coverage")
                if sum(e.get("dictionary", {}).get("bytes", 0) for e in entries) > cell["kib"] * 1024:
                    raise ValueError("dictionary budget exceeded")
                rows.append(dict(kib=cell["kib"], comparator=name, grouping=grouping.spec, source=ref,
                    original_bytes=ref["validation_bytes"], compressed_bytes=int(subblocks.sum()),
                    subblocks=subblocks.tolist(), groups=entries, workflow_seconds=perf_counter()-begin))
                pending = tmp / "next.json"
                pending.write_text(json.dumps(dict(stamp=stamp, rows=rows)))
                pending.replace(checkpoint)
                print(args.corpus, args.seed, cell["kib"], name, rows[-1]["compressed_bytes"], flush=True)
    result = dict(run_id=out.name, dataset=args.corpus, records_sha256=split.records_sha256,
                  seed=args.seed, pool=args.pool, data_scored=dict(block="validation", start=v.start,
                  end=v.end, subblock_starts=v.subblock_starts), source_plan_sha256=file_sha256(PLAN),
                  hardware=hardware(), compression_level=proto["compression_level"], frame=proto["frame"],
                  protocol_version=proto["protocol_version"], roundtrip=True, results=rows,
                  provenance=provenance("scripts/paper_fair_baselines.py"))
    (out / "record.json").write_text(json.dumps(result, indent=1) + "\n")
    checkpoint.unlink(missing_ok=True)
    lines = ["| KiB | baseline | original bytes | six candidates |", "|---|---|---:|---:|"]
    lines.extend(f"| {r['kib']} | {r['comparator']} | {r['original_bytes']} | {r['compressed_bytes']} |"
                 for r in rows)
    (out / "summary.md").write_text(f"# {out.name}\n\nValidation, commit {commit}.\n\n" + "\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
