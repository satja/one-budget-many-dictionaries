"""Replay seed-1 trainer invocations serially, timing only the dtrain processes."""
import argparse
import json
import os
import resource
import time
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dtesrc.bench import load_protocol, train, write_samples
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.harness import Routing
from dtesrc.paths import RESULTS
from dtesrc.provenance import file_sha256, hardware, provenance
from dtesrc.splits import load
from freeze_paper import CORPORA, archive
from freeze_revision import FREEZE
from greedy_split import uniform_positions
from paper_score import load_config, save


def replay(corpus, tmp):
    proto = load_protocol()
    m, sc = (load(corpus)[k] for k in ("mining", "scoring"))
    half = sc.start + sc.n_records // 2
    records = list(islice(iter_records(corpus_dir(corpus)), half))
    lens = np.fromiter(map(len, records), dtype=np.int64)
    sources = {}
    codes = np.fromiter((sources.setdefault(s, len(sources))
                         for _, s in islice(iter_meta(corpus_dir(corpus)), half)), dtype=np.int32)
    cells = [c for c in json.loads(FREEZE.read_bytes())["cells"] if c["corpus"] == corpus]
    tree, _ = archive(cells[0]["roles"]["method"][0]["run"])
    units = Routing(tree).units(list(sources))[codes]
    samples, target = tmp / "sample", tmp / "tmp.dict"
    calls = []

    def sample(pos, count, seed):
        return pos[uniform_positions(lens[pos], count, seed)]

    def invoke(phase, size, trials, positions, expected=None):
        stats = write_samples((records[p] for p in positions), samples)
        if expected and stats != expected:
            raise ValueError(f"{phase}: {stats} != {expected}")
        for params, failure in trials:
            start = time.perf_counter()
            try:
                train("fastcover", size, 32768, 3, samples, target, params)
                failed = False
            except RuntimeError as err:
                if not failure or "Src size is incorrect" not in str(err):
                    raise
                failed = True
            seconds = time.perf_counter() - start
            if failed != failure:
                raise ValueError("unexpected trainer outcome")
            calls.append(dict(phase=phase, size=size, seconds=seconds, failed=failed))

    for g in tree["groups"]:
        pos = m.start + np.flatnonzero(np.isin(units[m.start:m.end], g["members"]))
        for key, attempts in g["select"].items():
            size = int(key)
            trials = [(dict(k=t["k"], d=6, f=20, accel=1), "error" in t) for t in attempts]
            invoke("curve", size, trials, sample(pos, 100*size, 1))
    print(corpus, "curves", len(calls), flush=True)
    results = []
    for c in cells:
        kib = c["kib"]
        for role in ("method", "strongest", "single"):
            ref = c["roles"][role][0]
            rec, _ = archive(ref["run"])
            row = rec["results"][ref["row"]]
            _, route = load_config(ref)
            ids = np.array([route(s) for s in sources])[codes]
            phase = f"{role}/{kib}"
            if role == "strongest":
                src = row["source"]
                old = archive(src["run"])[0]["results"][src["row"]]
                groups = old.get("groups", [old])
            else:
                groups = row["groups"]
            for i, g in enumerate(groups):
                size = g["dict_size"]
                if not size:
                    continue
                pos = m.start + np.flatnonzero(ids[m.start:m.end] == i)
                recent = sc.start + np.flatnonzero(ids[sc.start:half] == i)
                target_size = 100 * size
                initial = sample(pos, target_size, 1)
                if role == "strongest" and row["comparator"] == "fastcover-tuned/recent":
                    n = 1 + np.searchsorted(np.cumsum(lens[pos[::-1]]), target_size)
                    initial = pos[-n:]
                default = role == "strongest" and row["comparator"].startswith("default/")
                trials = [(proto["fastcover_default"] if default else t["params"], "error" in t)
                          for t in g["tuning"]]
                check = (g["train_records"], g["train_bytes"]) if "train_records" in g else None
                invoke(phase, size, trials, initial, check)
                if role == "single" or "params" not in g:
                    continue
                failures = ({t["tag"] for t in row["groups"][i]["pick"]["attempts"] if "error" in t}
                            if role == "strongest" else set())
                for offset in (0, 100, 200):
                    for mode in ("mining", "recent"):
                        if role == "method" and offset == 0 and mode == "mining":
                            continue
                        tag = f"{mode}+{offset}"
                        sd = 1 + offset
                        chosen = (sample(pos, target_size, sd) if mode == "mining" else
                                  np.concatenate((sample(pos, target_size//2, sd),
                                                  sample(recent, target_size//2, sd))))
                        fail = (tag in failures if role == "strongest" else tag not in g["pick"]["judge_bytes"])
                        invoke(phase, size, [(g["params"], fail)], chosen)
            applicable = [t for t in calls if t["phase"] == phase or
                          (role == "method" and t["phase"] == "curve" and t["size"] <= kib*1024)]
            results.append(dict(kib=kib, role=role, calls=len(applicable),
                                seconds=sum(t["seconds"] for t in applicable)))
            print(corpus, results[-1], flush=True)
    return results, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=CORPORA)
    corpus = parser.parse_args().corpus
    out = RESULTS / f"revision-trainer-{corpus}-s1"
    if (out / "summary.md").exists():
        return
    out.mkdir(exist_ok=True)
    meta = provenance("paper/profile_revision.py")
    if meta["git_commit"] == "unknown" or meta["git_commit"].endswith("-dirty"):
        raise ValueError("uncommitted code")
    start = os.getloadavg()
    with TemporaryDirectory(dir=out) as td:
        results, calls = replay(corpus, Path(td))
    record = dict(run_id=out.name, dataset=corpus, records_sha256=load(corpus).records_sha256,
                  freeze_sha256=file_sha256(FREEZE), seed=1, hardware=hardware(), provenance=meta,
                  load_average=dict(start=start, end=os.getloadavg()), results=results, trials=calls,
                  trainer_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    save(out / "record.json", record)
    lines = [f"# {out.name}", "", "Serial trainer replay, seed 1. Each tree budget includes its curve prefix.",
             "", "| KiB | arm | calls | trainer seconds |", "|---|---|---:|---:|"]
    for r in results:
        lines.append(f"| {r['kib']} | {r['role']} | {r['calls']} | {r['seconds']:.3f} |")
    (out / "summary.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
