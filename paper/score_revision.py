"""Rehearse the full frozen grid and replay it once on the authorized reserve block."""
import argparse
import csv
import fcntl
import json
from functools import lru_cache
from itertools import islice

from dtesrc.bench import compressor, load_protocol
from dtesrc.corpus import corpus_dir, iter_meta, iter_records
from dtesrc.paths import REPO_ROOT, RESULTS
from dtesrc.provenance import CODE_PATHS, file_sha256, git_commit, hardware, provenance
from dtesrc.splits import SPLITS, load
from freeze_paper import CORPORA, SEEDS
from freeze_revision import FREEZE
from paper_score import git, load_config, measure, save

PATH = str(FREEZE.relative_to(REPO_ROOT))
PINNED = (*CODE_PATHS, "splits/v1", PATH, "paper/score_revision.py", "paper/freeze_revision.py",
          "paper/matched_report.py", "paper/validation_report.py")


def folder(block, corpus):
    return RESULTS / f"revision-{block}-{corpus}"


def preflight(block):
    head = git_commit()
    frozen = git("log", "-1", "--format=%H", "--", PATH)
    if not frozen or head == "unknown" or head.endswith("-dirty") or git("diff", "--name-only", frozen, "--", *PINNED):
        raise ValueError("the scorer, method, plan and split must match the committed freeze")
    stamp = dict(frozen_commit=frozen, freeze_sha256=file_sha256(FREEZE))
    if block == "validation":
        return stamp
    if block != "reserve" or git("diff", "--name-only", "HEAD", "--", "splits/test_blocks.csv"):
        raise ValueError("commit the reserve ledger entry first")
    with (SPLITS / "test_blocks.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["split_version"] == "v1" and r["block"] == block]
    if (row["status"] != "spent" or not row["planned_for"].startswith("Y1-R5 ") or
            not row["spent_date"] or row["method_commit"] != frozen):
        raise ValueError("reserve must be spent for Y1-R5 with the exact rehearsed commit")
    for corpus in CORPORA:
        rec = json.loads((folder("validation", corpus) / "record.json").read_bytes())
        if (rec["dataset"] != corpus or rec["data_scored"]["block"] != "validation" or
                not rec["validation_match"] or any(rec[k] != v for k, v in stamp.items())):
            raise ValueError(f"{corpus}: missing matching validation rehearsal")
    return stamp


def probe_config(tree, proto):
    data, route = tree
    choices = [None] + [d for d in data if d]
    return choices, route, [compressor(proto, d)[0] for d in choices]


def probe_indices(items, sources, config, state):
    """Update per-source prefix counters. None means emit the default route."""
    choices, _, encoders = config
    for record, source in zip(items, sources, strict=True):
        entry = state.setdefault(source, [0, [0] * len(choices)])
        if entry[0] < 8:
            for i, codec in enumerate(encoders):
                entry[1][i] += len(codec.compress(record))
            entry[0] += 1
            yield None
        else:
            yield min(range(len(choices)), key=entry[1].__getitem__)


def holdout_scores(items, sources, arms, proto, state):
    tree, single, probe = arms
    choices, default, _ = probe
    routes = [default(s) if picked is None else len(tree[0]) + picked
              for s, picked in zip(sources, probe_indices(items, sources, probe, state), strict=True)]
    adapted = (tree[0] + choices, routes.__getitem__)
    return {"method": measure(items, sources, tree, proto),
            "single": measure(items, sources, single, proto),
            "method-probe": measure(items, range(len(items)), adapted, proto)}


def run(block, corpus, out, stamp):
    final = out / "record.json"
    if final.exists():
        rec = json.loads(final.read_bytes())
        if any(rec[k] != v for k, v in stamp.items()) or rec["data_scored"]["block"] != block or rec["dataset"] != corpus:
            raise ValueError("incompatible existing score")
        return rec
    plan = json.loads(FREEZE.read_bytes())
    sp = load(corpus, plan["split"])
    b = sp[block]
    proto = load_protocol()
    configs, refs, rows = {}, {}, []
    for c in plan["cells"]:
        if c["corpus"] != corpus:
            continue
        for seed in SEEDS:
            keys = {}
            for role, group in c["roles"].items():
                ref = group[seed-1]
                key = f"{ref['run']}/{ref['row']}"
                if key not in configs:
                    configs[key] = load_config(ref)
                    refs[key] = ref
                keys[role] = key
            rows.append(dict(kib=c["kib"], seed=seed, keys=keys))
    held = plan["holdout"].get(corpus, [])
    arms = []
    for row in held:
        tree = load_config(row["tree"])
        arms.append((tree, load_config(row["single"]), probe_config(tree, proto)))
    states = [{} for _ in arms]
    is_held = lru_cache(maxsize=None)(sp.heldout)
    records = islice(iter_records(corpus_dir(corpus)), b.start, b.end)
    metadata = islice(iter_meta(corpus_dir(corpus)), b.start, b.end)
    parts, subsets = [], []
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
                raise ValueError("incompatible checkpoint")
            states = part["states"]
        else:
            scores = {key: measure(items, sources, cfg, proto) for key, cfg in configs.items()}
            indices = [j for j, s in enumerate(sources) if is_held(s)] if arms else []
            unseen, labels = [items[j] for j in indices], [sources[j] for j in indices]
            subset = [holdout_scores(unseen, labels, cfg, proto, state)
                      for cfg, state in zip(arms, states, strict=True)]
            part = dict(stamp=stamp, start=start, end=end, scores=scores, held=subset, states=states)
            save(checkpoint, part)
        parts.append(part["scores"])
        subsets.append(part["held"])
        print(corpus, block, i+1, flush=True)
    raw = next(x["record_bytes"] for x in sp.raw["blocks"] if x["name"] == block)
    for key, ref in refs.items():
        scores = [p[key] for p in parts]
        if sum(x["raw_bytes"] for x in scores) != raw or sum(x["n_records"] for x in scores) != b.n_records:
            raise ValueError("coverage mismatch")
        if block == "validation" and sum(x["compressed_bytes"] for x in scores) != ref["validation_bytes"]:
            raise ValueError(f"validation mismatch for {key}")
    for i, row in enumerate(held):
        for role, expected in row["validation"].items():
            if block == "validation" and sum(p[i][role]["compressed_bytes"] for p in subsets) != expected:
                raise ValueError(f"holdout validation mismatch for {row['seed']} {role}")
    rec = dict(**stamp, run_id=out.name, dataset=corpus, records_sha256=sp.records_sha256,
               data_scored=dict(block=block, start=b.start, end=b.end, subblock_starts=b.subblock_starts),
               validation_match=block == "validation", protocol_version=proto["protocol_version"],
               compression_level=proto["compression_level"], frame=proto["frame"], roundtrip=True,
               seeds=list(SEEDS), provenance=provenance("paper/score_revision.py"), hardware=hardware(),
               rows=rows, subblocks=parts, holdout=subsets, held_sources=[len(x) for x in states])
    save(final, rec)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("validation", "reserve"))
    parser.add_argument("corpus", choices=CORPORA)
    args = parser.parse_args()
    stamp = preflight(args.block)
    out = folder(args.block, args.corpus)
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rec = run(args.block, args.corpus, out, stamp)
        lines = [f"# {out.name}", "", f"Freeze {stamp['frozen_commit']}. All frames checked.", "",
                 "| KiB | seed | method bytes | selected baseline bytes |", "|---|---|---:|---:|"]
        for row in rec["rows"]:
            totals = [sum(p[row["keys"][role]]["compressed_bytes"] for p in rec["subblocks"])
                      for role in ("method", "strongest")]
            lines.append(f"| {row['kib']} | {row['seed']} | {totals[0]} | {totals[1]} |")
        (out / "summary.md").write_text("\n".join(lines)+"\n")
        for path in out.glob("part-*.json"):
            path.unlink()


if __name__ == "__main__":
    main()
