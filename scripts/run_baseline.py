#!/usr/bin/env python3
"""Run the built-in zstd baselines on one corpus and save an experiment record.

    uv run scripts/run_baseline.py loghub-bgl                      # 32 KiB, validation
    uv run scripts/run_baseline.py loghub-bgl --sizes 16384 32768 65536 --seed 2
    uv run scripts/run_baseline.py ms-seq-logevents --methods none fastcover-default
    uv run scripts/run_baseline.py loghub-bgl --selection recent   # recent-sample variant
    uv run scripts/run_baseline.py loghub-bgl --oracle             # hindsight ceiling (see below)

Methods (PROTOCOL.md):
  none               no dictionary
  fastcover-default  what `zstd --train` does (libzstd's own k search, 25% internal holdout)
  fastcover-tuned    FastCOVER grid, each point scored on the inner scoring portion
  cover-tuned        COVER grid, scored the same way

Training samples come from the mining block (100x the dictionary size by
default); tuning feedback from the scoring block; the reported numbers from
--eval (validation by default). With --oracle, training samples and tuning
feedback come from the evaluated block itself: a hindsight reference for how much
better dictionary content could do, never a baseline. With --train-block scoring,
both come from the scoring block (the data just before validation): a diagnostic
that separates recency from hindsight. Test blocks are refused: they are spent only
through splits/test_blocks.csv. Each run writes results/<run_id>/record.json
and summary.md; final dictionaries go to results/<run_id>/dicts/, tuning
candidates and sample files to the ignored results/<run_id>/artifacts/.

Byte counts only: speed is measured by the compiled harness, not here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import os
import shutil
import time

from dtesrc.bench import DictIds, load_protocol, score, scoring_sample, train, training_sample, write_samples
from dtesrc.corpus import corpus_dir, load_manifest
from dtesrc.paths import RESULTS
from dtesrc.provenance import file_sha256, hardware, provenance
from dtesrc.splits import iter_block, load

METHODS = ("none", "fastcover-default", "fastcover-tuned", "cover-tuned")


def grid(spec: dict) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec[k] for k in keys))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus")
    ap.add_argument("--split", default="v1")
    ap.add_argument("--sizes", type=int, nargs="+", help="dictionary sizes in bytes (default: development size)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--eval", default="validation", help="block to report (scoring or validation)")
    ap.add_argument("--seed", type=int, default=1, help="training-sample seed")
    ap.add_argument("--selection", default=None, choices=("uniform", "oldest", "recent"))
    ap.add_argument("--sample-multiple", type=float, default=None,
                    help="training-sample bytes per dictionary byte (default: protocol, 100)")
    ap.add_argument("--oracle", action="store_true",
                    help="train and tune on the evaluated block (hindsight ceiling, not a baseline)")
    ap.add_argument("--train-block", default="mining", choices=("mining", "scoring"),
                    help="block for training samples; 'scoring' also takes tuning feedback from it (diagnostic)")
    ap.add_argument("--run-id")
    ap.add_argument("--keep-artifacts", action="store_true",
                    help="keep samples and trial dictionaries in the ignored artifacts/ folder")
    args = ap.parse_args()

    proto = load_protocol()
    if args.eval not in proto["evaluation"]["allowed_blocks_without_ledger"]:
        raise SystemExit(f"block {args.eval!r} is not allowed here; test blocks are spent via splits/test_blocks.csv")
    sizes = args.sizes or [proto["development_size"]]
    selection = args.selection or proto["training_sample"]["default_selection"]
    multiple = args.sample_multiple or proto["training_sample"]["target_bytes_per_dict_byte"]
    level = proto["compression_level"]
    tun = proto["tuning"]

    sp = load(args.corpus, args.split)
    block_bytes = {b["name"]: b["record_bytes"] for b in sp.raw["blocks"]}
    ev = sp[args.eval]
    rel_sub = [s - ev.start for s in ev.subblock_starts]

    if args.oracle and args.train_block != "mining":
        raise SystemExit("--oracle and --train-block exclude each other")
    train_block = args.eval if args.oracle else args.train_block
    feedback_block = args.eval if args.oracle else proto["tuning"]["score_block"]
    if args.train_block == "scoring" and args.eval == "scoring":
        raise SystemExit("--train-block scoring needs --eval validation")
    run_id = args.run_id or (f"{dt.date.today().isoformat()}-{'oracle' if args.oracle else 'baseline'}"
                             f"-{args.corpus}-{args.eval}-{selection}-s{args.seed}")
    out = RESULTS / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --run-id")
    art = out / "artifacts"
    (out / "dicts").mkdir(parents=True)
    art.mkdir()
    ids = DictIds(proto)
    t_run = time.perf_counter()
    load_start = os.getloadavg()

    print(f"loading {args.eval} block ({ev.n_records:,} records)...", flush=True)
    eval_records = list(iter_block(args.corpus, ev))
    t0 = time.perf_counter()
    score_set = scoring_sample(args.corpus, sp[feedback_block], block_bytes[feedback_block],
                               tun["score_max_bytes"], args.seed)
    score_load = time.perf_counter() - t0

    results, samples_info = [], {}
    if "none" in args.methods:
        t0 = time.perf_counter()
        ev_score = score(eval_records, proto, None, rel_sub, proto["evaluation"]["roundtrip_check"])
        results.append({"method": "none", "dict_size": 0, "eval": ev_score,
                        "eval_python_seconds": round(time.perf_counter() - t0, 3)})
        print(f"none: {ev_score['compressed_bytes']:,} bytes", flush=True)

    for size in sizes:
        target = int(size * multiple)
        recs = training_sample(args.corpus, sp[train_block], block_bytes[train_block], target, args.seed, selection)
        spath = art / f"samples-{size}.txt"
        n, nbytes = write_samples(recs, spath)
        samples_info[str(size)] = {"block": train_block, "selection": selection, "seed": args.seed,
                                   "target_bytes": target, "n_records": n, "bytes": nbytes,
                                   "sha256": file_sha256(spath)}
        del recs
        for method in args.methods:
            if method == "none":
                continue
            entry: dict = {"method": method, "dict_size": size}
            if method == "fastcover-default":
                did = ids()
                params = {k: v for k, v in proto["fastcover_default"].items() if k != "description"}
                path = art / f"{method}-{size}.dict"
                rep = train("fastcover", size, did, level, spath, path, params)
                entry.update(params=params, trainer=rep, train_seconds=rep["train_seconds"],
                             tuning_seconds=0.0, peak_rss_kb=rep["peak_rss_kb"])
            else:
                algo = method.split("-")[0]
                # the trainers require k <= dictionary size
                pts = [p for p in grid(tun[f"{algo}_grid"]) if p["k"] <= size]
                tried, best = [], None
                for p in pts:
                    did = ids()
                    path = art / f"{method}-{size}-k{p['k']}-d{p['d']}.dict"
                    rep = train(algo, size, did, level, spath, path, p)
                    t0 = time.perf_counter()
                    sc = score(score_set, proto, path.read_bytes())
                    ssec = time.perf_counter() - t0
                    tried.append({"params": p, "dict_id": did, "train_seconds": rep["train_seconds"],
                                  "peak_rss_kb": rep["peak_rss_kb"], "score_bytes": sc["compressed_bytes"],
                                  "score_python_seconds": round(ssec, 3)})
                    if best is None or sc["compressed_bytes"] < best[0]:
                        best = (sc["compressed_bytes"], p, path, rep)
                _, p, path, rep = best
                entry.update(params=p, trainer=rep, tuning=tried,
                             train_seconds=sum(t["train_seconds"] for t in tried),
                             tuning_seconds=sum(t["score_python_seconds"] for t in tried) + score_load,
                             peak_rss_kb=max(t["peak_rss_kb"] for t in tried))
            final = out / "dicts" / f"{method}-{size}.dict"
            shutil.copyfile(path, final)
            d = final.read_bytes()
            t0 = time.perf_counter()
            entry["eval"] = score(eval_records, proto, d, rel_sub, proto["evaluation"]["roundtrip_check"])
            entry["eval_python_seconds"] = round(time.perf_counter() - t0, 3)
            entry["dictionary"] = {"path": final.relative_to(RESULTS).as_posix(), "bytes": len(d),
                                   "dict_id": entry["trainer"]["dict_id"], "sha256": file_sha256(final)}
            results.append(entry)
            print(f"{method} {size}: {entry['eval']['compressed_bytes']:,} bytes "
                  f"(params {entry['params']}, train {entry['train_seconds']:.2f}s)", flush=True)

    man = load_manifest(corpus_dir(args.corpus))
    record = {
        "run_id": run_id, "kind": "oracle" if args.oracle else "baseline" if train_block == "mining" else "diagnostic",
        "dataset": {"corpus_id": args.corpus, "records_sha256": sp.records_sha256,
                    "origin": man["origin"], "split_version": args.split},
        "data_scored": {"block": args.eval, "start": ev.start, "end": ev.end, "n_records": ev.n_records,
                        "subblock_starts": ev.subblock_starts},
        "tuning_feedback": {"block": feedback_block, "n_records": len(score_set),
                            "bytes": sum(map(len, score_set)), "max_bytes": tun["score_max_bytes"]},
        "seeds": {"training_sample": args.seed, "scoring_sample": args.seed},
        "training_samples": samples_info,
        "protocol_version": proto["protocol_version"], "protocol": proto,
        "zstd": {"compressor": "python zstandard (libzstd %s)" % man["provenance"]["environment"]["libzstd"],
                 "trainer_version": next((r["trainer"]["zstd_version"] for r in results if "trainer" in r), None)},
        "frame_settings": proto["frame"], "compression_level": level,
        "finalization": {"level": level, "samples": "the training sample of the same size"},
        "hardware": hardware(),
        "load_average": {"start": [round(x, 2) for x in load_start],
                         "end": [round(x, 2) for x in os.getloadavg()],
                         "note": "1/5/15-minute load; timings are only valid on an otherwise idle machine"},
        "provenance": provenance("scripts/run_baseline.py"),
        "wall_seconds": round(time.perf_counter() - t_run, 1),
        "results": results,
    }
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    if not args.keep_artifacts:
        shutil.rmtree(art, ignore_errors=True)
    write_summary(out, record)
    print((out / "summary.md").read_text())


def write_summary(out, record: dict) -> None:
    rows = record["results"]
    none = next((r for r in rows if r["method"] == "none"), None)
    lines = [f"# {record['run_id']}", "",
             f"Corpus `{record['dataset']['corpus_id']}`, split {record['dataset']['split_version']}, "
             f"scored on `{record['data_scored']['block']}` ({record['data_scored']['n_records']:,} records), "
             f"level {record['compression_level']}, commit `{record['provenance']['git_commit'][:12]}`.", "",
             "| method | dict size | params | compressed bytes | excl. headers | ratio | vs none | train s | tuning s | peak RSS MiB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["eval"]
        vs = f"{100 * (1 - e['compressed_bytes'] / none['eval']['compressed_bytes']):.1f}%" if none and r is not none else ""
        p = r.get("params", {})
        ps = ", ".join(f"{k}={p[k]}" for k in ("k", "d") if k in p) if r["method"] != "fastcover-default" \
            else f"k={r['trainer']['k']}, d={r['trainer']['d']}"
        lines.append(f"| {r['method']} | {r['dict_size'] or '-'} | {ps} | {e['compressed_bytes']:,} | "
                     f"{e['compressed_bytes_excl_header']:,} | {e['ratio']:.3f} | {vs} | "
                     f"{r.get('train_seconds', 0):.2f} | {r.get('tuning_seconds', 0):.2f} | "
                     f"{r.get('peak_rss_kb', 0) / 1024:.1f} |")
    lines += ["", "Train s: summed single-threaded dictionary-builder time (all grid points for tuned methods). "
              "Tuning s: Python time to score grid points on the scoring portion (not a speed measurement). "
              "Peak RSS: trainer process, including its copy of the samples."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
