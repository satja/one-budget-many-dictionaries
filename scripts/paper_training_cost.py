#!/usr/bin/env python3
"""Measure the serial AIT 128 KiB training workflow for Y1-R5, one arm per process."""
import argparse
import json
import resource
import runpy
import sys
import time
from unittest.mock import patch

from dtesrc import bench
from dtesrc.paths import REPO_ROOT, RESULTS
from dtesrc.provenance import provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("method", "single"))
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    corpus = "ait-russellmitchell"
    run_id = f"{args.prefix}-{corpus}-{args.arm}"
    if args.arm == "method":
        script = "greedy_split.py"
        flags = ["--budgets", "131072", "--pick", "--min-gain", "1", "--jobs", "1"]
    else:
        script = "run_baseline.py"
        flags = ["--sizes", "131072", "--methods", "fastcover-tuned"]
    script_path = REPO_ROOT / "scripts" / script
    original_train = bench.train
    calls = 0
    trainer_wall = 0.0

    def timed_train(*args, **kwargs):
        nonlocal calls, trainer_wall
        calls += 1
        start = time.perf_counter()
        try:
            return original_train(*args, **kwargs)
        finally:
            trainer_wall += time.perf_counter() - start

    argv = [str(script_path), corpus, "--seed", "1", "--run-id", run_id, *flags]
    with patch.object(sys, "argv", argv), patch.object(bench, "train", timed_train):
        runpy.run_path(str(script_path), run_name="__main__")
    # Linux ru_maxrss for children is the largest individual child's high-water mark.
    peak = max(resource.getrusage(kind).ru_maxrss for kind in
               (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    source = json.loads((RESULTS / run_id / "record.json").read_text())
    out = RESULTS / (run_id + "-profile")
    out.mkdir()
    record = {"run_id": out.name, "source_run": run_id, "command": argv[1:],
              "script_measured": script, "dataset": source["dataset"], "seed": 1,
              "budget": 131072, "arm": args.arm, "trainer_calls": calls,
              "trainer_wall_seconds": trainer_wall, "workflow_seconds": source["wall_seconds"],
              "max_individual_process_rss_kib": peak,
              "provenance": provenance("scripts/paper_training_cost.py")}
    (out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "summary.md").write_text(
        f"# {out.name}\n\n{calls} trainer calls took {trainer_wall:.1f} s in total. "
        f"The workflow including validation took {source['wall_seconds']:.1f} s. "
        f"Largest individual process peak RSS was {peak / 1024:.1f} MiB.\n")


if __name__ == "__main__":
    main()
