#!/usr/bin/env python3
"""Select the Y1-R5 comparators from validation and pin their archived runs."""
import json
from functools import lru_cache

from dtesrc.paths import CONFIGS, RESULTS
from dtesrc.provenance import file_sha256
from dtesrc.splits import load

CORPORA = ("ait-russellmitchell", "loghub-bgl", "mix-loghub", "otel-demo-logs",
           "rcaeval-re2-tt-logs", "rcaeval-re3-logs", "rcaeval-re3-tt-logs")
BUDGETS = (32, 64, 128, 256, 512)
SEEDS = (1, 2, 3)
PLAN = CONFIGS / "y1r5-freeze.json"


@lru_cache(maxsize=32)
def archive(run):
    p = RESULTS / run / "record.json"
    return json.loads(p.read_bytes()), file_sha256(p)


def row_ref(run, i, size):
    rec, digest = archive(run)
    row = rec["results"][i]
    value = row.get("eval", row)["compressed_bytes"]
    return dict(run=run, row=i, record_sha256=digest, validation_bytes=value, budget=size)


def collect(corpus, kib, seed):
    size = kib * 1024
    pre = "2026-11-26-curve" if corpus in ("ait-russellmitchell", "rcaeval-re3-tt-logs") else "2026-11-30-curve"
    candidates = {}
    for prefix, trainer in [(pre, "tuned"), ("2026-12-01-default", "default")]:
        run = f"{prefix}-{corpus}-{kib}k-s{seed}"
        rec, _ = archive(run)
        assert not rec.get("exclude_heldout") and rec.get("trainer", "tuned") == trainer
        for i, row in enumerate(rec["results"]):
            if row["training"] == "mining" and row["budget"] in ("total", "equal"):
                candidates[trainer + "/" + row["label"]] = row_ref(run, i, size)
    head = ("2026-11-24" if corpus == "loghub-bgl" else "2026-11-25") + "-headroom-" + corpus
    for algo, sel, step in [("cover-tuned", "uniform", "volume-100x"),
                             ("fastcover-tuned", "recent", "window-recent")]:
        run = (head + "-" + step if seed == 1 and kib == 32 else
               f"2026-12-03-y1r5-{corpus}-{algo}-{sel}-s{seed}")
        rec, _ = archive(run)
        assert rec["kind"] == "baseline" and rec["training_samples"][str(size)]["selection"] == sel
        assert rec["training_samples"][str(size)]["target_bytes"] == 100 * size
        i, = [i for i, r in enumerate(rec["results"]) if r["dict_size"] == size and r["method"] == algo]
        candidates[algo + "/" + sel] = row_ref(run, i, size)
    run = head + "-budget" + ("" if seed == 1 else f"-s{seed}")
    rec, _ = archive(run)
    i, = [i for i, r in enumerate(rec["results"]) if r["method"] == "none"]
    candidates["none"] = row_ref(run, i, size)
    prefix = "2026-12-01-v3g" if corpus in ("loghub-bgl", "rcaeval-re3-tt-logs") else "2026-11-30-v3"
    run = f"{prefix}-{corpus}-s{seed}"
    rec, _ = archive(run)
    i, = [i for i, r in enumerate(rec["results"]) if r["budget"] == size]
    row = rec["results"][i]
    if rec["settings"].get("min_gain_pct", 0) != 1 and row["n_groups"] > 1:
        root, = [g for g in rec["groups"] if len(g["members"]) == len(rec["units"])]
        root_cost = min(cost for b, cost in root["cost"].items() if int(b) <= size)
        if 100 * (root_cost - row["estimated_cost"]) < root_cost:
            raise ValueError(f"{run}: archived unguarded choice differs from the frozen 1% guard")
    method = row_ref(run, i, size)
    return method, candidates


def main():
    plan = {"paper": "Y1-R5", "split": "v1", "method": "v3 with 1% guard",
            "selection": "minimum sum of validation frame bytes over seeds 1–3; lexical tie break",
            "bootstrap": {"seed": 20261201, "resamples": 10000, "confidence": 0.95},
            "cells": []}
    for corpus in CORPORA:
        split = load(corpus)
        for kib in BUDGETS:
            methods, pools = zip(*(collect(corpus, kib, seed) for seed in SEEDS))
            if not all(p.keys() == pools[0].keys() for p in pools):
                raise ValueError(f"{corpus} {kib}: candidate sets differ across seeds")
            for seed, method, pool in zip(SEEDS, methods, pools):
                for ref in [method, *pool.values()]:
                    r, _ = archive(ref["run"])
                    if (r["dataset"]["corpus_id"] != corpus or r["dataset"]["records_sha256"] != split.records_sha256
                        or r["data_scored"]["block"] != "validation" or r["data_scored"]["start"] != split["validation"].start
                        or r["data_scored"]["end"] != split["validation"].end or r["compression_level"] != 3
                        or r.get("seed", r.get("seeds", {}).get("training_sample")) != seed):
                        raise ValueError(ref["run"])
            totals = {key: sum(pool[key]["validation_bytes"] for pool in pools) for key in pools[0]}
            single = "tuned/mining-source1-total"
            builtin = min((k for k in totals if "/mining-" not in k or k.endswith("/mining-source1-total")),
                          key=lambda k: (totals[k], k))
            winner = min(totals, key=lambda k: (totals[k], k))
            roles = {"method": methods, **{k: [pool[key] for pool in pools] for k, key in
                     [("strongest", winner), ("builtin", builtin), ("single", single)]}}
            plan["cells"].append(dict(corpus=corpus, kib=kib, validation_totals=totals, strongest=winner,
                                      builtin=builtin, roles=roles))
    encoded = json.dumps(plan, indent=1) + "\n"
    if PLAN.exists() and PLAN.read_text() != encoded:
        raise SystemExit("a different freeze already exists")
    PLAN.write_text(encoded)


if __name__ == "__main__":
    main()
