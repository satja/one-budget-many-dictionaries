"""Validation-only independent codecs, sampled by mining bytes at a common model budget."""
import json
import math
import subprocess
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from dtesrc.corpus import corpus_dir, iter_records
from dtesrc.paths import REPO_ROOT, RESULTS
from dtesrc.provenance import file_sha256, provenance
from dtesrc.splits import load, sample_indices
from freeze_paper import CORPORA
from paper_score import save

BUDGET = 128 * 1024
TARGET = 100 * BUDGET
REVISIONS = {"onpair": "f8ecc64fa7786cfa6fc46d46564135ee99a8ba49",
             "fsst": "e638d4cf8c26129d73c242a4127b42b975de5b63"}


def sample(corpus, split, target, train, valid):
    m, v = split["mining"], split["validation"]
    raw = {b["name"]: b["record_bytes"] for b in split.raw["blocks"]}
    count = min(m.n_records, math.ceil(target * m.n_records / raw["mining"]))
    chosen = set(sample_indices(m.n_records, count, 1))
    with train.open("wb") as samples, valid.open("wb") as validation:
        for i, record in enumerate(islice(iter_records(corpus_dir(corpus)), v.end)):
            if i - m.start in chosen:
                samples.write(record + b"\n")
            if i >= v.start:
                validation.write(record + b"\n")
    if valid.stat().st_size != raw["validation"] + v.n_records:
        raise ValueError("invalid validation coverage")
    return dict(seed=1, target_bytes=target, training_records=count, training_bytes=train.stat().st_size-count,
                sample_sha256=file_sha256(train), records_sha256=split.records_sha256,
                n_records=v.n_records, raw_bytes=raw["validation"],
                data_scored=dict(block="validation", start=v.start, end=v.end))


def run(corpus, tmp, meta, out):
    train, valid = tmp / "train", tmp / "validation"
    stats = sample(corpus, load(corpus), TARGET, train, valid)
    rows = []
    for codec, revision in REVISIONS.items():
        binary = REPO_ROOT / "build/bin" / f"measure-{codec}"
        args = [binary, train, valid] if codec == "onpair" else [binary, "fsst", train, valid]
        fields = subprocess.check_output(args, text=True).split()
        model, payload, raw, count, *index = map(int, fields[1:])
        if (fields[0] != "RESULT" or not 0 < model or not 0 < payload or raw != stats["raw_bytes"]
                or count != stats["n_records"] or len(index) != (codec == "onpair")):
            raise ValueError("invalid codec output")
        rows.append(dict(codec=codec, revision=revision, binary_sha256=file_sha256(binary), model_bytes=model,
                         compressed_bytes=payload, roundtrip=True, fits=model <= BUDGET,
                         boundary_index_bytes=index[0] if index else None))
    rec = dict(**stats, dataset=corpus, run_id=out.name, provenance=meta, budget=BUDGET,
               onpair_bits=12, onpair_sample_fraction=1.0, results=rows)
    save(out / "record.json", rec)
    lines = [f"# {out.name}", "", f"Validation, seed 1. Both codecs received {stats['training_records']:,} "
             f"mining records ({stats['training_bytes']:,} bytes). All {count:,} records decoded exactly.",
             "", "| Codec | Model bytes | Payload bytes | Raw / payload | Fits 128 KiB |", "|---|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f"| {row['codec']} | {row['model_bytes']} | {row['compressed_bytes']} | "
                     f"{raw/row['compressed_bytes']:.3f} | {row['fits']} |")
    (out / "summary.md").write_text("\n".join(lines)+"\n")
    print(corpus, lines[-2:], flush=True)


if __name__ == "__main__":
    meta = provenance("paper/codecs/volume.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise SystemExit("commit code first")
    for corpus in sorted(CORPORA, key=lambda x: x != "loghub-bgl"):
        out = RESULTS / f"revision-volume-{corpus}-s1"
        if (out / "summary.md").exists():
            continue
        out.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=out) as td:
            run(corpus, Path(td), meta, out)
