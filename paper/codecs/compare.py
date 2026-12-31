"""One fixed operating point for the independent record codecs, validation only."""
import json
import random
import subprocess
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from dtesrc.corpus import corpus_dir, iter_records
from dtesrc.paths import REPO_ROOT, RESULTS
from dtesrc.provenance import file_sha256, provenance
from dtesrc.splits import load
from freeze_paper import CORPORA

REVISIONS = {"fsst": "e638d4cf8c26129d73c242a4127b42b975de5b63",
             "pbc": "bac1f86d29624cb585bb4475235d22a28e60ffea"}


def compare(corpus, tmp):
    split = load(corpus)
    m, v = split["mining"], split["validation"]
    selected = set(random.Random(1).sample(range(m.start, m.end), 256))
    samples, target = tmp / "train", tmp / "validation"
    raw = 0
    with samples.open("wb") as train, target.open("wb") as valid:
        for i, record in enumerate(islice(iter_records(corpus_dir(corpus)), v.end)):
            if i in selected:
                train.write(record + b"\n")
            if i >= v.start:
                valid.write(record + b"\n")
                raw += len(record)
    if raw != next(b["record_bytes"] for b in split.raw["blocks"] if b["name"] == "validation"):
        raise ValueError("truncated input")
    rows = []
    for mode in ("fsst", "pbc", "pbc-fsst"):
        binary = REPO_ROOT / "build/bin" / ("measure-" + mode.split("-")[0])
        row = dict(codec=mode, binary_sha256=file_sha256(binary))
        try:
            run = subprocess.run([binary, mode, samples, target], capture_output=True, timeout=600)
            if run.returncode:
                row.update(error=f"exit {run.returncode}", roundtrip=False)
            else:
                result, = [line for line in run.stdout.splitlines() if line.startswith(b"RESULT ")]
                model, payload, check, n = map(int, result.split()[1:])
                if check != raw or n != v.n_records or not model or not payload:
                    raise ValueError("codec coverage mismatch")
                row.update(model_bytes=model, compressed_bytes=payload, roundtrip=True,
                           fits=model <= 128*1024)
        except subprocess.TimeoutExpired:
            row.update(error="600 s timeout", roundtrip=False)
        print(corpus, mode, row, flush=True)
        rows.append(row)
    return dict(dataset=corpus, records_sha256=split.records_sha256, seed=1, n_records=v.n_records,
                training_records=len(selected), sample_sha256=file_sha256(samples), raw_bytes=raw,
                data_scored=dict(block="validation", start=v.start, end=v.end), results=rows,
                revisions=REVISIONS, pbc_patterns=50, budget=128*1024)


if __name__ == "__main__":
    meta = provenance("paper/codecs/compare.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise SystemExit("commit code first")
    for corpus in CORPORA:
        out = RESULTS / f"revision-codecs-{corpus}-s1"
        if (out / "summary.md").exists():
            continue
        out.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=out) as td:
            rec = compare(corpus, Path(td))
        rec.update(run_id=out.name, provenance=meta)
        (out / "record.json").write_text(json.dumps(rec, indent=1)+"\n")
        lines = [f"# {out.name}", "", "Validation, seed 1. Serialized model budget 128 KiB.", "",
                 "| Codec | Model bytes | Payload bytes | Status |", "|---|---:|---:|---|"]
        for r in rec["results"]:
            status = r.get("error", "fits" if r.get("fits") else "over budget")
            lines.append(f"| {r['codec']} | {r.get('model_bytes', '–')} | {r.get('compressed_bytes', '–')} | {status} |")
        (out / "summary.md").write_text("\n".join(lines)+"\n")
