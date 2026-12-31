"""Smaller fixed PBC training sample, used across all streams after a timeout."""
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


def main():
    meta = provenance("paper/codecs/small_pbc.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise SystemExit("commit code first")
    binary = REPO_ROOT / "build/bin/measure-pbc"
    for corpus in CORPORA:
        out = RESULTS / f"revision-small-pbc-{corpus}-s1"
        if (out / "summary.md").exists():
            continue
        out.mkdir(exist_ok=True)
        split = load(corpus)
        m, v = split["mining"], split["validation"]
        selected = set(random.Random(1).sample(range(m.start, m.end), 256)[:96])
        raw = next(b["record_bytes"] for b in split.raw["blocks"] if b["name"] == "validation")
        rows = []
        with TemporaryDirectory(dir=out) as td:
            samples, target = Path(td)/"train", Path(td)/"validation"
            with samples.open("wb") as train, target.open("wb") as valid:
                for i, record in enumerate(islice(iter_records(corpus_dir(corpus)), v.end)):
                    if i in selected:
                        train.write(record + b"\n")
                    if i >= v.start:
                        valid.write(record + b"\n")
            digest = file_sha256(samples)
            for mode in ("pbc", "pbc-fsst"):
                row = dict(codec=mode, roundtrip=False)
                try:
                    run = subprocess.run([binary, mode, samples, target], capture_output=True, timeout=900)
                    if run.returncode:
                        row.update(error=f"exit {run.returncode}")
                    else:
                        result, = [line for line in run.stdout.splitlines() if line.startswith(b"RESULT ")]
                        model, payload, check, n = map(int, result.split()[1:])
                        if check != raw or n != v.n_records or not model or not payload:
                            raise ValueError("coverage mismatch")
                        row.update(model_bytes=model, compressed_bytes=payload, roundtrip=True,
                                   fits=model <= 128*1024)
                except subprocess.TimeoutExpired:
                    row.update(error="900 s timeout")
                rows.append(row)
                print(corpus, row, flush=True)
        rec = dict(run_id=out.name, dataset=corpus, records_sha256=split.records_sha256, seed=1,
                   n_records=v.n_records, training_records=len(selected), sample_sha256=digest, raw_bytes=raw,
                   data_scored=dict(block="validation", start=v.start, end=v.end), provenance=meta,
                   revision="bac1f86d29624cb585bb4475235d22a28e60ffea", pbc_patterns=50,
                   budget=128*1024, binary_sha256=file_sha256(binary), results=rows)
        (out / "record.json").write_text(json.dumps(rec, indent=1)+"\n")
        lines = [f"# {out.name}", "", "Validation, seed 1, 96 mining records, up to 50 patterns.",
                 "", "| Codec | Model bytes | Payload bytes | Status |", "|---|---:|---:|---|"]
        for r in rows:
            status = r.get("error", "fits" if r.get("fits") else "over budget")
            lines.append(f"| {r['codec']} | {r.get('model_bytes', '–')} | {r.get('compressed_bytes', '–')} | {status} |")
        (out / "summary.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
