"""Measure the standalone OnPair encoder on the same input as compare.py."""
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
    meta = provenance("paper/codecs/onpair.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise SystemExit("commit code first")
    binary = REPO_ROOT / "build/bin/measure-onpair"
    for corpus in sorted(CORPORA, key=lambda x: not x.startswith("rcaeval-re2")):
        out = RESULTS / f"revision-onpair-{corpus}-s1"
        if (out / "summary.md").exists():
            continue
        out.mkdir(exist_ok=True)
        split = load(corpus)
        m, v = split["mining"], split["validation"]
        selected = set(random.Random(1).sample(range(m.start, m.end), 256))
        with TemporaryDirectory(dir=out) as td:
            samples, target = Path(td)/"train", Path(td)/"validation"
            with samples.open("wb") as train, target.open("wb") as valid:
                for i, record in enumerate(islice(iter_records(corpus_dir(corpus)), v.end)):
                    if i in selected:
                        train.write(record + b"\n")
                    if i >= v.start:
                        valid.write(record + b"\n")
            digest = file_sha256(samples)
            result = subprocess.check_output([binary, samples, target], text=True).split()
            model, payload, raw, n, index = map(int, result[1:])
            if (result[0] != "RESULT" or not 0 < model <= 128*1024 or n != v.n_records or
                    raw != next(b["record_bytes"] for b in split.raw["blocks"] if b["name"] == "validation")):
                raise ValueError("coverage or budget mismatch")
        rec = dict(run_id=out.name, dataset=corpus, records_sha256=split.records_sha256, seed=1,
                   n_records=n, training_records=len(selected), sample_sha256=digest, raw_bytes=raw,
                   data_scored=dict(block="validation", start=v.start, end=v.end), provenance=meta,
                   revision="f8ecc64fa7786cfa6fc46d46564135ee99a8ba49", bits=12, sample_fraction=1.0,
                   budget=128*1024, roundtrip=True, binary_sha256=file_sha256(binary),
                   model_bytes=model, compressed_bytes=payload, boundary_index_bytes=index)
        (out / "record.json").write_text(json.dumps(rec, indent=1)+"\n")
        (out / "summary.md").write_text(f"# {out.name}\n\nOnPair, 12 bits, seed 1. "
            f"{model} model bytes, {payload} payload bytes, {index} separate row boundary bytes. "
            f"All {n} validation records round-tripped.\n")
        print(corpus, model, payload, index, flush=True)


if __name__ == "__main__":
    main()
