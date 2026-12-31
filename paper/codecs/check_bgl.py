"""Audit PBC pattern loading, fallback and compact decoding on the archived BGL validation setup."""
import argparse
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


def audit(fsst=False):
    mode = "pbc-fsst" if fsst else "pbc"
    meta = provenance("paper/codecs/check_bgl.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise RuntimeError("commit code first")
    source = RESULTS / "revision-codecs-loghub-bgl-s1/record.json"
    old = json.loads(source.read_bytes())
    original, = [r for r in old["results"] if r["codec"] == mode]
    split = load(old["dataset"])
    m, v = split["mining"], split["validation"]
    if split.records_sha256 != old["records_sha256"] or old["data_scored"] != dict(
            block="validation", start=v.start, end=v.end):
        raise ValueError("split changed")
    chosen = set(random.Random(old["seed"]).sample(range(m.start, m.end), old["training_records"]))
    binary = REPO_ROOT / "build/bin/measure-pbc"
    out = RESULTS / f"revision-{mode}-check-loghub-bgl-s1"
    if (out / "record.json").exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=RESULTS) as tmp:
        train, valid = Path(tmp) / "train", Path(tmp) / "validation"
        with train.open("wb") as samples, valid.open("wb") as target:
            for i, record in enumerate(islice(iter_records(corpus_dir(old["dataset"])), v.end)):
                if i in chosen:
                    samples.write(record + b"\n")
                if i >= v.start:
                    target.write(record + b"\n")
        if file_sha256(train) != old["sample_sha256"]:
            raise ValueError("training sample changed")
        sample_bytes = train.stat().st_size
        lines = subprocess.check_output([binary, mode, train, valid]).splitlines()
    result, = [line for line in lines if line.startswith(b"RESULT ")]
    stats, = [line for line in lines if line.startswith(b"PATTERNS ")]
    model, payload, raw, count = map(int, result.split()[1:])
    loaded, verbatim = map(int, stats.split()[1:])
    if (model, payload, raw, count) != (original["model_bytes"], original["compressed_bytes"],
                                        old["raw_bytes"], old["n_records"]):
        raise ValueError("replay differs from archived BGL measurement")
    rec = {key: old[key] for key in ("dataset", "seed", "records_sha256", "data_scored", "training_records",
                                      "sample_sha256", "revisions", "pbc_patterns", "budget")}
    rec.update(run_id=out.name, provenance=meta, original_sha256=file_sha256(source),
               binary_sha256=file_sha256(binary), codec=mode, training_file_bytes=sample_bytes,
               loaded_patterns=loaded, verbatim_records=verbatim, n_records=count,
               model_bytes=model, compressed_bytes=payload, raw_bytes=raw, roundtrip=True)
    summary = (f"# {out.name}\n\nPBC-only loaded {loaded} patterns from {sample_bytes:,} training file bytes. "
               f"It stored {verbatim:,} of {count:,} validation records verbatim. "
               f"All decoded exactly. Model ({model:,} bytes) and payload ({payload:,} bytes) "
               "match the archived measurement.\n")
    if fsst:
        header, = [line for line in lines if line.startswith(b"DECODER ")]
        prefix, symbols = map(int, header.split()[1:])
        if not (prefix == next(r["model_bytes"] for r in old["results"] if r["codec"] == "pbc")
                and 0 < symbols <= 2066):
            raise ValueError("unexpected decoder size")
        rec.update(pattern_bytes=prefix, symbol_bytes=symbols, decoder_bytes=prefix+symbols)
        summary = (f"# {out.name}\n\nThe PBC-FSST reader used {prefix:,} bytes of patterns and "
                   f"{symbols:,} bytes of FSST symbols ({prefix+symbols:,} bytes total). "
                   f"The upstream file including the encoder was {model:,} bytes. "
                   f"All {count:,} BGL validation records decoded exactly from the compact model. "
                   f"Payload size matched the archived run ({payload:,} bytes).\n")
    out.mkdir(exist_ok=True)
    (out / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    (out / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsst", action="store_true")
    audit(parser.parse_args().fsst)
