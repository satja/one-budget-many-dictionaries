"""Check whether BGL's small PBC model can match records from its own training sample."""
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


def main():
    meta = provenance("paper/codecs/check_matches.py")
    if meta["git_commit"].endswith("-dirty") or meta["git_commit"] == "unknown":
        raise RuntimeError("commit code first")
    source = RESULTS / "revision-pbc-check-loghub-bgl-s1/record.json"
    old = json.loads(source.read_bytes())
    split = load(old["dataset"])
    m = split["mining"]
    if split.records_sha256 != old["records_sha256"] or old["codec"] != "pbc":
        raise ValueError("unexpected source")
    out = RESULTS / "revision-pbc-matches-loghub-bgl-s1"
    if (out / "record.json").exists():
        raise FileExistsError(out)
    binary = REPO_ROOT / "build/bin/measure-pbc"
    chosen = set(random.Random(old["seed"]).sample(range(m.start, m.end), old["training_records"]))
    with TemporaryDirectory(dir=RESULTS) as tmp:
        train = Path(tmp) / "train"
        with train.open("wb") as stream:
            for i, record in enumerate(islice(iter_records(corpus_dir(old["dataset"])), m.end)):
                if i in chosen:
                    stream.write(record + b"\n")
        if file_sha256(train) != old["sample_sha256"]:
            raise ValueError("sample mismatch")
        lines = subprocess.check_output([binary, "pbc", train, train]).splitlines()
    result, = [line for line in lines if line.startswith(b"RESULT ")]
    stats, = [line for line in lines if line.startswith(b"PATTERNS ")]
    model, _, raw, count = map(int, result.split()[1:])
    loaded, verbatim = map(int, stats.split()[1:])
    if (model, loaded, count, raw+count) != (old["model_bytes"], old["loaded_patterns"],
                                            old["training_records"], old["training_file_bytes"]):
        raise ValueError("model or sample mismatch")
    rec = {key: old[key] for key in ("dataset", "seed", "records_sha256", "training_records",
                                      "sample_sha256", "revisions", "pbc_patterns", "model_bytes", "codec")}
    rec.update(provenance=meta, run_id=out.name, binary_sha256=file_sha256(binary), roundtrip=True,
               original_sha256=file_sha256(source), data_scored=dict(block="mining", selection="training sample only"),
               loaded_patterns=loaded, verbatim_records=verbatim, matched_records=count-verbatim)
    out.mkdir(exist_ok=True)
    (out / "record.json").write_text(json.dumps(rec, indent=1)+"\n")
    summary = (f"# {out.name}\n\nPBC-only matched {count-verbatim} of its {count} training records. "
               f"All records decoded exactly. This in-sample check tests the matching path only.\n")
    (out / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
