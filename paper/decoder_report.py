"""Report validation ratios for matched training volumes and audit PBC decoder sizes."""
import hashlib
import json
from revision_report import LABELS, PLAN, RESULTS, read, write_table
from validation_report import highlight_best_ratios


def main():
    rows = []
    cells = {c["corpus"]: c for c in json.loads(PLAN.read_bytes())["cells"] if c["kib"] == 128}
    volume = ["# Matched-volume record codecs", "",
              "Each external codec receives the same uniform seed-1 mining sample. Its target is",
              "100 times the 128 KiB dictionary budget. Sample counts and bytes match the archived",
              "single-dictionary run. The tree chooses group-specific samples and may use less space.",
              "The validation payload excludes external row offsets. Positive savings favour more training data.",
              "", "| Stream | Training records | Training bytes | FSST model | OnPair model | FSST ratio | "
              "OnPair 256 ratio | OnPair ratio | OnPair bytes saved (%) | Tree ratio |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    audit = read("revision-pbc-fsst-check-loghub-bgl-s1")
    original = RESULTS / "revision-codecs-loghub-bgl-s1/record.json"
    if (audit["original_sha256"] != hashlib.sha256(original.read_bytes()).hexdigest()
            or audit["decoder_bytes"] != audit["pattern_bytes"] + audit["symbol_bytes"]
            or not audit["roundtrip"] or audit["decoder_bytes"] > audit["budget"]):
        raise ValueError("invalid decoder audit")
    lines = ["# Serialized decoder accounting", "",
             "The historical codec report compares full upstream files against the cap.",
             "Its over-budget flag includes the FSST encoder and does not apply to a compact decoder.",
             "The BGL replay exports the symbol table and checks every record with only the",
             "pattern prefix and that table. The other PBC rows below are bounds, not replayed sizes.",
             "The pinned PBC library defines FSST_MAXHEADER as 2,066 bytes. The paired PBC-only",
             "file supplies the pattern length. Both upstream modes run the same pattern training.",
             "", "| Stream | Samples | Pattern bytes | Upstream PBC-FSST | Compact decoder upper bound |",
             "|---|---|---|---|---|"]
    for corpus, label in LABELS.items():
        rec = read(f"revision-codecs-{corpus}-s1")
        old = read(f"revision-onpair-{corpus}-s1")
        large = read(f"revision-volume-{corpus}-s1")
        mapping = {r["codec"]: r for r in large["results"]}
        fsst, onpair = mapping["fsst"], mapping["onpair"]
        ref = cells[corpus]["roles"]["single"][0]
        single = read(ref["run"])["results"][ref["row"]]["groups"][0]
        tree = read(f"2026-12-04-y1r5-speed-{corpus}-s1")
        point, = [r["method"] for r in tree["results"] if r["budget"] == rec["budget"]]
        if (large["dataset"] != corpus or large["target_bytes"] != 100 * 128 * 1024
                or large["budget"] != 128 * 1024 or large["seed"] != 1
                or large["training_records"] != single["train_records"] or large["training_bytes"] != single["train_bytes"]
                or tree["dataset"]["records_sha256"] != large["records_sha256"]
                or any(large[k] != old[k] for k in ("records_sha256", "data_scored", "n_records", "raw_bytes", "budget", "seed"))
                or any(large["data_scored"][k] != tree["data_scored"][k] for k in ("block", "start", "end"))
                or point["raw_bytes"] != large["raw_bytes"] or point["n_records"] != large["n_records"]
                or not all(r["roundtrip"] for r in (old, fsst, onpair, point))
                or not all(0 < r["model_bytes"] <= large["budget"] for r in (fsst, onpair))
                or old["bits"] != large["onpair_bits"] or old["revision"] != onpair["revision"]
                or old["binary_sha256"] != onpair["binary_sha256"]):
            raise ValueError(f"{corpus}: inconsistent codec inputs or model budget")
        def ratio(r):
            return large["raw_bytes"]/r["compressed_bytes"]
        rows.append([label, *highlight_best_ratios(ratio(fsst), ratio(onpair), ratio(point))])
        saved = 100*(1-onpair["compressed_bytes"]/old["compressed_bytes"])
        volume.append(f"| {label} | {large['training_records']} | {large['training_bytes']} | "
                      f"{fsst['model_bytes']} | {onpair['model_bytes']} | {ratio(fsst):.4f} | {ratio(old):.4f} | "
                      f"{ratio(onpair):.4f} | {saved:+.3f} | {ratio(point):.4f} |")
        for run in (rec, read(f"revision-small-pbc-{corpus}-s1")):
            models = {r["codec"]: r for r in run["results"] if r["roundtrip"]}
            if not {"pbc", "pbc-fsst"} <= models.keys():
                continue
            prefix, file = [models[key]["model_bytes"] for key in ("pbc", "pbc-fsst")]
            if file-prefix != audit["model_bytes"]-audit["pattern_bytes"]:
                raise ValueError("unexpected encoder length")
            lines.append(f"| {label} | {run['training_records']} | {prefix} | {file} | {prefix+2066} |")
    lines += ["", f"BGL, {audit['training_records']} mining records. Verified "
              f"{audit['n_records']:,} records with {audit['pattern_bytes']:,} pattern bytes and "
              f"{audit['symbol_bytes']:,} symbol bytes, {audit['decoder_bytes']:,} bytes in total."]
    check = json.loads((RESULTS / "revision-pbc-matches-loghub-bgl-s1/record.json").read_bytes())
    valid = read("revision-pbc-check-loghub-bgl-s1")
    source = RESULTS / "revision-pbc-check-loghub-bgl-s1/record.json"
    if (check["original_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or check["data_scored"]["block"] != "mining" or not check["roundtrip"] or not valid["roundtrip"]
            or check["matched_records"] + check["verbatim_records"] != valid["training_records"]
            or any(check[k] != valid[k] for k in ("sample_sha256", "loaded_patterns", "model_bytes", "records_sha256",
                                                   "training_records", "revisions", "codec"))):
        raise ValueError("unmatched PBC samples")
    lines += ["", f"PBC-only matched {check['matched_records']} of {check['training_records']} training records "
              f"and {valid['n_records']-valid['verbatim_records']} of {valid['n_records']:,} validation records. "
              "The compact-reader check establishes decoding on these payloads only."]
    (RESULTS / "revision-volume-report.md").write_text("\n".join(volume)+"\n")
    (RESULTS / "revision-decoder-report.md").write_text("\n".join(lines)+"\n")
    write_table("record-codecs.tex", ["Corpus", "FSST", "OnPair", "Tree"], rows)


if __name__ == "__main__":
    main()
