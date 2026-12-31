#!/usr/bin/env python3
"""Regenerate the Y1-R5 cost table and AIT workload example from validation records."""
import json
from statistics import mean

from dtesrc.paths import REPO_ROOT, RESULTS
from paper_diagnostic_tables import LABELS

PREFIX = "2026-12-04-y1r5"
TABLES = REPO_ROOT / "paper/tables"
AIT = "ait-russellmitchell"


def read(run):
    rec = json.loads((RESULTS / run / "record.json").read_bytes())
    if rec["run_id"] != run:
        raise ValueError(f"{run}: wrong record")
    return rec


def at_budget(rec):
    return next(row for row in rec["results"] if row["budget"] == 131072)


def main():
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Compress} & \multicolumn{2}{c}{Decompress} & \multicolumn{2}{c}{Loaded MiB} \\",
             r"Corpus & Split & Single & Split & Single & Split & Single \\", r"\midrule"]
    ait = []
    for corpus, label in LABELS.items():
        rows = []
        for seed in range(1, 4):
            run = read(f"{PREFIX}-speed-{corpus}-s{seed}")
            if (run["dataset"]["corpus_id"], run["seed"], run["data_scored"]["block"], run["repeat"]) != (
                    corpus, seed, "validation", 3):
                raise ValueError(f"{run['run_id']}: incorrect timing configuration")
            if [r["budget"] for r in run["results"]] != [32768, 65536, 131072, 262144, 524288]:
                raise ValueError("incomplete budget curve")
            for r in run["results"]:
                for cfg in (r["method"], r["single"], run["none"]):
                    if not cfg["roundtrip"] or cfg["n_records"] != run["data_scored"]["n_records"]:
                        raise ValueError("invalid round trip or record count")
            rows.append(at_budget(run))
        rates = [f"{mean(r[arm][key] for r in rows):.0f}" for key in ("compress_MBps", "decompress_MBps")
                 for arm in ("method", "single")]
        memory = [f"{mean((r[arm]['cdict_memory_bytes'] + r[arm]['ddict_memory_bytes']) / 2**20 for r in rows):.2f}"
                  for arm in ("method", "single")]
        lines.append(" & ".join([label, *rates, *memory]) + r" \\")
        if corpus == AIT:
            ait = rows
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "cost.tex").write_text("\n".join(lines) + "\n")

    method, single = (read(f"{PREFIX}-train-{AIT}-{arm}-profile") for arm in ("method", "single"))
    rerun = at_budget(read(method["source_run"]))
    if rerun["compressed_bytes"] != ait[0]["method"]["compressed_bytes"]:
        raise ValueError("serial method replay differs in validation bytes")
    baseline = read(single["source_run"])["results"][0]
    if (baseline["method"], baseline["dict_size"], baseline["eval"]["compressed_bytes"]) != (
            "fastcover-tuned", 131072, ait[0]["single"]["compressed_bytes"]):
        raise ValueError("incorrect single-dictionary training replay")

    def saved_per_record(metric):
        return mean((r["single"][metric] - r["method"][metric]) / r["single"]["n_records"] for r in ait)

    def time_change(metric):
        hours = 30e9 * saved_per_record(metric) / 3600
        return f"{abs(hours):.1f} fewer" if hours >= 0 else f"{abs(hours):.1f} additional"

    def profile_values(key, factor=1):
        return " and ".join(f"{r[key] / factor:,.1f}" for r in (method, single))

    def load_ms(arm):
        return mean(sum(r[arm][key] for key in ("dictionary_read_seconds", "cdict_create_seconds", "ddict_create_seconds"))
                    * 1000 for r in ait)

    example = (
        f"On AIT at 128\\,KiB, loading the dictionary files and constructing both sets of tables "
        f"took {load_ms('method'):.1f}\\,ms for the split and {load_ms('single'):.1f}\\,ms for one dictionary "
        "(three-seed means with the local filesystem cache uncontrolled).\n\n"
        f"A serial seed-1 build at this budget made {method['trainer_calls']:,} trainer calls "
        f"for the split and {single['trainer_calls']} for one tuned dictionary. "
        f"Those calls took {profile_values('trainer_wall_seconds')}\\,s respectively. "
        f"The complete workflows, including sampling, tuning and validation, took "
        f"{profile_values('workflow_seconds')}\\,s. The largest individual process reached "
        f"{profile_values('max_individual_process_rss_kib', 1024)}\\,MiB peak RSS respectively.\n\n"
        f"If the AIT validation mix persisted for 30 days at $10^9$ records/day, the observed "
        f"{saved_per_record('compressed_bytes'):.1f} fewer bytes per record would save "
        f"{30e9 * saved_per_record('compressed_bytes') / 1e9:,.0f}\\,GB of frame data. "
        f"Encoding every record once would take {time_change('compress_seconds')} single-core hours, "
        f"and decoding each once would take {time_change('decompress_seconds')} single-core hours. "
        "These projections use paired per-record differences averaged over seeds and exclude I/O and routing.\n")
    (TABLES / "cost-example.tex").write_text(example)


if __name__ == "__main__":
    main()
