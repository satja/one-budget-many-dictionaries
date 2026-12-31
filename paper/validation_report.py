"""Generate development-only tables from archived validation records. Run with PYTHONPATH=scripts."""
import json
from statistics import mean, median

from dtesrc.paths import RESULTS, REPO_ROOT
from paper_diagnostic_tables import LABELS, validation_row, write_table
from paper_tests_report import BUDGETS, measurements

TABLES = REPO_ROOT / "paper/tables"


def read(run):
    result = json.loads((RESULTS / run / "record.json").read_bytes())
    if result["data_scored"]["block"] != "validation" or result["run_id"] != run:
        raise ValueError(run)
    return result


def short_name(key):
    if "/" not in key:
        return key
    trainer, strategy = key.split("/")
    return ({"default": "D", "tuned": "T"}[trainer] +
            strategy.replace("mining-", "").replace("source", "S").replace("type", "L")
            .replace("host", "H").replace("-total", "p").replace("-equal", "e"))


def validation_cells(corpus, label, cells):
    rec = read(f"2026-12-03-y1r5-validation-{corpus}")
    if not rec["validation_match"] or rec["dataset"] != corpus:
        raise ValueError(corpus)
    values = [label]
    for kib in BUDGETS:
        cell = cells[corpus, kib]
        rows = [r for r in rec["rows"] if r["kib"] == kib]
        if sorted(r["seed"] for r in rows) != [1, 2, 3]:
            raise ValueError("incomplete seed grid")
        gains = []
        for row in rows:
            def total(role):
                size = sum(b[row["keys"][role]]["compressed_bytes"] for b in rec["subblocks"])
                if size != cell["roles"][role][row["seed"]-1]["validation_bytes"]:
                    raise ValueError("validation replay mismatch")
                return size
            gains.append(100 * (1 - total("method") / total("strongest")))
        values.append(f"{short_name(cell['strongest'])} {mean(gains):+.2f}")
    return values


def memory_row(corpus, label):
    runs = [read(f"2026-12-04-y1r5-speed-{corpus}-s{s}") for s in (1, 2, 3)]
    result = [label]
    for metric in ("cdict_memory_bytes", "ddict_memory_bytes"):
        cap = max(r["results"][-1]["single"][metric] for r in runs)
        def select(arm):
            feasible = []
            for i, kib in enumerate(BUDGETS):
                rows = [r["results"][i] for r in runs]
                if not all(r["budget"] == kib*1024 and r[arm]["roundtrip"] for r in rows):
                    raise ValueError("inconsistent speed grid")
                if max(r[arm][metric] for r in rows) <= cap:
                    sizes = [r[arm]["compressed_bytes"] for r in rows]
                    feasible.append((sum(sizes), kib, sizes))
            if not feasible:
                raise ValueError(f"{corpus}: no {arm} fits")
            return min(feasible)
        _, tree_k, tree = select("method")
        _, one_k, one = select("single")
        reduction = mean(100 * (1 - a/b) for a,b in zip(tree, one))
        result.extend([str(tree_k), str(one_k), f"{reduction:+.1f}"])
        print(corpus, metric, cap, tree_k, one_k, reduction)
    return result


def highlight_best_ratios(*ratios):
    """Compare unrounded ratios within one set of competing methods."""
    best = max(ratios)
    return [rf"\textbf{{{value:.2f}}}" if value == best else f"{value:.2f}" for value in ratios]


def batch_row(corpus, label):
    rec, = measurements("batch", corpus)
    by_name = {r["config"]: r["bytes"]["arrival"] for r in rec["results"]}
    def ratio(config, n):
        return rec["raw_bytes"] / by_name[config][str(n)]["compressed_bytes"]
    n = rec["data_scored"]["n_records"]
    if rec["compression_level"] != 3 or any(
            by_name[config]["1"]["n_frames"] != n for config in ("none", "single-128k", "method-128k")):
        raise ValueError(f"{corpus}: expected one level-3 frame per record")
    plain = by_name["none"]["1"]["compressed_bytes"]
    savings = [100 * (1 - by_name[config]["1"]["compressed_bytes"] / plain)
               for config in ("single-128k", "method-128k")]
    full, last = divmod(n, 64)
    if by_name["none"]["64"]["n_frames"] != full + bool(last):
        raise ValueError("unexpected batch count")
    # Uniformly sampled record, decoder reads through the end of its frame.
    expected = (full * 64**2 + last**2) / n
    individual = highlight_best_ratios(ratio("none", 1), ratio("single-128k", 1), ratio("method-128k", 1))
    batched = highlight_best_ratios(ratio("none", 64), ratio("single-128k", 64))
    row = [label, *individual, f"{ratio('none', 4):.2f}", f"{ratio('none', 16):.2f}", *batched, f"{expected:.3f}"]
    return row, savings


def main():
    plan = json.loads((REPO_ROOT / "configs/y1r5-freeze.json").read_bytes())
    cells = {(c["corpus"], c["kib"]): c for c in plan["cells"]}
    write_table("validation.tex", ["Corpus", "L1", "L3", "L9", "Default route", "Probe"],
                [validation_row(c, label) for c, label in LABELS.items()])
    write_table("screening.tex", ["Corpus", *[f"{k} KiB" for k in BUDGETS]],
                [validation_cells(c, label, cells) for c, label in LABELS.items()])
    write_table("memory.tex", ["Corpus", "Tree C", "Single C", r"$\Delta$C", "Tree D", "Single D", r"$\Delta$D"],
                [memory_row(c, label) for c, label in LABELS.items()])
    rows, savings = zip(*(batch_row(c, label) for c, label in LABELS.items()))
    single, tree = map(median, zip(*savings))
    print(f"Median validation bytes saved over dictionary-free Zstandard at 128 KiB "
          f"({len(rows)} streams, one record per frame): single {single:.1f}%, tree {tree:.1f}%")
    write_table("batch.tex", ["Corpus", "N1", "Single 1", "Tree 1", "N4", "N16", "N64", "Single 64", "Read"], rows)
    write_table("streams.tex", ["Corpus", "Mining records", "Scoring records", "Validation records", "Validation MiB"],
                [stream_row(c, label) for c, label in LABELS.items()])


def stream_row(corpus, label):
    split = json.loads((REPO_ROOT / "splits/v1" / f"{corpus}.json").read_bytes())
    blocks = {b["name"]: b for b in split["blocks"]}
    return [label, *[f'{blocks[b]["n_records"]:,}' for b in ("mining", "scoring", "validation")],
            f'{blocks["validation"]["record_bytes"] / 2**20:,.1f}']


if __name__ == "__main__":
    main()
