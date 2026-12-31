"""Pin the validation-selected reference and the separate source-holdout experiment."""
import json

from dtesrc.paths import REPO_ROOT
from dtesrc.provenance import file_sha256
from dtesrc.splits import load
from freeze_paper import archive, row_ref, CORPORA, SEEDS, BUDGETS, PLAN
from matched_report import matched
from paper_score import load_config

FREEZE = REPO_ROOT / "paper/revision-freeze.json"


def holdout(corpus, seed):
    run = f"2026-12-01-unseen-v3-{corpus}-s{seed}"
    curve = f"2026-12-01-unseen-curve-{corpus}-128k-s{seed}"
    tree, _ = archive(run)
    base, _ = archive(curve)
    old, digest = archive(run + "-unseen")
    if not (tree["settings"]["exclude_heldout"] and base["exclude_heldout"]
            and old["probe_records"] == 8 and old["source_run"] == run):
        raise ValueError(run)
    for rec in (tree, base, old):
        if (rec["seed"] != seed or rec["dataset"]["records_sha256"] != load(corpus).records_sha256
                or rec["data_scored"]["block"] != "validation"):
            raise ValueError(run)
    size = 128 * 1024
    i, = [i for i, r in enumerate(tree["results"]) if r["budget"] == size]
    j, = [i for i, r in enumerate(base["results"]) if r["label"] == "mining-source1-total"]
    expected, = [r["unseen"] for r in old["results"] if r["budget"] == size]
    return dict(seed=seed, tree=row_ref(run, i, size), single=row_ref(curve, j, size),
                rehearsal_sha256=digest, validation={k: expected[k] for k in ("method", "method-probe", "single")})


def build():
    source = json.loads(PLAN.read_bytes())
    plan = dict(paper="Y1-R5", split="v1", test="reserve", source_sha256=file_sha256(PLAN),
                selection=source["selection"], bootstrap=source["bootstrap"],
                method="v3, 64 units, 1% guard, default fallback in the all-source comparison",
                unseen="Hash holdout at 128 KiB. Emit eight default frames, then minimum prefix bytes, "
                       "ties prefer no dictionary and then frontier order.", cells=[], holdout={})
    for corpus in CORPORA:
        original = [c for c in source["cells"] if c["corpus"] == corpus]
        if tuple(c["kib"] for c in original) != BUDGETS:
            raise ValueError(corpus)
        for c, winner in zip(original, matched(corpus, original), strict=True):
            kib = c["kib"]
            key = winner["comparator"].removeprefix("six/")
            roles = {k: c["roles"][k] for k in ("method", "builtin", "single")}
            refs = []
            for seed in SEEDS:
                name = f"revision-fair-all-{corpus}-s{seed}"
                rec, _ = archive(name)
                i, = [i for i, r in enumerate(rec["results"]) if r["kib"] == kib and r["comparator"] == key]
                if rec["records_sha256"] != load(corpus).records_sha256:
                    raise ValueError(name)
                refs.append(row_ref(name, i, 1024*kib))
            roles["strongest"] = refs
            plan["cells"].append(dict(corpus=corpus, kib=kib, strongest=winner["comparator"],
                                      builtin=c["builtin"], roles=roles))
            for group in roles.values():
                for ref in group:
                    load_config(ref)
        if corpus != "rcaeval-re3-logs":
            plan["holdout"][corpus] = [holdout(corpus, s) for s in SEEDS]
            for row in plan["holdout"][corpus]:
                for key in ("tree", "single"):
                    load_config(row[key])
    return plan


if __name__ == "__main__":
    encoded = json.dumps(build(), indent=1) + "\n"
    if FREEZE.exists() and FREEZE.read_text() != encoded:
        raise SystemExit("a different revision freeze already exists")
    FREEZE.write_text(encoded)
