"""The compiled harness (build/bin/zbench) and the routing of a splitting run's records.

Shared by scripts/speed.py, level_test.py, batch_test.py and unseen_test.py: write a block's
records and per-record dictionary assignments to files, run zbench on them and read its JSON.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .corpus import corpus_dir, iter_meta, iter_records
from .paths import REPO_ROOT, RESULTS
from .splitting import tree_members

ZBENCH = REPO_ROOT / "build" / "bin" / "zbench"


def zbench(records: Path, assign: Path, dicts: list[Path], level: int, repeat: int = 1, batch: int = 1) -> dict:
    if not ZBENCH.exists():
        raise SystemExit("build/bin/zbench missing: run scripts/build_tools.sh")
    res = subprocess.run([str(ZBENCH), "--level", str(level), "--repeat", str(repeat), "--batch", str(batch),
                          str(records), str(assign), *map(str, dicts)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip())
    return json.loads(res.stdout)


def block_records(corpus: str, start: int, end: int) -> tuple[list[bytes], list[str]]:
    """Records and sources of ``[start, end)``, in order."""
    recs, srcs = [], []
    cdir = corpus_dir(corpus)
    for i, ((_, s), rec) in enumerate(zip(iter_meta(cdir), iter_records(cdir))):
        if i >= end:
            break
        if i >= start:
            if b"\n" in rec:
                raise ValueError(f"{corpus}: record {i} contains a newline")
            recs.append(rec)
            srcs.append(s)
    return recs, srcs


def write_records(recs: list[bytes], order: np.ndarray, path: Path) -> None:
    with open(path, "wb") as f:
        for i in order:
            f.write(recs[i] + b"\n")


def write_assign(idx: np.ndarray, path: Path) -> Path:
    path.write_text("\n".join(map(str, np.asarray(idx).tolist())) + "\n")
    return path


class Routing:
    """Units and tree of a ``greedy_split.py`` tree-mode run; unknown sources go to the rest
    unit, else to unit 0 (the largest), as the run itself routes them."""

    def __init__(self, record: dict):
        self.record = record
        self.unit_names = [u["name"] for u in record["units"]]
        self.rest = self.unit_names.index("*rest*") if "*rest*" in self.unit_names else 0
        self.uidx = {nm: i for i, nm in enumerate(self.unit_names) if nm != "*rest*"}
        self.nodes = tree_members(len(self.unit_names), [tuple(x) for x in record["tree_merges"]])

    def units(self, sources: list[str]) -> np.ndarray:
        return np.array([self.uidx.get(s, self.rest) for s in sources], dtype=np.int64)

    def known_any(self, sources) -> bool:
        return any(s in self.uidx for s in sources)

    def dictionaries(self, result: dict) -> tuple[list[Path], np.ndarray]:
        """Dictionary files of one budget's result, and the dictionary index of every unit (-1: none)."""
        dicts, gid_to_d = [], {}
        for gi, g in enumerate(result["groups"]):
            if g.get("dictionary"):
                gid_to_d[gi] = len(dicts)
                dicts.append(RESULTS / g["dictionary"]["path"])
        d_of_unit = np.full(len(self.unit_names), -1, dtype=np.int64)
        for gi, node in enumerate(result["frontier_nodes"]):
            d_of_unit[self.nodes[node]] = gid_to_d.get(gi, -1)
        return dicts, d_of_unit


def curve_single(curve_prefixes: list[str], corpus: str, budget: int, seed: int,
                 config: str = "mining-source1-total") -> tuple[Path, int] | None:
    """The budget curve's single dictionary of size ``budget`` and its scored validation bytes."""
    for cp in curve_prefixes:
        run = RESULTS / f"{cp}-{corpus}-{budget // 1024}k-s{seed}"
        d = run / "dicts" / config / "g0.dict"
        if d.exists():
            cur = json.loads((run / "record.json").read_text())
            want = next(x["compressed_bytes"] for x in cur["results"] if x["label"] == config)
            return d, want
    return None
