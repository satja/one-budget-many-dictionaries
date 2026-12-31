"""Frozen train/validation/test splits over processed corpora.

A split cuts a corpus's records, in stored (time) order, into contiguous blocks
by record count: mining, inner scoring, validation, one test block per planned
paper and a reserve block (see ``configs/splits/<version>.json``). Block
boundaries move to the nearest change of timestamp, so records with equal
timestamps never straddle two blocks. Each block is further cut into
contiguous sub-blocks, the resampling units of the block bootstrap.

Records outside the dataset's experiment interval (multi-source telemetry)
are excluded before cutting: the blocks cover only the *eligible* range.

Unseen-source experiments use a separate rule rather than separate blocks: a
source is held out when ``blake2b(f"{seed}:{source}")`` falls below the
configured fraction. Its records stay in the time blocks; an unseen-source run
drops them from training and scores only them.

Split files live in ``splits/<version>/<corpus_id>.json`` and are frozen: a
changed split is a new version.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from .corpus import corpus_dir, iter_meta, iter_records, load_manifest
from .paths import CONFIGS, REPO_ROOT

SPLITS = REPO_ROOT / "splits"
EVAL_BLOCKS = ("validation", "test1", "test2", "test3", "test4", "reserve")


def load_config(version: str) -> dict:
    return json.loads((CONFIGS / "splits" / f"{version}.json").read_text())


# --- eligibility ----------------------------------------------------------------

def _iso(s: str) -> float:
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()


def eligible_interval(corpus_id: str, manifest: dict) -> tuple[float, float] | None:
    """The experiment interval in the corpus's own clock, if the dataset defines one."""
    iv = manifest.get("experiment_interval")
    if not iv:
        return None
    key = "traces_utc_naive" if corpus_id.endswith("-spans") else "logs_metrics_local"
    lo, hi = iv[key]
    return _iso(lo), _iso(hi)


def eligible_range(ts: np.ndarray, interval: tuple[float, float] | None) -> tuple[int, int]:
    if interval is None:
        return 0, len(ts)
    inside = np.flatnonzero((ts >= interval[0]) & (ts <= interval[1]))  # NaN compares False
    if len(inside) == 0:
        raise ValueError("no records inside the experiment interval")
    lo, hi = int(inside[0]), int(inside[-1]) + 1
    if hi - lo != len(inside):
        raise ValueError("eligible records are not contiguous; corpus is not time-sorted")
    return lo, hi


# --- cutting ----------------------------------------------------------------------

def _clean_positions(ts: np.ndarray) -> np.ndarray:
    """Indices p with ts[p] != ts[p-1]: cutting before p separates distinct timestamps."""
    neq = ts[1:] != ts[:-1]  # NaN != NaN is True: unknown times never tie
    return np.flatnonzero(neq) + 1


def snap(b: int, clean: np.ndarray, lo: int, hi: int, limit: int) -> tuple[int, bool]:
    """Move boundary b to the nearest clean position in (lo, hi) within ``limit`` records."""
    i = int(np.searchsorted(clean, b))
    if i < len(clean) and clean[i] == b:
        return b, True
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(clean) and lo < clean[j] < hi and abs(int(clean[j]) - b) <= limit:
            if best is None or abs(int(clean[j]) - b) < abs(best - b):
                best = int(clean[j])
    return (best, True) if best is not None else (b, False)


def cut(ts: np.ndarray, lo: int, hi: int, fractions: list[float], subblocks: int,
        max_snap: int) -> list[dict]:
    """Cut [lo, hi) into blocks with the given fractions, then each block into sub-blocks."""
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("block fractions must sum to 1")
    clean = _clean_positions(ts)
    n = hi - lo
    cum = np.cumsum([0.0, *fractions])
    bounds, snapped = [lo], []
    for c in cum[1:-1]:
        b, ok = snap(lo + round(c * n), clean, bounds[-1], hi, max_snap)
        bounds.append(b)
        snapped.append(ok)
    bounds.append(hi)
    blocks = []
    for k in range(len(fractions)):
        s, e = bounds[k], bounds[k + 1]
        if e - s < subblocks:
            raise ValueError(f"block {k} has {e - s} records, fewer than {subblocks} sub-blocks")
        sub, sub_ok = [s], True
        for i in range(1, subblocks):
            b, ok = snap(s + round(i * (e - s) / subblocks), clean, sub[-1], e, (e - s) // (2 * subblocks))
            sub.append(b)
            sub_ok &= ok
        blocks.append({"start": s, "end": e, "subblock_starts": sub,
                       "boundary_on_ts_change": ((snapped[k - 1] if k else True)
                                                 and (snapped[k] if k < len(snapped) else True) and sub_ok)})
    return blocks


def holdout_source(source: str, seed: int, fraction: float) -> bool:
    h = hashlib.blake2b(f"{seed}:{source}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64 < fraction


# --- building a split file ----------------------------------------------------------

def _scan(cdir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """ts (NaN if unknown), record lengths, 64-bit record hashes, source codes and source names.

    Kept in compact arrays (about 28 bytes per record), so corpora of 2×10⁸ records fit in memory.
    """
    ts, codes, names = array("d"), array("i"), {}
    for t, s in iter_meta(cdir):
        ts.append(np.nan if t is None else t)
        codes.append(names.setdefault(s, len(names)))
    lens, digests = array("q"), bytearray()
    for r in iter_records(cdir):
        lens.append(len(r))
        digests += hashlib.blake2b(r, digest_size=8).digest()
    if len(lens) != len(ts):
        raise ValueError(f"{cdir}: records and meta differ in length")
    return (np.frombuffer(ts, dtype=np.float64), np.frombuffer(lens, dtype=np.int64),
            np.frombuffer(digests, dtype="<u8"), np.frombuffer(codes, dtype=np.int32), list(names))


def _ts(x: float) -> str | None:
    return None if np.isnan(x) else dt.datetime.fromtimestamp(x, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def make_split(corpus_id: str, cfg: dict) -> dict:
    cdir = corpus_dir(corpus_id)
    man = load_manifest(cdir)
    ts, lens, hashes, codes, names = _scan(cdir)
    if len(ts) != man["n_records"]:
        raise ValueError(f"{corpus_id}: record count differs from manifest")
    interval = eligible_interval(corpus_id, man)
    lo, hi = eligible_range(ts, interval)
    specs = cfg["blocks"]
    raw = cut(ts, lo, hi, [b["fraction"] for b in specs], cfg["subblocks"],
              max(1, int(cfg["max_block_snap_fraction"] * (hi - lo))))

    ho = cfg["source_holdout"]
    distinct = sorted(names[c] for c in np.unique(codes[lo:hi]))
    use_holdout = len(distinct) >= ho["min_sources"]
    held = {s for s in distinct if holdout_source(s, cfg["seed"], ho["fraction"])} if use_holdout else set()
    is_held = np.array([s in held for s in names], dtype=bool)[codes] if held else None

    blocks = []
    for spec, b in zip(specs, raw):
        s, e = b["start"], b["end"]
        tsb = ts[s:e]
        blk = {"name": spec["name"], "role": spec["role"], "start": s, "end": e, "n_records": e - s,
               "record_bytes": int(lens[s:e].sum()),
               "ts_first": _ts(np.nanmin(tsb)) if not np.isnan(tsb).all() else None,
               "ts_last": _ts(np.nanmax(tsb)) if not np.isnan(tsb).all() else None,
               "distinct_sources": int(np.unique(codes[s:e]).size),
               "boundary_on_ts_change": b["boundary_on_ts_change"],
               "subblock_starts": b["subblock_starts"]}
        if is_held is not None:
            blk["heldout_source_records"] = int(is_held[s:e].sum())
        blocks.append(blk)

    by = {b["name"]: b for b in blocks}
    train = np.unique(hashes[by["mining"]["start"]:by["scoring"]["end"]])
    mining = np.unique(hashes[by["mining"]["start"]:by["mining"]["end"]])
    verbatim = {"scoring_in_mining": float(np.isin(hashes[by["scoring"]["start"]:by["scoring"]["end"]], mining).mean())}
    for name in EVAL_BLOCKS:
        b = by[name]
        verbatim[f"{name}_in_training"] = float(np.isin(hashes[b["start"]:b["end"]], train).mean())

    from .provenance import provenance
    return {
        "split_version": cfg["split_version"], "corpus_id": corpus_id,
        "records_sha256": man["records_sha256"], "n_records": man["n_records"],
        "eligible": {"start": lo, "end": hi, "n_records": hi - lo,
                     "rule": ("records inside the experiment interval "
                              f"[{_ts(interval[0])}, {_ts(interval[1])}]") if interval else "all records"},
        "config": cfg,
        "blocks": blocks,
        "source_holdout": ({"rule": "blake2b(f'{seed}:{source}') / 2**64 < fraction", "seed": cfg["seed"],
                            "fraction": ho["fraction"], "distinct_sources": len(distinct),
                            "heldout_sources": len(held),
                            "heldout_record_fraction": float(is_held[lo:hi].mean()) if is_held is not None else 0.0}
                           if use_holdout else
                           {"applicable": False, "reason": f"fewer than {ho['min_sources']} distinct sources"}),
        "verbatim_fraction": verbatim,
        "provenance": provenance("scripts/make_splits.py"),
    }


# --- reading a split ----------------------------------------------------------------

@dataclass(frozen=True)
class Block:
    name: str
    role: str
    start: int
    end: int
    subblock_starts: tuple[int, ...]

    @property
    def n_records(self) -> int:
        return self.end - self.start

    def subblocks(self) -> list[tuple[int, int]]:
        ends = [*self.subblock_starts[1:], self.end]
        return list(zip(self.subblock_starts, ends))


@dataclass(frozen=True)
class Split:
    version: str
    corpus_id: str
    records_sha256: str
    blocks: dict[str, Block]
    raw: dict

    def __getitem__(self, name: str) -> Block:
        return self.blocks[name]

    def heldout(self, source: str) -> bool:
        """True if ``source`` is held out for the unseen-source experiment (never for corpora
        with too few sources, where the rule is not applied)."""
        ho = self.raw.get("source_holdout") or {}
        if not ho.get("heldout_sources"):
            return False
        return holdout_source(source, ho["seed"], ho["fraction"])


def load(corpus_id: str, version: str = "v1", check: bool = True) -> Split:
    """Load ``splits/<version>/<corpus_id>.json``; check it matches the processed corpus."""
    d = json.loads((SPLITS / version / f"{corpus_id}.json").read_text())
    if check:
        man = load_manifest(corpus_dir(corpus_id))
        if man["records_sha256"] != d["records_sha256"]:
            raise ValueError(f"{corpus_id}: processed corpus differs from the one split {version} was made for")
    blocks = {b["name"]: Block(b["name"], b["role"], b["start"], b["end"], tuple(b["subblock_starts"]))
              for b in d["blocks"]}
    return Split(version, corpus_id, d["records_sha256"], blocks, d)


def iter_block(corpus_id: str, block: Block) -> Iterator[bytes]:
    """Records of one block, in order."""
    return islice(iter_records(corpus_dir(corpus_id)), block.start, block.end)


def sample_indices(n: int, k: int, seed: int) -> list[int]:
    """k distinct indices from range(n), sorted (Floyd's algorithm on random.random())."""
    if k >= n:
        return list(range(n))
    r = random.Random(seed)
    chosen: set[int] = set()
    for j in range(n - k, n):
        t = min(int(r.random() * (j + 1)), j)
        chosen.add(j if t in chosen else t)
    return sorted(chosen)
