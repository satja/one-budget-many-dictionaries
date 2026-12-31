"""Processed corpus format.

A processed corpus is a directory ``<processed>/<corpus_id>/`` containing

``records.zst``
    zstd stream of the records in original (time) order, each followed by
    ``\\n``. Records are raw bytes and never contain ``\\n``. The zstd layer is
    storage only; the benchmark reads the decompressed record bytes.
``meta.tsv.zst``
    zstd stream of a TSV with header ``ts<TAB>source`` and one row per record:
    ``ts`` is POSIX seconds (empty if unknown; naive source timestamps are read
    as UTC) and ``source`` is the best available origin (host, file, component).
``manifest.json``
    Origin, cleaning steps, counts and provenance. A copy is written to the
    tracked ``data/manifests/<corpus_id>.json``.

Writing goes to ``<corpus_id>.tmp/`` and is renamed on success, so a corpus
directory is either complete or absent.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import mmap
import os
import shutil
from array import array
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import zstandard

from .paths import MANIFESTS, processed_dir
from .provenance import provenance

STORAGE_LEVEL = 10  # storage compression only; not a benchmark setting


class CorpusWriter:
    def __init__(self, corpus_id: str, out_root: Path | None = None,
                 manifests_dir: Path | None = MANIFESTS):
        self.corpus_id = corpus_id
        self.final_dir = (out_root or processed_dir()) / corpus_id
        self.tmp_dir = self.final_dir.with_name(corpus_id + ".tmp")
        self.manifests_dir = manifests_dir
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir)
        self.tmp_dir.mkdir(parents=True)
        cctx = zstandard.ZstdCompressor(level=STORAGE_LEVEL, threads=-1)
        self._rec_f = open(self.tmp_dir / "records.zst", "wb")
        self._rec = cctx.stream_writer(self._rec_f, closefd=False)
        self._meta_f = open(self.tmp_dir / "meta.tsv.zst", "wb")
        self._meta = io.TextIOWrapper(
            zstandard.ZstdCompressor(level=STORAGE_LEVEL).stream_writer(self._meta_f, closefd=False),
            encoding="utf-8", newline="\n")
        self._meta.write("ts\tsource\n")
        self._hash = hashlib.sha256()
        self.n_records = 0
        self.n_bytes = 0
        self.dropped: Counter[str] = Counter()
        self.sources: Counter[str] = Counter()
        self.ts_min: float | None = None
        self.ts_max: float | None = None
        self.n_ts_missing = 0
        self.n_ts_decreasing = 0
        self._last_ts: float | None = None

    def add(self, record: bytes, ts: float | None = None, source: str = "") -> None:
        if b"\n" in record:
            raise ValueError("record contains a newline")
        if "\t" in source or "\n" in source:
            raise ValueError(f"bad source {source!r}")
        self._rec.write(record)
        self._rec.write(b"\n")
        self._hash.update(record)
        self._hash.update(b"\n")
        self.n_records += 1
        self.n_bytes += len(record)
        self.sources[source] += 1
        if ts is None:
            self.n_ts_missing += 1
            self._meta.write(f"\t{source}\n")
        else:
            if self._last_ts is not None and ts < self._last_ts:
                self.n_ts_decreasing += 1
            self._last_ts = ts
            self.ts_min = ts if self.ts_min is None else min(self.ts_min, ts)
            self.ts_max = ts if self.ts_max is None else max(self.ts_max, ts)
            self._meta.write(f"{ts!r}\t{source}\n")

    def drop(self, reason: str) -> None:
        self.dropped[reason] += 1

    def abort(self) -> None:
        for f in (self._rec, self._meta, self._rec_f, self._meta_f):
            f.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def close(self, script: str, origin: dict, cleaning: list[str], extra: dict | None = None) -> dict:
        self._rec.close()
        self._meta.close()
        self._rec_f.close()
        self._meta_f.close()
        top_sources = self.sources.most_common(20)
        manifest = {
            "corpus_id": self.corpus_id,
            "origin": origin,
            "cleaning": cleaning,
            "format": "records.zst: newline-terminated raw records; meta.tsv.zst: ts, source",
            "n_records": self.n_records,
            "record_bytes": self.n_bytes,
            "records_sha256": self._hash.hexdigest(),
            "dropped": dict(sorted(self.dropped.items())),
            "time": {"min": self.ts_min, "max": self.ts_max, "missing": self.n_ts_missing,
                     "out_of_order_steps": self.n_ts_decreasing},
            "sources": {"distinct": len(self.sources), "top": dict(top_sources)},
            **(extra or {}),
            "provenance": provenance(script),
        }
        text = json.dumps(manifest, indent=2) + "\n"
        (self.tmp_dir / "manifest.json").write_text(text)
        if self.final_dir.exists():
            shutil.rmtree(self.final_dir)
        self.tmp_dir.rename(self.final_dir)
        if self.manifests_dir is not None:
            self.manifests_dir.mkdir(parents=True, exist_ok=True)
            (self.manifests_dir / f"{self.corpus_id}.json").write_text(text)
        return manifest

    def __enter__(self) -> CorpusWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()


def corpus_dir(corpus_id: str) -> Path:
    return processed_dir() / corpus_id


def _lines(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as f:
        reader = io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f), 1 << 20)
        for line in reader:
            yield line[:-1]


def iter_records(cdir: Path) -> Iterator[bytes]:
    """Records of a processed corpus, in stored order, without the newline."""
    yield from _lines(Path(cdir) / "records.zst")


def iter_meta(cdir: Path) -> Iterator[tuple[float | None, str]]:
    it = _lines(Path(cdir) / "meta.tsv.zst")
    if next(it) != b"ts\tsource":
        raise ValueError(f"{cdir}: bad meta header")
    for line in it:
        ts, src = line.decode("utf-8").split("\t", 1)
        yield (float(ts) if ts else None), src


def load_manifest(cdir: Path) -> dict:
    return json.loads((Path(cdir) / "manifest.json").read_text())


def sorted_by_ts(items: Iterable[tuple[float | None, str, bytes]], spill_dir: Path
                 ) -> Iterator[tuple[float | None, str, bytes]]:
    """Stable sort of (ts, source, record) by ts, with records spilled to disk.

    Unknown timestamps (None) sort first. Gives exactly the order of
    ``sorted(items, key=ts or -inf)`` but holds only ts, offsets and source codes
    in memory, so multi-gigabyte multi-file sources can be merged.
    """
    ts, offs, lens, codes = array("d"), array("q"), array("q"), array("l")
    sources: dict[str, int] = {}
    spill = Path(spill_dir) / f".spill-{os.getpid()}"
    off = 0
    try:
        with open(spill, "wb") as f:
            for t, src, rec in items:
                ts.append(-math.inf if t is None else t)
                offs.append(off)
                lens.append(len(rec))
                codes.append(sources.setdefault(src, len(sources)))
                f.write(rec)
                off += len(rec)
        names = list(sources)
        order = np.argsort(np.frombuffer(ts, dtype=np.float64), kind="stable")
        with open(spill, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if off else b""
            try:
                for i in order:
                    o, t = offs[i], ts[i]
                    yield (None if t == -math.inf else t), names[codes[i]], bytes(mm[o:o + lens[i]])
            finally:
                if off:
                    mm.close()
    finally:
        spill.unlink(missing_ok=True)
