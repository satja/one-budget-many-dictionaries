"""Benchmark building blocks: protocol settings, training samples, trainers and scoring.

Everything here follows ``configs/protocol.json`` (described in PROTOCOL.md):
records are compressed independently, one frame each, at one level with fixed
frame settings and explicitly assigned dictionary IDs.
"""

from __future__ import annotations

import bisect
import collections
import json
import math
import subprocess
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import zstandard

from .paths import CONFIGS, REPO_ROOT
from .splits import Block, iter_block, sample_indices

PROTOCOL = CONFIGS / "protocol.json"
DTRAIN = REPO_ROOT / "build" / "bin" / "dtrain"


def load_protocol() -> dict:
    return json.loads(PROTOCOL.read_text())


class DictIds:
    """Allocates dictionary IDs sequentially from the protocol's fixed-width range."""

    def __init__(self, proto: dict):
        r = proto["dictionary_ids"]
        self.next_id, self.last = r["first"], r["last"]

    def __call__(self) -> int:
        if self.next_id > self.last:
            raise RuntimeError("dictionary ID range exhausted for this run")
        self.next_id += 1
        return self.next_id - 1


# --- data selection -------------------------------------------------------------------

def training_sample(corpus_id: str, block: Block, block_bytes: int, target_bytes: int,
                    seed: int, selection: str = "uniform") -> list[bytes]:
    """Records from ``block`` totalling about ``target_bytes``, in time order."""
    if selection == "uniform":
        mean = block_bytes / block.n_records
        k = min(block.n_records, math.ceil(target_bytes / mean))
        want = sample_indices(block.n_records, k, seed)
        out, j = [], 0
        for i, rec in enumerate(iter_block(corpus_id, block)):
            if j < len(want) and i == want[j]:
                out.append(rec)
                j += 1
                if j == len(want):
                    break
        return out
    if selection == "oldest":
        out, total = [], 0
        for rec in iter_block(corpus_id, block):
            if total >= target_bytes:
                break
            out.append(rec)
            total += len(rec)
        return out
    if selection == "recent":
        tail: collections.deque[bytes] = collections.deque()
        total = 0
        for rec in iter_block(corpus_id, block):
            tail.append(rec)
            total += len(rec)
            while tail and total - len(tail[0]) >= target_bytes:
                total -= len(tail.popleft())
        return list(tail)
    raise ValueError(f"unknown selection {selection!r}")


def scoring_sample(corpus_id: str, block: Block, block_bytes: int, max_bytes: int,
                   seed: int) -> list[bytes]:
    """The whole block if it fits in ``max_bytes``, else a uniform sample of that size."""
    if block_bytes <= max_bytes:
        return list(iter_block(corpus_id, block))
    return training_sample(corpus_id, block, block_bytes, max_bytes, seed, "uniform")


def write_samples(records: Iterable[bytes], path: Path) -> tuple[int, int]:
    n = total = 0
    with open(path, "wb") as f:
        for r in records:
            f.write(r)
            f.write(b"\n")
            n += 1
            total += len(r)
    return n, total


# --- training -------------------------------------------------------------------------

def train(method: str, size: int, dict_id: int, level: int, samples: Path, out: Path,
          params: dict) -> dict:
    """Run build/bin/dtrain; return its JSON report plus wall time (process included)."""
    if not DTRAIN.exists():
        raise SystemExit("build/bin/dtrain missing: run scripts/build_tools.sh")
    cmd = [str(DTRAIN), "--method", method, "--size", str(size), "--dict-id", str(dict_id),
           "--level", str(level)]
    for k in ("k", "d", "f", "accel", "steps", "split"):
        if k in params:
            cmd += [f"--{k}", str(params[k])]
    if params.get("optimize"):
        cmd.append("--optimize")
    cmd += [str(samples), str(out)]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"dtrain failed: {res.stderr.strip()}")
    rep = json.loads(res.stdout)
    rep["wall_seconds"] = round(wall, 6)
    return rep


# --- scoring --------------------------------------------------------------------------

def compressor(proto: dict, dict_bytes: bytes | None) -> tuple[zstandard.ZstdCompressor, zstandard.ZstdDecompressor]:
    fr = proto["frame"]
    if fr["format"] != "zstd1" or not fr["magic_number"]:
        raise NotImplementedError("only standard zstd1 frames are implemented")
    level = proto["compression_level"]
    kw = dict(level=level, write_checksum=fr["checksum"], write_content_size=fr["content_size"],
              write_dict_id=fr["dict_id"])
    if dict_bytes is None:
        return zstandard.ZstdCompressor(**kw), zstandard.ZstdDecompressor()
    zd = zstandard.ZstdCompressionDict(dict_bytes, dict_type=zstandard.DICT_TYPE_FULLDICT)
    return zstandard.ZstdCompressor(dict_data=zd, **kw), zstandard.ZstdDecompressor(dict_data=zd)


SECTIONS = ("frame_header", "block_headers", "literals_section", "sequences_section")


def frame_sections(frame: bytes) -> tuple[int, int, int, int, int]:
    """Split a zstd frame's bytes by role (RFC 8878 §3.1.1).

    Returns (frame header, block headers, literals sections, sequences sections,
    literal bytes regenerated). Raw blocks count wholly as literals, RLE blocks as one
    literal byte. ``raw length - literal bytes`` is the part of the record covered by
    matches (into the dictionary or earlier in the record).
    """
    pos = fh = zstandard.frame_header_size(frame)
    bh = lit = seq = nlit = 0
    while True:
        h = int.from_bytes(frame[pos:pos + 3], "little")
        pos += 3
        bh += 3
        last, btype, bsize = h & 1, (h >> 1) & 3, h >> 3
        if btype == 0:                      # raw block
            lit += bsize
            nlit += bsize
            pos += bsize
        elif btype == 1:                    # RLE block: bsize is the regenerated size
            lit += 1
            nlit += bsize
            pos += 1
        elif btype == 2:                    # compressed block: literals section, then sequences
            b0 = frame[pos]
            ltype, sf = b0 & 3, (b0 >> 2) & 3
            if ltype < 2:                   # raw or RLE literals
                if sf in (0, 2):
                    hl, regen = 1, b0 >> 3
                elif sf == 1:
                    hl, regen = 2, (b0 >> 4) + (frame[pos + 1] << 4)
                else:
                    hl, regen = 3, (b0 >> 4) + (frame[pos + 1] << 4) + (frame[pos + 2] << 12)
                lsize = hl + (regen if ltype == 0 else 1)
            else:                           # Huffman-compressed or treeless literals
                hl, bits = ((3, 10), (3, 10), (4, 14), (5, 18))[sf]
                hv = int.from_bytes(frame[pos:pos + hl], "little")
                mask = (1 << bits) - 1
                regen, csize = (hv >> 4) & mask, (hv >> (4 + bits)) & mask
                lsize = hl + csize
            lit += lsize
            nlit += regen
            seq += bsize - lsize
            pos += bsize
        else:
            raise ValueError("reserved block type")
        if last:
            break
    if pos != len(frame):
        raise ValueError(f"frame parse ended at {pos}, frame has {len(frame)} bytes (checksum?)")
    return fh, bh, lit, seq, nlit


def length_class(n: int) -> str:
    """log2 class label: lengths in [2^(b-1), 2^b) are labelled '<2^b' (0 -> '0')."""
    return "0" if n == 0 else f"<{1 << n.bit_length()}"


def score(records: Iterator[bytes] | list[bytes], proto: dict, dict_bytes: bytes | None,
          subblock_starts: list[int] | None = None, roundtrip: bool = False) -> dict:
    """Compress every record independently; sums overall, per sub-block and per length class.

    ``subblock_starts`` are offsets relative to the first record (the first is 0).
    """
    cctx, dctx = compressor(proto, dict_bytes)
    n = raw = total = 0
    nsub = len(subblock_starts) if subblock_starts else 0
    sub_raw, sub_comp = [0] * nsub, [0] * nsub
    by_len: dict[str, list[int]] = {}
    sec = [0] * 5
    for i, rec in enumerate(records):
        frame = cctx.compress(rec)
        if roundtrip and dctx.decompress(frame) != rec:
            raise AssertionError(f"roundtrip mismatch at record {i}")
        c = len(frame)
        n += 1
        raw += len(rec)
        total += c
        for j, v in enumerate(frame_sections(frame)):
            sec[j] += v
        if nsub:
            s = bisect.bisect_right(subblock_starts, i) - 1
            sub_raw[s] += len(rec)
            sub_comp[s] += c
        b = by_len.setdefault(length_class(len(rec)), [0, 0, 0])
        b[0] += 1
        b[1] += len(rec)
        b[2] += c
    header = sec[0]
    out = {"n_records": n, "raw_bytes": raw, "compressed_bytes": total, "frame_header_bytes": header,
           "compressed_bytes_excl_header": total - header,
           "ratio": raw / total if total else None,
           "sections": dict(zip(SECTIONS, sec[:4])),
           "literal_bytes_regenerated": sec[4],
           "by_length_class": {k: dict(zip(("n_records", "raw_bytes", "compressed_bytes"), v))
                               for k, v in sorted(by_len.items(), key=lambda kv: int(kv[0].lstrip("<") or 0))}}
    if nsub:
        out["subblocks"] = {"raw_bytes": sub_raw, "compressed_bytes": sub_comp}
    return out


def group_subblock_starts(block: Block, positions) -> list[int]:
    """Project frozen boundaries onto a group's sorted block-relative record positions."""
    return [bisect.bisect_left(positions, start - block.start) for start in block.subblock_starts]


def combined_subblocks(entries: list[dict]) -> dict:
    """Sum per-group byte counts for the same chronological sub-blocks."""
    return {metric: [sum(counts) for counts in zip(
                *(e["eval"]["subblocks"][metric] for e in entries), strict=True)]
            for metric in ("raw_bytes", "compressed_bytes")}
