"""Several dictionaries for one stream: group records by source, one dictionary per group.

A *grouping* maps every record to a group through a key of its source:

- ``source``: the source itself;
- ``host``: the first path component of the source (``<host>/<log type>`` corpora);
- ``type``: the last path component (the log file or stream name, across hosts).

``<key>:<n>`` keeps the n-1 keys with the most training-block bytes as groups of their
own and puts all other keys into one shared group; plain ``<key>`` makes every key a
group. Keys that do not occur in the training block go to the shared group, or to the
largest group when there is none. The groups are fixed from the mining block, so the
routing is known before the evaluated data arrive.
"""

from __future__ import annotations

from collections import Counter

KEYS = {
    "source": lambda s: s,
    "host": lambda s: s.split("/", 1)[0],
    "type": lambda s: s.rsplit("/", 1)[-1],
}
REST = "*rest*"


def parse(spec: str) -> tuple[str, int | None]:
    key, _, n = spec.partition(":")
    if key not in KEYS:
        raise ValueError(f"unknown grouping key {key!r} (one of {sorted(KEYS)})")
    if n and int(n) < 1:
        raise ValueError("group count must be at least 1")
    return key, (int(n) if n else None)


class Grouping:
    """Groups by descending training bytes; ``of(source)`` gives a record's group index."""

    def __init__(self, spec: str, source_bytes: Counter[str]):
        self.spec = spec
        key, n = parse(spec)
        self._key = KEYS[key]
        kb: Counter[str] = Counter()
        for s, b in source_bytes.items():
            kb[self._key(s)] += b
        ranked = [k for k, _ in sorted(kb.items(), key=lambda kv: (-kv[1], kv[0]))]
        if n is None or n >= len(ranked):
            own, rest = ranked, []
        elif n == 1:
            own, rest = [], ranked
        else:
            own, rest = ranked[:n - 1], ranked[n - 1:]
        self.names = own + ([REST] if rest else [])
        self.members = [[k] for k in own] + ([rest] if rest else [])
        self.bytes = [kb[k] for k in own] + ([sum(kb[k] for k in rest)] if rest else [])
        self._index = {k: i for i, ks in enumerate(self.members) for k in ks}
        self._fallback = len(self.names) - 1 if rest else 0   # shared group, else the largest

    def __len__(self) -> int:
        return len(self.names)

    def of(self, source: str) -> int:
        return self._index.get(self._key(source), self._fallback)


def split_budget(total: int, weights: list[int], floor: int = 1024) -> list[int]:
    """Sizes summing to ``total``, proportional to ``weights``, none below ``floor``.

    Groups that would fall below the floor get the floor; the rest of the budget is
    shared in proportion among the others (repeated until stable). Leftover bytes from
    rounding down go to the largest group.
    """
    g = len(weights)
    if g * floor > total:
        raise ValueError(f"{g} groups do not fit {total} bytes with a {floor}-byte floor")
    fixed: set[int] = set()
    while True:
        free = total - floor * len(fixed)
        w = sum(weights[i] for i in range(g) if i not in fixed)
        sizes = [floor if i in fixed else (free * weights[i] // w if w else free // (g - len(fixed)))
                 for i in range(g)]
        low = {i for i in range(g) if i not in fixed and sizes[i] < floor}
        if not low:
            break
        fixed |= low
    big = max(range(g), key=lambda i: (weights[i], -i))
    sizes[big] += total - sum(sizes)
    return sizes
