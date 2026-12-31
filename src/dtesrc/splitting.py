"""Choosing how to split a stream into dictionary groups under one total byte budget.

The first splitting method ("greedy split", ROADMAP January) has three parts:

1. **Units and similarity.** Each source is a unit (the largest ones; the rest share one
   unit). A unit's fingerprint is the frequency of hashed byte 4-grams in a sample of its
   records, normalised; similarity is the cosine of two fingerprints. Average-linkage
   agglomerative clustering gives a hierarchy, cut at several group counts.
2. **Cost curves.** For every group of every cut, dictionaries of a ladder of sizes are
   trained on the group's mining records and scored on its records in the tuning sample:
   ``cost[size]`` = compressed bytes (size 0 = no dictionary).
3. **Allocation.** For a budget B, ``allocate`` picks one ladder size per group so that
   the sizes sum to at most B and the total cost is minimal (exact, by dynamic
   programming over the budget in 1 KiB units). The best cut is the one with the lowest
   allocated cost.

All choices use the mining and scoring blocks only; validation is scored once at the end.
"""

from __future__ import annotations

import numpy as np

NGRAM = 4
BINS = 1 << 16
UNIT = 1024


def fingerprint(records: list[bytes]) -> np.ndarray:
    """L2-normalised frequencies of hashed byte 4-grams over ``records`` (within records only)."""
    v = np.zeros(BINS, dtype=np.float64)
    for r in records:
        if len(r) < NGRAM:
            continue
        a = np.frombuffer(r, dtype=np.uint8).astype(np.uint32)
        h = (a[:-3] * 16777619) ^ (a[1:-2] * 65599) ^ (a[2:-1] * 257) ^ a[3:]
        v += np.bincount(h & (BINS - 1), minlength=BINS)
    n = np.linalg.norm(v)
    return v / n if n else v


def average_linkage(sim: np.ndarray) -> list[list[list[int]]]:
    """Agglomerative clustering on a similarity matrix (average linkage).

    Returns the partition at every level: ``levels[k]`` is the partition into k + 1
    clusters (lists of unit indices, sorted), from one cluster up to one cluster per unit.
    Ties merge the pair with the smallest indices first.
    """
    n = len(sim)
    clusters = {i: [i] for i in range(n)}
    s = sim.astype(np.float64).copy()
    np.fill_diagonal(s, -np.inf)
    sizes = {i: 1 for i in range(n)}
    levels = {n: sorted(sorted(c) for c in clusters.values())}
    while len(clusters) > 1:
        keys = sorted(clusters)
        best, pair = -np.inf, None
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                i, j = keys[x], keys[y]
                if s[i, j] > best:
                    best, pair = s[i, j], (i, j)
        i, j = pair
        ni, nj = sizes[i], sizes[j]
        for k in clusters:            # average linkage update into row i
            if k not in (i, j):
                s[i, k] = s[k, i] = (ni * s[i, k] + nj * s[j, k]) / (ni + nj)
        clusters[i] += clusters.pop(j)
        sizes[i] += sizes.pop(j)
        s[j, :] = s[:, j] = -np.inf
        levels[len(clusters)] = sorted(sorted(c) for c in clusters.values())
    return [levels[k] for k in range(1, n + 1)]


def allocate(costs: list[dict[int, int]], budget: int) -> tuple[int, list[int]]:
    """Minimal total cost with one size per group, sizes summing to at most ``budget``.

    ``costs[g]`` maps a size in bytes (multiple of 1 KiB, or 0) to that group's cost.
    Returns (total cost, chosen size per group). Exact dynamic programming over the budget
    in 1 KiB units; ties keep the smaller size.
    """
    cap = budget // UNIT
    INF = float("inf")
    best = [0.0] * (cap + 1)            # best[b]: min cost of the groups so far within b units
    choice: list[list[int]] = []
    for c in costs:
        opts = sorted((s // UNIT, v) for s, v in c.items() if s % UNIT == 0 and s // UNIT <= cap)
        if not opts:
            raise ValueError("a group has no size within the budget")
        new = [INF] * (cap + 1)
        pick = [0] * (cap + 1)
        for b in range(cap + 1):
            for u, v in opts:
                if u > b:
                    break
                t = best[b - u] + v
                if t < new[b]:
                    new[b], pick[b] = t, u
        best = new
        choice.append(pick)
    sizes, b = [], cap
    for pick in reversed(choice):
        sizes.append(pick[b] * UNIT)
        b -= pick[b]
    sizes.reverse()
    return int(best[cap]), sizes


def linkage_tree(sim: np.ndarray) -> list[tuple[int, int]]:
    """The merges of average-linkage clustering, as a binary tree.

    Leaves are units ``0..n-1``; merge ``t`` creates node ``n + t`` from its two children.
    Same merge order as ``average_linkage``.
    """
    n = len(sim)
    s = sim.astype(np.float64).copy()
    np.fill_diagonal(s, -np.inf)
    node = {i: i for i in range(n)}          # active cluster row -> tree node id
    sizes = {i: 1 for i in range(n)}
    merges = []
    while len(node) > 1:
        keys = sorted(node)
        best, pair = -np.inf, None
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                i, j = keys[x], keys[y]
                if s[i, j] > best:
                    best, pair = s[i, j], (i, j)
        i, j = pair
        ni, nj = sizes[i], sizes[j]
        for k in node:
            if k not in (i, j):
                s[i, k] = s[k, i] = (ni * s[i, k] + nj * s[j, k]) / (ni + nj)
        merges.append((node[i], node[j]))
        node[i] = n + len(merges) - 1
        node.pop(j)
        sizes[i] += sizes.pop(j)
        s[j, :] = s[:, j] = -np.inf
    return merges


def tree_members(n: int, merges: list[tuple[int, int]]) -> list[list[int]]:
    """Leaf units under every node (leaves first, then merges in order)."""
    mem = [[i] for i in range(n)]
    for a, b in merges:
        mem.append(sorted(mem[a] + mem[b]))
    return mem


def tree_allocate(n: int, merges: list[tuple[int, int]], costs: list[dict[int, int]],
                  budget: int) -> tuple[int, list[tuple[int, int]]]:
    """Best frontier of the tree and dictionary sizes within ``budget``.

    A frontier is a set of nodes covering every leaf exactly once; each frontier node is one
    group with its own dictionary (or none). ``costs[node]`` maps sizes (multiples of 1 KiB,
    or 0) to that node's cost. For every node: f(b) = min(own cost within b, best split of b
    between its children), computed exactly as min-plus convolutions over the budget in
    1 KiB units. Returns (total cost, [(node, size), ...]) for the root.
    """
    cap = budget // UNIT
    total_nodes = n + len(merges)
    f = [None] * total_nodes
    own_size = [None] * total_nodes
    split_at = [None] * total_nodes
    use_own = [None] * total_nodes
    for v in range(total_nodes):
        opts = sorted((s // UNIT, c) for s, c in costs[v].items() if s % UNIT == 0 and s // UNIT <= cap)
        own = np.full(cap + 1, np.inf)
        osz = np.zeros(cap + 1, dtype=np.int64)
        for u, c in opts:                       # best own size within each budget (ties: smaller size)
            better = own[u:] > c
            own[u:][better] = c
            osz[u:][better] = u
        own_size[v] = osz
        if v < n:
            f[v], use_own[v] = own, np.ones(cap + 1, dtype=bool)
            continue
        a, b = merges[v - n]
        fa, fb = f[a], f[b]
        # conv[x] = min_y fa[y] + fb[x - y]
        mat = fa[:, None] + fb[None, :]          # mat[y, z] costs y + z units
        conv = np.full(cap + 1, np.inf)
        arg = np.zeros(cap + 1, dtype=np.int64)
        for x in range(cap + 1):                 # anti-diagonals of mat
            ys = np.arange(x + 1)
            vals = mat[ys, x - ys]
            k = int(np.argmin(vals))
            conv[x], arg[x] = vals[k], k
        take = own <= conv
        f[v] = np.where(take, own, conv)
        use_own[v], split_at[v] = take, arg
    root = total_nodes - 1
    out = []

    def walk(v: int, x: int) -> None:
        if use_own[v][x]:
            out.append((v, int(own_size[v][x]) * UNIT))
        else:
            a, b = merges[v - n]
            y = int(split_at[v][x])
            walk(a, y)
            walk(b, x - y)

    walk(root, cap)
    return int(f[root][cap]), sorted(out)
