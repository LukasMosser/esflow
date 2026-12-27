"""Parameter maps and localization on Cartesian grids or connected systems."""

from heapq import heappop, heappush
from itertools import count
from math import dist, exp, inf, isfinite

from ._native import taper


def bounded(x, low, high):
    """Map a latent log-odds coordinate to finite physical bounds."""
    if not all(map(isfinite, (x, low, high))) or not low < high:
        raise ValueError("invalid bounds")
    u = exp(-abs(x))
    t = 1 / (1 + u) if x >= 0 else u / (1 + u)
    return (1 - t) * low + t * high


def spatial(parameters, observations, ranges):
    """Gaspari–Cohn weights by anisotropic Euclidean distance."""
    if not ranges or any(not isfinite(v) or v <= 0 for v in ranges):
        raise ValueError("invalid ranges")

    def convert(x):
        return tuple(v / r for v, r in zip(x, ranges, strict=True))

    probes = list(map(convert, observations))
    return [[taper(dist(p, q), 1.0) for q in probes] for p in map(convert, parameters)]


def connectivity(parameters, observations, edges, scale):
    """Undirected shortest-path distances. Disconnected pairs have zero weight.

    Edge costs and scale must be expressed in the same effective distance units.
    Nodes can represent cells, perforations, wells or surface junctions.
    """
    taper(0.0, scale)
    adj = {v: [] for v in [*parameters, *observations]}
    for a, b, w in edges:
        if not isfinite(w) or w < 0:
            raise ValueError("invalid edge distance")
        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, []).append((a, w))
    result = [[] for _ in parameters]
    seq = count()
    for start in observations:
        best = {start: 0.0}
        queue = [(0.0, next(seq), start)]
        while queue:
            d, _, v = heappop(queue)
            if d > best[v]:
                continue
            for u, w in adj[v]:
                if d + w < min(2 * scale, best.get(u, inf)):
                    best[u] = d + w
                    heappush(queue, (d + w, next(seq), u))
        for row, p in zip(result, parameters):
            row.append(taper(best[p], scale) if p in best else 0.0)
    return result
