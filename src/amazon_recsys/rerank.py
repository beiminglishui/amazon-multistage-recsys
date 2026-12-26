"""Monotone coverage with a cardinality bound. Deterministic tie breaks."""

from __future__ import annotations

import heapq
from itertools import combinations

from scipy.special import expit


def tags(p):
    return p.cats, frozenset([p.brand]) if p.brand else frozenset()


def objective(selected, scores, meta, lam, alpha=1.0, beta=1.0):
    if min(lam, alpha, beta) < 0:
        raise ValueError("negative reward")
    c = set()
    b = set()
    s = 0.0
    for i in set(selected):
        x, y = tags(meta[i])
        c.update(x)
        b.update(y)
        s += float(expit(scores[i]))
    return s + lam * (alpha * len(c) + beta * len(b))


def greedy(scores: dict, meta, lam: float, k=20, alpha=1.0, beta=1.0, lazy=True, resort=False):
    if min(lam, alpha, beta) < 0:
        raise ValueError("negative reward")
    cats = set()
    brands = set()
    chosen = []
    log = []
    rel = {i: float(expit(v)) for i, v in scores.items()}

    def entry(i):
        c, b = tags(meta[i])
        gain = rel[i] + lam * (alpha * len(c - cats) + beta * len(b - brands))
        return (-gain, -scores[i], i, len(chosen))

    heap = [entry(i) for i in scores]
    heapq.heapify(heap)
    while heap and len(chosen) < k:
        if lazy:
            gain, _, i, version = heapq.heappop(heap)
            if version < len(chosen):
                heapq.heappush(heap, entry(i))
                continue
        else:
            gain, _, i, _ = min(entry(i) for i in scores if i not in chosen)
            heap.pop()
        c, b = tags(meta[i])
        cats.update(c)
        brands.update(b)
        log.append((i, -gain))
        chosen.append(i)
    if resort:
        chosen.sort(key=lambda i: (-scores[i], i))
    return chosen, log


def exact(scores, meta, lam, k):
    return max(
        combinations(scores, min(k, len(scores))), key=lambda s: objective(s, scores, meta, lam)
    )


def similarity(p, q):
    a, b = tags(p)
    c, d = tags(q)
    return (len(a & c) + len(b & d)) / max(1, len(a | c) + len(b | d))


def mmr(scores, meta, k=20, penalty=0.2):
    chosen = []
    rem = {i: 0.0 for i in scores}
    while rem and len(chosen) < k:
        j = min(rem, key=lambda i: (penalty * rem[i] - float(expit(scores[i])), i))
        chosen.append(j)
        del rem[j]
        for i in rem:
            rem[i] = max(rem[i], similarity(meta[i], meta[j]))
    return chosen
