"""Single-target, full-catalog metrics. A missing rank is encoded as 0."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.stats import hypergeom

from .common import BANDS, ratio
from .rerank import similarity

KS = (10, 20, 50, 100, 300)


def position(ids, target):
    for r, i in enumerate(dict.fromkeys(ids), 1):
        if i == target:
            return r
    return 0


def values(ranks, k):
    r = np.asarray(ranks)
    hit = (r > 0) & (r <= k)
    safe = np.maximum(r, 1)
    return np.stack([hit, hit / np.log2(safe + 1), hit / safe], axis=-1)


def metrics(ranks, ks=KS):
    return {
        f"{key}@{k}": float(v) if len(ranks) else None
        for k in ks
        for key, v in zip(
            ("Recall", "NDCG", "MRR"), values(ranks, k).mean(0) if len(ranks) else [0] * 3
        )
    }


def sliced(ranks, slices):
    total = metrics(ranks)
    out = {}
    for j, name in enumerate((*BANDS, "Low")):
        group = ranks[slices == j if j < 4 else slices < 2]
        m = metrics(group)
        out[name] = dict(
            n=len(group),
            metrics=m,
            contribution={key: (v or 0) * len(group) / len(ranks) for key, v in m.items()},
        )
    for key, v in total.items():
        if not np.isclose(v, sum(out[b]["contribution"][key] for b in BANDS)):
            raise ValueError("slice closure")
    return dict(all=total, slices=out)


def unique_text(fused, text, others, slices):
    result = {}
    for key, mask in [("Low", slices < 2), ("Tail", slices == 1), ("Unseen", slices == 0)]:
        denom = mask & (fused > 0)
        num = denom & (text > 0) & ~np.any(np.asarray(others) > 0, axis=0)
        result[key] = dict(
            numerator=num.sum(), denominator=denom.sum(), share=ratio(num.sum(), denom.sum())
        )
    return result


def change(before, after):
    a, b = np.asarray(before) > 0, np.asarray(after) > 0
    return dict(
        gain=int((~a & b).sum()),
        lost=int((a & ~b).sum()),
        net=int(b.sum() - a.sum()),
        delta=float(b.mean() - a.mean()) if len(a) else None,
        retained=ratio((a & b).sum(), a.sum()),
        loss_rate=ratio((a & ~b).sum(), a.sum()),
    )


def transition(before, after):
    def bins(r):
        return np.searchsorted([3, 10, 20, 50], np.where(r > 0, r, 51))

    a, b = bins(before), bins(after)
    matrix = np.zeros((5, 5), int)
    np.add.at(matrix, (a, b), 1)
    dif = values(after, 20) - values(before, 20)
    return dict(
        matrix=matrix,
        kept=int(((a < 3) & (b < 3)).sum()),
        dropped=int(((a < 3) & (b >= 3)).sum()),
        gained=int(((a >= 3) & (b < 3)).sum()),
        top3_out=int(((a == 0) & (b > 0)).sum()),
        top3_out20=int(((a == 0) & (b >= 3)).sum()),
        retention=ratio(matrix[:3, :3].sum(), matrix[:3].sum()),
        contributions=[dif[a == j].sum(0) / len(a) for j in range(5)],
    )


def entropy(counter):
    p = np.array(list(counter.values())) / max(1, sum(counter.values()))
    return -float(p @ np.log(p))


def diversity(ids, meta, freq):
    cats = Counter()
    brands = Counter()
    p = [meta[i] for i in ids]
    for item in p:
        cats.update(item.cats)
        if item.brand:
            brands[item.brand] += 1
    ils = np.mean([similarity(a, b) for a, b in combinations(p, 2)]) if len(p) > 1 else 0.0
    hot = freq[list(ids)]
    return dict(
        categories=len(cats),
        brands=len(brands),
        brand_entropy=entropy(brands),
        category_entropy=entropy(cats),
        ils=ils,
        ild=1 - ils if len(p) > 1 else 0.0,
        mean_frequency=float(hot.mean()) if len(hot) else 0.0,
        low_share=float((hot < 10).mean()) if len(hot) else 0.0,
    )


def paired(users, diffs, reps, seed, denominator=None):
    """Cluster resampling. Numerator and denominator are recomputed per replicate."""
    if not len(users):
        return None
    _, keys = np.unique(users, return_inverse=True)
    y = np.asarray(diffs, dtype=float).reshape(len(keys), -1)
    den = np.ones(len(keys)) if denominator is None else np.asarray(denominator, float)
    data = np.column_stack([np.bincount(keys, weights=x) for x in (*y.T, den)])
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(reps):
        counts = np.bincount(rng.integers(len(data), size=len(data)), minlength=len(data))
        row = counts @ data
        if row[-1]:
            samples.append(row[:-1] / row[-1])
    return dict(
        n_users=len(data),
        valid=len(samples),
        estimate=y.sum(0) / den.sum() if den.sum() else None,
        ci95=np.quantile(samples, [0.025, 0.975], axis=0) if samples else None,
    )


def popular_audit(d, seed, negatives=999):
    """Independent vectorized reference. Conditional sampling ranks have a hypergeometric law."""
    order = np.lexsort((np.asarray(d.keys[1:]), -d.freq[1:])) + 1
    rank = np.empty(d.n, int)
    rank[order] = np.arange(1, d.n)
    r = rank[d.i[d.p == 2]]
    full = metrics(r)
    pool = len(order)
    if pool <= negatives:
        return full, dict(available=False, reason="insufficient distinct negatives", catalog=pool)
    rng = np.random.default_rng(seed)
    # Equivalent to uniformly drawing a subset of the other positions.
    sampled = 1 + rng.hypergeometric(r - 1, pool - r, negatives)
    ids, cnt = np.unique(r, return_counts=True)
    theory = hypergeom.cdf(9, pool - 1, ids - 1, negatives) @ cnt / len(r)
    return full, dict(
        available=True, negatives=negatives, sampled=metrics(sampled), expected_HR10=theory
    )
