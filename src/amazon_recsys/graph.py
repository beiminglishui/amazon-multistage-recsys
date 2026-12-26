"""Binary bipartite graph retrieval, with bounded intermediate matrices."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy import sparse as sp

from .common import ordered


def graph(users, items, shape) -> sp.csr_matrix:
    x = sp.csr_matrix((np.ones(len(users), np.float32), (users, items)), shape=shape)
    x.data.fill(1)
    return x


def prune(matrix: sp.csr_matrix, k: int, start=0):
    matrix = matrix.tocsr()
    for row in range(matrix.shape[0]):
        a, b = matrix.indptr[row : row + 2]
        ids = matrix.indices[a:b]
        values = matrix.data[a:b]
        values[ids == row + start] = 0
        if b - a > k:
            order = np.lexsort((ids, -values))
            values[order[k:]] = 0
    matrix.eliminate_zeros()
    return matrix


def similarities(x: sp.csr_matrix, method: str, k: int, block=256, alpha=1.0, beta=0.5):
    """Compute blocks of I×U @ U×I. Remove the diagonal before pruning."""
    u = np.maximum(1, x.getnnz(axis=1)).astype("f")
    d = np.maximum(1, x.getnnz(axis=0)).astype("f")
    if method in ("cf", "iuf"):
        left = x.T.multiply((1 / np.log1p(u)) if method == "iuf" else 1).tocsr()
        left = left.multiply((d**-0.5)[:, None]).tocsr()
        right = x.multiply(d**-0.5).tocsr()
    elif method == "rp3":
        left = x.T.multiply((d**-alpha)[:, None]).tocsr()
        right = x.multiply((u**-alpha)[:, None]).multiply(d**-beta).tocsr()
    else:
        raise ValueError(method)
    return sp.vstack(
        [prune(left[a : a + block] @ right, k, a) for a in range(0, len(d), block)], format="csr"
    )


def swing(x: sp.csr_matrix, k: int, smooth=1.0, cap=0, seed=0) -> sp.csr_matrix:
    """Exact if cap=0. Otherwise sample posting lists, skip pairs sharing only the anchor."""
    if smooth < 0:
        raise ValueError("negative smoothing")
    inv = x.T.tocsr()
    rng = np.random.default_rng(seed)
    vals = []
    cols = []
    indptr = [0]
    for i, (a, b) in enumerate(zip(inv.indptr, inv.indptr[1:])):
        users = inv.indices[a:b]
        scores = Counter()
        if cap and len(users) > cap:
            users = np.sort(rng.choice(users, cap, replace=False))
        if len(users) > 1:
            local = x[users]
            sets = [set(local.indices[start:r]) for start, r in zip(local.indptr, local.indptr[1:])]
            if cap:
                pairs = sp.triu(local @ local.T, k=1, format="coo")
                it = ((p, q) for p, q, n in zip(pairs.row, pairs.col, pairs.data) if n > 1)
            else:
                it = combinations(range(len(users)), 2)
            for p, q in it:
                overlap = sets[p] & sets[q]
                weight = 1 / (smooth + len(overlap))
                for j in overlap:
                    if j != i:
                        scores[j] += weight
        best = ordered(scores, k)
        vals.extend(best.values())
        cols.extend(best)
        indptr.append(len(vals))
    return sp.csr_matrix((np.asarray(vals, "f"), cols, indptr), shape=(x.shape[1],) * 2)


def aggregate(matrix: sp.csr_matrix, history, weights) -> tuple[dict, int]:
    if not history:
        return {}, 0
    rows = matrix[list(history)]
    total = sp.csr_matrix(np.asarray(weights, dtype="f")[None, :]) @ rows
    return dict(zip(total.indices, total.data)), rows.nnz
