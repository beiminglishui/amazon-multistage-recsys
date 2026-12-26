from __future__ import annotations

from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from scipy import sparse as sp

from .common import ROUTES, dump, ordered, seed, timer
from .data import Data, Product, Request
from .graph import aggregate, graph, similarities, swing
from .sasrec import fit_sas
from .text_ann import TextIndex, vectors


def popularity(freq: np.ndarray) -> dict:
    return ordered({i: v for i, v in enumerate(freq) if i and v}, len(freq))


def decay(times, now, days):
    return (
        np.exp2((np.asarray(times, dtype=float) - float(now)) / (86400000 * days))
        if days
        else np.ones(len(times))
    )


class Categories:
    def __init__(self, meta, counts, pop):
        self.meta = meta
        self.pop = pop
        bycat = defaultdict(dict)
        for i in pop:
            for leaf in sorted(meta[i].cats):
                bycat[leaf][i] = counts[i]
        self.lists = {key: ordered(v, len(v)) for key, v in bycat.items()}

    def query(self, hist, weights, k, blocked):
        pref = Counter()
        scores = Counter()
        n = 0
        for i, w in zip(hist, weights):
            for leaf in sorted(self.meta[i].cats):
                pref[leaf] += w
        for leaf, w in pref.items():
            for i, s in islice(self.lists.get(leaf, {}).items(), k + len(blocked)):
                scores[i] += w * s
                n += 1
        out = ordered(scores, k, blocked)
        fallback = []
        if len(out) < k:
            for i in self.pop:
                n += 1
                if i not in out and i not in blocked:
                    out[i] = 0.0
                    fallback.append(i)
                if len(out) >= k:
                    break
        return out, fallback, n, len(scores) + len(fallback)


def fuse(routes: dict, weights: dict, k=60, limit=300, normalized=False) -> dict:
    """Inputs are ordered ID→score maps, hence unique per channel."""
    total = Counter()
    for name, scores in routes.items():
        w = weights.get(name, 0)
        if w <= 0 or not scores:
            continue
        if normalized:
            lo, hi = min(scores.values()), max(scores.values())
        for r, (i, s) in enumerate(scores.items(), 1):
            z = ((s - lo) / (hi - lo) if hi > lo else 1.0) if normalized else 1 / (k + r)
            total[i] += w * z
    return ordered(total, limit)


class Retriever:
    """One snapshot per time block. Global statistics never use a request label."""

    def __init__(self, d: Data, mask: np.ndarray, c: dict, path: Path, controls=False):
        seed(c)
        path.mkdir(exist_ok=True, parents=True)
        self.c = c
        log = {}
        self.log = log
        u, i, t = d.u[mask], d.i[mask], d.t[mask]
        self.until = int(t.max())
        self.freq = d.count(mask)
        self.pop = popularity(self.freq)
        self.meta = [
            p if c["content"] == "all" or self.freq[j] else Product() for j, p in enumerate(d.meta)
        ]
        self.allowed = np.arange(d.n) > 0 if c["content"] == "all" else self.freq > 0
        log.update(
            cutoff=self.until, events=len(t), seen=len(self.pop), catalog=int(self.allowed.sum())
        )
        with timer(log, "category"):
            hot = np.bincount(i, weights=decay(t, self.until, c["half_life_days"]), minlength=d.n)
            self.category = Categories(self.meta, hot, self.pop)
        x = graph(u, i, (len(d.users), d.n))
        self.matrices = {}
        for key in ["iuf", "swing", "rp3"] + (["cf", "p3"] if controls else []):
            file = path / f"{key}.npz"
            with timer(log, key + ("_load" if file.exists() else "_build")):
                if file.exists():
                    m = sp.load_npz(file)
                else:
                    if key == "swing":
                        m = swing(x, c["neighbors"], c["smooth"], c["swing_cap"], c["seed"])
                    else:
                        m = similarities(
                            x,
                            "rp3" if key == "p3" else key,
                            c["neighbors"],
                            c["graph_block"],
                            c["alpha"],
                            0 if key == "p3" else c["beta"],
                        )
                    sp.save_npz(file, m)
                self.matrices[key] = m
        with timer(log, "sas_load" if (path / "sas.pt").exists() else "sas_train", c["device"]):
            self.sas = fit_sas(d, mask, c, path / "sas.pt")
        with timer(
            log,
            "vector_load"
            if ((path.parent if c["content"] == "all" else path) / "vectors.npy").exists()
            else "encode",
            c["device"],
        ):
            self.vec = vectors(self.meta, c, path.parent if c["content"] == "all" else path)
        self.eligible = int(self.sas.known.sum().item())
        self.text = TextIndex(self.vec, self.allowed, c, path, log)
        log["indexed"] = len(self.text.ids)
        log["vector_bytes"] = self.vec.nbytes
        if controls:
            log["ann_recall10"] = self.text.compare()
        log["bytes"] = {p.name: p.stat().st_size for p in path.iterdir() if p.is_file()}
        dump(path / "build.json", log)

    def batch(self, qs: list[Request], deep=False, controls=True):
        c = self.c
        blocked = [q.block(c["filter"]) for q in qs]
        depth = {**c["depths"], "p3": 300, "cf": 300, "pop": 300}
        if deep:
            depth = {name: max(n, c["deep"]) for name, n in depth.items()}
        clock = {}
        with timer(clock, "sas", c["device"]):
            sas = self.sas.search([q.hist for q in qs], depth["sas"], blocked)
        for q, skip, seq in zip(qs, blocked, sas):
            ms = {"sas": clock["sas"] / len(qs)}
            scans = {"sas": self.eligible}
            scored = {"sas": self.eligible}
            weights = decay(q.times, q.t, c["half_life_days"])
            out = {"sas": seq}
            for name, m in self.matrices.items():
                if not controls and name in ("cf", "p3"):
                    continue
                with timer(ms, name):
                    scores, scans[name] = aggregate(m, q.hist, weights)
                    scored[name] = len(scores)
                    out[name] = ordered(scores, depth[name], skip)
            with timer(ms, "text"):
                scores, scans["text"] = self.text.query(q.hist, weights, c["neighbors"])
                scored["text"] = len(scores)
                out["text"] = ordered(scores, depth["text"], skip)
            with timer(ms, "category"):
                out["category"], fallback, scans["category"], scored["category"] = (
                    self.category.query(q.hist, weights, depth["category"], skip)
                )
            if controls and "cf" in self.matrices:
                with timer(ms, "pop"):
                    pool = dict(islice(self.pop.items(), depth["pop"] + len(skip)))
                    scans["pop"] = len(pool)
                    out["pop"] = ordered(pool, depth["pop"], skip)
            yield (
                out,
                dict(
                    ms=ms,
                    scans=scans,
                    scored=scored,
                    fallback=fallback,
                    counts={k: len(v) for k, v in out.items()},
                ),
            )


def truncate(out, c):
    return {k: dict(islice(out[k].items(), c["depths"][k])) for k in ROUTES}
