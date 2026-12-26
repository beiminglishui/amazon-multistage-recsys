"""Expanding windows with an extra cold-start window for supervised features."""

from __future__ import annotations

import json

import numpy as np

from .common import batches, dump, seed
from .ranking import Group, features, fit_din, fit_tree, predict, top
from .retrieval import ROUTES, Retriever, fuse, truncate


def windows(d, c):
    train = np.flatnonzero(d.p == 0)
    cuts = np.unique(
        np.quantile(d.t[train], np.arange(1, c["folds"]) / c["folds"], method="nearest")
    )
    for j, start in enumerate(cuts):
        end = cuts[j + 1] if j + 1 < len(cuts) else d.t[train].max() + 1
        rows = train[(d.t[train] >= start) & (d.t[train] < end)]
        rows = rows[d.u[rows] == d.u[np.maximum(rows - 1, 0)]]
        rows = rows[d.t[d.offset[d.u[rows]]] < d.t[rows]]
        if c["prefix_cap"] and len(rows) > c["prefix_cap"]:
            rows = np.random.default_rng(c["seed"] + j).choice(rows, c["prefix_cap"], replace=False)
        past = (d.p == 0) & (d.t < start)
        if len(rows) and past.any():
            yield j + 1, past, rows[np.argsort(d.t[rows], kind="stable")]


def verify(q, index_until, model_until):
    if max(index_until, model_until, *q.times) >= q.t:
        raise ValueError("future feature")
    if len(q.times) != len(q.hist):
        raise ValueError("history misalignment")


def save_groups(file, groups):
    tmp = file.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        rid=[g.q.rid for g in groups],
        sizes=[len(g.ids) for g in groups],
        ids=np.concatenate([g.ids for g in groups]),
        x=np.concatenate([g.x for g in groups]),
    )
    tmp.replace(file)


def load_groups(d, file):
    with np.load(file) as z:
        offsets = np.r_[0, z["sizes"].cumsum()]
        ids = z["ids"]
        x = z["x"]
        return [
            Group(d.request(r), ids[a:b], x[a:b]) for r, a, b in zip(z["rid"], offsets, offsets[1:])
        ]


def train(d, c, out):
    raw = []
    fine = []
    log = []
    # Weights are fixed a priori during OOF. No validation/test labels enter the windows.
    weights = dict(zip(ROUTES, c["weights"]))
    for j, past, rows in windows(d, c):
        folder = out / f"W{j}"
        folder.mkdir(exist_ok=True, parents=True)
        status = folder / "window.json"
        if status.exists():
            raw.extend(load_groups(d, folder / "raw.npz"))
            if (folder / "fine.npz").exists():
                fine.extend(load_groups(d, folder / "fine.npz"))
            log.append(json.loads(status.read_text()))
            continue
        print("OOF", j, len(rows), flush=True)
        index = Retriever(d, past, c, folder)
        ready = any(g.y.any() for g in raw)
        until = max((g.q.t for g in raw), default=-1)
        if ready:
            seed(c)
            rough = fit_tree(raw, c, folder)
            din = fit_din(d, raw, c, folder)
        current = []
        stack = []
        for part in batches(rows, c["batch"]):
            qs = [d.request(r) for r in part]
            for q, (routes, _) in zip(qs, index.batch(qs)):
                verify(q, index.until, until)
                routes = truncate(routes, c)
                g = features(q, routes, fuse(routes, weights, c["rrf_k"]), index)
                current.append(g)
                if ready:
                    a = predict(rough, g)
                    keep = top(g.ids, a, 100)
                    short = g.take(keep, [a])
                    stack.append(short.take(np.arange(len(keep)), [din.score(short)]))
        dump(
            folder / "requests.json",
            [
                dict(
                    rid=g.q.rid,
                    user=g.q.user,
                    target=g.q.y,
                    timestamp=g.q.t,
                    history=g.q.hist,
                    times=g.q.times,
                )
                for g in current
            ],
        )
        save_groups(folder / "raw.npz", current)
        if stack:
            save_groups(folder / "fine.npz", stack)
            fine.extend(stack)
        detail = dict(
            window=j,
            snapshot=index.until,
            upstream_labels_until=until,
            from_time=int(d.t[rows].min()),
            to_time=int(d.t[rows].max()),
            requests=len(rows),
            fine=len(stack),
            warmup=not ready,
            content=c["content"],
            index=index.log["indexed"],
            din_mean=float(np.concatenate([g.x[:, -1] for g in stack]).mean())
            if any(len(g.ids) for g in stack)
            else None,
        )
        dump(status, detail)
        log.append(detail)
        raw.extend(current)
        del index
        if ready:
            del rough, din
    dump(out / "oof.json", log)
    folder = out / "final"
    folder.mkdir(exist_ok=True, parents=True)
    # Use the most recent complete timestamp block as inner validation.
    times = np.unique([g.q.t for g in fine])
    if len(times) < 2:
        raise ValueError("insufficient OOF data; extend warm-up or add windows")
    cut = times[int(0.8 * len(times))]
    fit = [g for g in fine if g.q.t < cut]
    valid = [g for g in fine if g.q.t >= cut]
    if not any(g.y.any() for g in valid):
        fit = fine
        valid = None
    seed(c)
    models = {"rough": fit_tree(raw, c, folder), "din": fit_din(d, raw, c, folder)}
    for name in ("no_din", "rank"):
        models[name] = fit_tree(fit, c, folder, name, valid)
    dump(
        folder / "training.json",
        dict(
            fine_training=len(fit),
            inner_validation=len(valid or []),
            split=cut,
            max_label=max(g.q.t for g in raw),
            rank_max=max(g.q.t for g in fit),
            skipped_warmup=len(raw) - len(fine),
        ),
    )
    return models
