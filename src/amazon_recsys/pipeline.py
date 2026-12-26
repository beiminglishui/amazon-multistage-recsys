"""One common candidate pool. No path adds candidates after fusion."""

from __future__ import annotations

import numpy as np

from .common import timer
from .ranking import features, predict, top
from .rerank import greedy, mmr


def rank_pool(g, rough, models, indices, clock, c, diagnose=False):
    short = g.take(indices, [rough])
    with timer(clock, "fine", c["device"]):
        with timer(clock, "din", c["device"]):
            result = models["din"].score(short, diagnose)
            din, diag = result if diagnose else (result, None)
        scored = short.take(np.arange(len(indices)), [din])
        with timer(clock, "lambda"):
            scores = predict(models["rank"], scored)
            best = top(scored.ids, scores, 50)
            fine = {int(scored.ids[j]): float(scores[j]) for j in best}
    return fine, scored, scores, diag


def stages(q, index, routes, pool, models, c, lam, mode="coarse100", controls=False, clock=None):
    clock = {} if clock is None else clock
    with timer(clock, "features"):
        g = features(q, routes, pool, index)
    with timer(clock, "rough"):
        rough = predict(models["rough"], g)
        keep = top(g.ids, rough, 100)
        orders = {
            "direct": np.arange(len(g.ids)),
            "coarse100": keep,
            "coarse50": keep[:50],
            "rrf100": np.arange(min(100, len(pool))),
            "rrf50": np.arange(min(50, len(pool))),
        }
    fine, scored, scores, diag = rank_pool(g, rough, models, orders[mode], clock, c, controls)
    with timer(clock, "rerank"):
        selected, gains = greedy(fine, index.meta, lam)
    assert set(selected) <= fine.keys() <= set(scored.ids) <= pool.keys()
    lists = {"fine": list(fine), "final": selected}
    if not controls:
        return lists
    trace = dict(
        rough=rough.tolist(),
        fine_ids=scored.ids.tolist(),
        din=scored.x[:, -1].tolist(),
        lambda_scores=scores.tolist(),
        gains=gains,
        diagnostics=diag,
        ms=clock,
    )
    if controls == "validation":
        return lists, trace

    def ranked(v):
        return scored.ids[top(scored.ids, v, 20)].tolist()

    lists.update(
        rough=g.ids[keep].tolist(),
        rank0=list(pool)[:20],
        rank1=g.ids[keep[:20]].tolist(),
        rank2=ranked(scored.x[:, -1]),
        rank3=ranked(predict(models["no_din"], scored)),
        rank4=list(fine)[:20],
        joint_probe=greedy(fine, index.meta, c["probe"])[0],
        category_only=greedy(fine, index.meta, c["probe"], beta=0)[0],
        brand_only=greedy(fine, index.meta, c["probe"], alpha=0)[0],
        resort=greedy(fine, index.meta, lam, resort=True)[0],
        mmr=mmr(fine, index.meta),
    )
    for name, idx in orders.items():
        if name != mode:
            alt, *_ = rank_pool(g, rough, models, idx, {}, c)
            lists[name] = list(alt)[:20]
    return lists, trace
