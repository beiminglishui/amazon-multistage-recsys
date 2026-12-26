"""Stream requests and keep only ranks, coverage bitmaps and paired summaries."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .common import BANDS, ROUTES, batches, dump, ratio, timer
from .metrics import (
    change,
    diversity,
    metrics,
    paired,
    position,
    sliced,
    transition,
    unique_text,
    values,
)
from .pipeline import stages
from .rerank import greedy
from .retrieval import fuse, truncate


def requests(d, rows, index, c, deep=False):
    for chunk in batches(rows, c["batch"]):
        qs = [d.request(i) for i in chunk]
        yield from zip(qs, index.batch(qs, deep))


def choose_weights(d, index, c):
    """Validation-only selection. Keep a separately tuned drop-channel comparison."""
    equal = {name: 1.0 for name in ROUTES}
    prior = dict(zip(ROUTES, c["weights"]))
    grid = [prior, equal, {k: 2 - v / 2 for k, v in prior.items()}]
    outcomes = {key: np.zeros(len(grid)) for key in ("all", *ROUTES)}
    counts = Counter()
    for q, (out, _) in requests(d, np.flatnonzero(d.p == 1), index, c):
        routes = truncate(out, c)
        for key in ROUTES:
            counts[key] += int(0 < position(routes[key], q.y) <= 300)
        for drop, stats in outcomes.items():
            for j, w in enumerate(grid):
                stats[j] += q.y in fuse(routes, {**w, drop: 0}, c["rrf_k"])
    return dict(
        best=max(ROUTES, key=counts.get),
        weights=grid[outcomes["all"].argmax()],
        retuned={name: {**grid[outcomes[name].argmax()], name: 0} for name in ROUTES},
        hits=counts,
        grid=grid,
        validation_hits=outcomes,
    )


def validate(d, index, c, models, choice, out):
    curves = defaultdict(Counter)
    ranks = []
    with gzip.open(out / "validation.jsonl.gz", "wt", encoding="utf8") as log:
        for q, (result, _) in requests(d, np.flatnonzero(d.p == 1), index, c):
            routes = truncate(result, c)
            pool = fuse(routes, choice["weights"], c["rrf_k"])
            lists, trace = stages(q, index, routes, pool, models, c, 0, controls="validation")
            scores = dict(zip(trace["fine_ids"], trace["lambda_scores"]))
            fine = {i: scores[i] for i in lists["fine"]}
            ranks.append(position(routes["sas"], q.y))
            print(json.dumps(dict(rid=q.rid, y=q.y, **trace)), file=log)
            for lam in c["grid"]:
                ids = greedy(fine, index.meta, lam)[0]
                r = position(ids, q.y)
                curves[lam].update(
                    dict(ndcg=values([r], 20)[0, 1], **diversity(ids, index.meta, d.freq))
                )
    if not ranks:
        raise ValueError("empty validation")
    points = [
        dict(lam=k, **{name: v / len(ranks) for name, v in row.items()})
        for k, row in curves.items()
    ]
    bound = curves[0]["ndcg"] / len(ranks) * (1 - c["max_loss"])
    best = max(
        (p for p in points if p["ndcg"] >= bound),
        key=lambda x: (x["categories"] + x["brands"], x["ndcg"], -x["lam"]),
    )
    choice.update(lam=best["lam"], curve=points, sas_validation=metrics(ranks))
    dump(out / "selection.json", choice)


def compare_pairs(ranks, div, users, slices, c, best):
    comparisons = [
        ("fused", best, 300),
        ("fused", "drop_text", 300),
        ("rank4", "direct", 20),
        ("rank4", "rank3", 20),
        ("final", "rank4", 20),
    ]
    report = {}
    for key, mask in [("All", users >= 0)] + [(b, slices == j) for j, b in enumerate(BANDS)]:
        ds = [values(ranks[a][mask], k) - values(ranks[b][mask], k) for a, b, k in comparisons]
        ds.append(div["final"][mask] - div["rank4"][mask])
        report[key] = paired(users[mask], np.column_stack(ds), c["bootstrap"], c["seed"])
    report["columns"] = [
        f"{a}-{b}_{m}@{k}" for a, b, k in comparisons for m in ("R", "NDCG", "MRR")
    ] + ["final-rank4_categories", "final-rank4_brand_entropy"]
    return report


class Evaluation:
    def __init__(self, d, c, choice):
        self.d = d
        self.c = c
        self.choice = choice
        self.rows = np.flatnonzero(d.p == 2)
        n = len(self.rows)
        self.users = np.zeros(n, int)
        self.slices = np.zeros(n, int)
        self.lengths = np.zeros(n, int)
        self.ranks = defaultdict(lambda: np.zeros(n, np.int32))
        self.cover = defaultdict(lambda: np.zeros(d.n, bool))
        self.div = defaultdict(lambda: np.zeros((n, 2)))
        self.totals = defaultdict(Counter)
        self.diversity = defaultdict(Counter)
        self.jac = Counter()
        self.post = np.zeros(n, np.int32)
        self.cursor = 0
        self.cost = Counter()
        self.drift = defaultdict(list)

    def consume(self, rows, index, models, log):
        c = self.c
        w = self.choice["weights"]
        lam = self.choice["lam"]
        drops = {k: [k] for k in ROUTES}
        drops.update({"+".join(pair): pair for pair in c["joint_drop"]})
        for q, (retrieved, detail) in requests(self.d, rows, index, c, True):
            a = self.cursor
            self.cursor += 1
            if c["split"] == "global" and index.until >= q.t:
                raise ValueError("global time leakage")
            self.users[a] = q.user
            self.slices[a] = self.d.slice[q.y]
            self.lengths[a] = len(q.hist)
            routes = truncate(retrieved, c)
            ms = {}
            with timer(ms, "rrf"):
                pool = fuse(routes, w, c["rrf_k"])
            lists, trace = stages(q, index, routes, pool, models, c, lam, controls=True, clock=ms)
            for key in (
                "final",
                "rank4",
                "mmr",
                "category_only",
                "brand_only",
                "resort",
                "joint_probe",
            ):
                row = diversity(lists[key], index.meta, self.d.freq)
                self.diversity[key].update(row)
                if key in ("final", "rank4"):
                    self.div[key][a] = [row["categories"], row["brand_entropy"]]
            lists.update(
                routes,
                fused=pool,
                equal=fuse(routes, dict.fromkeys(ROUTES, 1.0), c["rrf_k"]),
                normalized=fuse(routes, w, c["rrf_k"], normalized=True),
            )
            for key in ("pop", "cf", "p3"):
                lists[key] = list(retrieved[key])[:300]
            for key in ROUTES:
                lists["deep_" + key] = retrieved[key]
            budget = {
                name: dict(list(v.items())[: c["budget"] // len(ROUTES)])
                for name, v in routes.items()
            }
            with timer(ms, "budget_fusion"):
                lists["budget"] = fuse(budget, w, c["rrf_k"])
            for key in ROUTES:
                lists["budget_" + key] = list(retrieved[key])[: c["budget"]]
            for name, drop in drops.items():
                with timer(ms, "refuse_" + name):
                    lists["drop_" + name] = fuse(
                        routes, {**w, **dict.fromkeys(drop, 0)}, c["rrf_k"]
                    )
                if name in ROUTES:
                    lists["retuned_" + name] = fuse(
                        routes, self.choice["retuned"][name], c["rrf_k"]
                    )
                self.cost[name] += (
                    ms["refuse_" + name] - ms["rrf"] - sum(detail["ms"][k] for k in drop)
                )
            for key, ids in lists.items():
                self.ranks[key][a] = position(ids, q.y)
                self.cover[key][list(ids)] = True
                self.totals[key].update(dict(size=len(ids), empty=int(not len(ids))))
            for x, y in combinations(ROUTES, 2):
                left, right = routes[x].keys(), routes[y].keys()
                self.jac[x, y] += len(left & right) / max(1, len(left | right))
            for key in ROUTES:
                self.totals[key].update(
                    dict(
                        ms=detail["ms"][key],
                        scans=detail["scans"][key],
                        scored=detail["scored"][key],
                    )
                )
            self.totals["fused"].update(
                dict(
                    raw=sum(map(len, routes.values())),
                    unique=len(set().union(*routes.values())),
                    fusion_ms=ms["rrf"],
                )
            )
            post = lists["final"] + [i for i in lists["fine"] if i not in lists["final"]]
            self.post[a] = position(post, q.y)
            self.totals["budget"].update(
                dict(
                    raw=sum(map(len, budget.values())),
                    unique=len(set().union(*budget.values())),
                    fusion_ms=ms["budget_fusion"],
                )
            )
            self.totals["category"]["fallback"] += sum(
                i in routes["category"] for i in detail["fallback"]
            )
            if trace["din"]:
                self.drift[str(np.searchsorted([3, 10], len(q.hist)))].append(
                    [np.mean(trace["din"]), *trace["diagnostics"]]
                )
            record = dict(
                rid=q.rid,
                user=q.user,
                target=q.y,
                post_rank=int(self.post[a]),
                t=q.t,
                history=q.hist,
                until=index.until,
                routes={k: list(v.items()) for k, v in routes.items()},
                retrieval=detail,
                pool=list(pool.items()),
                ranks={k: int(v[a]) for k, v in self.ranks.items()},
                stages={k: lists[k] for k in ("rough", "fine", "rank4", "final")},
                **trace,
            )
            print(json.dumps(record, separators=(",", ":")), file=log)

    def report(self):
        r = self.ranks
        s = self.slices
        n = self.cursor
        d = self.d
        c = self.c
        if n != len(self.rows) or not n:
            raise ValueError("incomplete evaluation")
        for key in ROUTES:
            r[key][r[key] > 300] = 0
        hit = {k: r[k] > 0 for k in ROUTES}
        num = sum(hit.values())
        comp = {}
        for k in ROUTES:
            only = hit[k] & (num == 1)
            comp[k] = dict(
                unique=only.sum(),
                unique_share=ratio(only.sum(), hit[k].sum()),
                low_unique=(only & (s < 2)).sum(),
                by_slice={b: (only & (s == j)).sum() for j, b in enumerate(BANDS)},
            )
        jac = np.eye(6)
        over = np.eye(6)
        for (x, y), v in self.jac.items():
            i, j = ROUTES.index(x), ROUTES.index(y)
            jac[i, j] = jac[j, i] = v / n
            over[i, j] = over[j, i] = (hit[x] & hit[y]).sum() / max(1, (hit[x] | hit[y]).sum())
        low = d.freq < 10
        low[0] = False
        summary = {
            k: dict(
                **{name: v / n for name, v in self.totals[k].items()},
                coverage=mask.sum() / (d.n - 1),
                low_coverage=ratio((mask & low).sum(), low.sum()),
            )
            for k, mask in self.cover.items()
        }

        def delta(a, b):
            return dict(
                all=change(r[a], r[b]),
                **{key: change(r[a][s == j], r[b][s == j]) for j, key in enumerate(BANDS)},
                coverage=summary[b]["coverage"] - summary[a]["coverage"],
                empty=summary[b]["empty"] - summary[a]["empty"],
            )

        ablation = {k: delta("fused", k) for k in r if k.startswith(("drop_", "retuned_"))}
        for name, v in self.cost.items():
            ablation["drop_" + name]["estimated_delta_ms"] = v / n
        lost = (r["direct"] > 0) & (r["rough"] == 0)
        retention = paired(self.users, (r["rough"] > 0), c["bootstrap"], c["seed"], r["fused"] > 0)
        low_hits = (s < 2) & (r["fused"] > 0)
        text_ci = paired(
            self.users, low_hits & hit["text"] & (num == 1), c["bootstrap"], c["seed"], low_hits
        )
        history = np.searchsorted([3, 10], self.lengths)
        return dict(
            n=n,
            metrics={k: sliced(v, s) for k, v in r.items()},
            summary=summary,
            text=unique_text(r["fused"], r["text"], [r[k] for k in ROUTES if k != "text"], s),
            complementarity=comp,
            candidate_jaccard=jac,
            hit_jaccard=over,
            ablation=ablation,
            funnel={
                b: delta(a, b)
                for a, b in [
                    ("fused", "rough"),
                    ("rough", "fine"),
                    ("fine", "rank4"),
                    ("fine", "final"),
                ]
            },
            direct_deleted=lost.sum(),
            direct_deleted_by_slice={b: (lost & (s == j)).sum() for j, b in enumerate(BANDS)},
            compression=1 - summary["rough"]["size"] / max(1, summary["fused"]["size"]),
            diversity={
                k: {key: v / n for key, v in row.items()} for k, row in self.diversity.items()
            },
            transition=transition(r["fine"], self.post),
            sas_by_length={
                k: metrics(r["sas"][history == j]) for j, k in enumerate(("0-3", "4-10", "11+"))
            },
            activation={k: np.mean(v, axis=0) for k, v in self.drift.items()},
            bootstrap=compare_pairs(r, self.div, self.users, s, c, self.choice["best"]),
            rough_ci=retention,
            text_ci=text_ci,
        )
