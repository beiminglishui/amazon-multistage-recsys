"""Ranking features and models. Labels are only read by training routines."""

from __future__ import annotations

import zlib
from collections import Counter
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import torch
from torch import nn

from .common import ROUTES, batches, dump
from .data import Request

BASE = [f"{j}_{k}" for j in ROUTES for k in ("score", "rank", "hit")] + [
    "sources",
    "rrf",
    "frequency",
    "band",
    "category_pref",
    "brand_pref",
    "category_match",
    "brand_match",
    "price",
    "missing_price",
    "missing_category",
    "missing_brand",
    "missing_title",
    "length",
    "gap_days",
    "hour",
    "title_length",
]
FINE = BASE + ["rough", "din"]


@dataclass(slots=True)
class Group:
    q: Request
    ids: np.ndarray
    x: np.ndarray

    @property
    def y(self):
        return (self.ids == self.q.y).astype("i")

    def take(self, idx, extra=()):
        cols = [self.x[idx]] + [np.asarray(v)[idx] for v in extra]
        return Group(self.q, self.ids[idx], np.column_stack(cols).astype("f"))


def features(q: Request, routes: dict, fused: dict, index) -> Group:
    ids = np.array(list(fused), "i")
    x = np.zeros((len(ids), len(BASE)), "f")
    meta = index.meta
    cats = Counter()
    brands = Counter()
    for j in q.hist:
        cats.update(meta[j].cats)
        if meta[j].brand:
            brands[meta[j].brand] += 1
    lookup = {i: a for a, i in enumerate(fused)}
    for b, name in enumerate(ROUTES):
        for rank, (i, score) in enumerate(routes[name].items(), 1):
            if i in lookup:
                x[lookup[i], 3 * b : 3 * b + 3] = (score, rank, 1)
    n = len(q.hist)
    gap = (q.t - q.times[-1]) / 86400000 if n else 0
    for row, i in enumerate(fused):
        p = meta[i]
        f = index.freq[i]
        cat = sum(cats[z] for z in p.cats)
        brand = brands[p.brand]
        x[row, 18:] = [
            x[row, 2:18:3].sum(),
            fused[i],
            f,
            int(f > 0) + int(f >= 10) + int(f > 500),
            cat / max(n, 1),
            brand / max(n, 1),
            cat > 0,
            brand > 0,
            np.log1p(p.price),
            not p.price,
            not p.cats,
            not p.brand,
            not p.title,
            n,
            gap,
            q.t // 3600000 % 24,
            len(p.title),
        ]
    return Group(q, ids, x)


def bucket(s: str):
    return 1 + zlib.crc32(s.encode("utf8")) % 4096 if s else 0


class DIN(nn.Module):
    """Candidate-specific local activation. Reuse history embeddings across candidate blocks."""

    def __init__(self, d, c):
        super().__init__()
        self.cfg = c
        dim = c["dim"]
        self.item = nn.Embedding(d.n, dim, padding_idx=0)
        self.user = nn.Embedding(len(d.users), dim, padding_idx=0)
        self.attr = nn.ModuleList(nn.Embedding(4097, dim, padding_idx=0) for _ in range(3))
        codes = [
            [bucket("|".join(sorted(p.cats))), bucket(p.brand), bucket(p.title)] for p in d.meta
        ]
        self.register_buffer("codes", torch.tensor(codes))
        self.register_buffer("seen", torch.zeros(d.n, dtype=torch.bool))
        self.register_buffer("users", torch.zeros(len(d.users), dtype=torch.bool))
        self.local = nn.Sequential(nn.Linear(4 * dim, dim), nn.PReLU(), nn.Linear(dim, 1))
        self.head = nn.Sequential(
            nn.Linear(3 * dim + 4, 2 * dim), nn.PReLU(), nn.Linear(2 * dim, 1)
        )
        self.to(c["device"])

    def represent(self, ids):
        x = self.item(ids * self.seen[ids])
        codes = self.codes[ids if self.cfg["content"] == "all" else ids * self.seen[ids]]
        for j, emb in enumerate(self.attr):
            x = x + emb(codes[..., j])
        return x

    def pool(self, q, h, mask):
        a = q.unsqueeze(2).expand(-1, -1, h.size(1), -1)
        b = h.unsqueeze(1).expand_as(a)
        w = self.local(torch.cat((a, b, a - b, a * b), -1)).squeeze(-1).float()
        valid = mask[:, None, :]
        if self.cfg["softmax"]:
            w = w.masked_fill(~valid, -1e9).softmax(-1)
        w = w.masked_fill(~valid, 0.0)
        return w @ h, w

    def forward(self, ids, hist, users, context, chunk=None, diagnostics=False):
        h = self.represent(hist)
        u = self.user(users * self.users[users])
        values = []
        stats = []
        for j in range(0, ids.size(1), chunk or self.cfg["chunk"]):
            end = j + (chunk or self.cfg["chunk"])
            q = self.represent(ids[:, j:end])
            pooled, w = self.pool(q, h, hist.ne(0))
            if diagnostics:
                stats.append(
                    torch.stack((q.norm(dim=-1), w.abs().sum(-1), pooled.norm(dim=-1)), -1)
                )
            values.append(
                self.head(
                    torch.cat([q, pooled, u[:, None].expand_as(q), context[:, j:end]], -1)
                ).squeeze(-1)
            )
        scores = torch.cat(values, 1)
        return (scores, torch.cat(stats, 1)) if diagnostics else scores

    def tensors(self, groups):
        n = max(len(g.ids) for g in groups)
        b = len(groups)
        L = self.cfg["length"]
        ids = np.zeros((b, n), "int64")
        hist = np.zeros((b, L), "int64")
        ctx = np.zeros((b, n, 4), "f")
        for a, g in enumerate(groups):
            h = g.q.hist[-L:]
            hist[a, : len(h)] = h
            ids[a, : len(g.ids)] = g.ids
            ctx[a, : len(g.ids)] = g.x[:, [22, 23, 32, 33]] / [1, 1, 365, 24]
        return [
            torch.as_tensor(x, device=self.codes.device)
            for x in (ids, hist, [g.q.user for g in groups], ctx)
        ]

    @torch.no_grad()
    def score(self, g: Group, diag=False):
        self.eval()
        if not len(g.ids):
            return (np.array([]), []) if diag else np.array([])
        result = self(*self.tensors([g]), diagnostics=diag)
        if diag:
            return result[0][0].cpu().numpy(), result[1][0].mean(0).cpu().tolist()
        return result[0].cpu().numpy()


def fit_din(d, groups, c, folder):
    model = DIN(d, c)
    file = folder / "din.pt"
    if file.exists():
        model.load_state_dict(torch.load(file, weights_only=True, map_location=c["device"]))
        return model
    groups = [g for g in groups if len(g.ids)]
    device = c["device"]
    amp = c["amp"] and device.startswith("cuda")
    model.users[torch.tensor([g.q.user for g in groups], device=device)] = True
    model.seen[torch.tensor(np.unique(np.concatenate([g.ids for g in groups])), device=device)] = (
        True
    )
    opt = torch.optim.Adam(model.parameters(), 0.002)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    losses = []
    rng = np.random.default_rng(c["seed"])
    for epoch in range(c["epochs"]):
        total = []
        for batch in batches(rng.permutation(len(groups)), min(c["batch"], 16)):
            gs = [groups[a] for a in batch]
            ids, h, u, ctx = model.tensors(gs)
            targets = torch.tensor([g.q.y for g in gs], device=device)[:, None]
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=amp):
                scores = model(ids, h, u, ctx)
                mask = ids != 0
                loss = nn.functional.binary_cross_entropy_with_logits(
                    scores[mask], (ids == targets).float()[mask]
                )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total.append(loss.item())
        losses.append(dict(epoch=epoch, loss=np.mean(total), updates=len(total)))
    dump(folder / "din.json", losses)
    torch.save(model.state_dict(), file)
    return model


def grouped(groups, rank=True):
    """One contiguous block per request. No-positive groups stay in binary training."""
    if len({g.q.rid for g in groups}) != len(groups):
        raise ValueError("duplicate request_id")
    valid = [g for g in groups if len(g.ids) and (not rank or (len(g.ids) > 1 and g.y.any()))]
    if not valid:
        raise ValueError("no trainable groups")
    return (
        np.concatenate([g.x for g in valid]),
        np.concatenate([g.y for g in valid]),
        [len(g.ids) for g in valid],
    )


def fit_tree(groups, c, folder, model="rough", validation=None):
    file = folder / f"{model}.txt"
    if file.exists():
        return lgb.Booster(model_file=str(file))
    rank = model != "rough"
    names = {"rough": BASE, "no_din": FINE[:-1], "rank": FINE}[model]

    def dataset(gs, ref=None):
        X, y, sizes = grouped(gs, rank)
        return lgb.Dataset(
            np.ascontiguousarray(X[:, : len(names)]),
            label=y,
            group=sizes if rank else None,
            feature_name=names,
            reference=ref,
        )

    train = dataset(groups)
    params = dict(
        objective="lambdarank" if rank else "binary",
        metric="ndcg" if rank else "binary_logloss",
        ndcg_eval_at=[20],
        lambdarank_truncation_level=c["truncation"],
        learning_rate=0.08,
        num_threads=c["threads"],
        seed=c["seed"],
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        num_leaves=15,
        min_data_in_leaf=10,
    )
    extra = {}
    if validation:
        extra = dict(
            valid_sets=[dataset(validation, train)],
            callbacks=[lgb.early_stopping(c["early_stop"], verbose=False)],
        )
    tree = lgb.train(params, train, c["trees"], **extra)
    tree.save_model(str(file))
    dump(
        file.with_suffix(".json"),
        dict(
            iterations=tree.current_iteration(),
            importance=dict(zip(names, tree.feature_importance("gain"))),
            requests=len(groups),
            no_positive=sum(not g.y.any() for g in groups),
            no_positive_rate=np.mean([not g.y.any() for g in groups]),
        ),
    )
    return tree


def predict(tree, g):
    return tree.predict(g.x[:, : tree.num_feature()], num_threads=1) if len(g.ids) else np.empty(0)


def top(ids, scores, k):
    return np.lexsort((ids, -np.asarray(scores)))[:k]
