"""Read the three official partitions. Integer IDs preserve parent_asin order; 0 is padding."""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import csv

from .common import BANDS, ratio
from .synthetic import NAME

PARTS = ("train", "valid", "test")


@dataclass(frozen=True, slots=True)
class Product:
    title: str = ""
    description: str = ""
    path: tuple = ()
    cats: frozenset = frozenset()
    brand: str = ""
    price: float = 0.0
    source: str = ""
    store: str = ""


def product(x: dict) -> Product:
    detail = x.get("details") or {}
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except ValueError:
            detail = {}
    candidates = [
        ("brand", x.get("brand")),
        ("details.Brand", detail.get("Brand") if isinstance(detail, dict) else None),
    ]
    source, brand = next(
        (
            (k, v.strip().casefold())
            for k, v in candidates
            if isinstance(v, str)
            and v.strip().casefold() not in ("", "none", "unknown", "n/a", "null")
        ),
        ("", ""),
    )
    path = x.get("categories") or []
    if isinstance(path, str):
        path = [path]
    paths = (
        [p if isinstance(p, list) else [p] for p in path]
        if any(isinstance(p, list) for p in path)
        else [path]
    )
    paths = [tuple(str(s).strip() for s in p if s and str(s).strip()) for p in paths]
    cats = frozenset(p[-1] for p in paths if p)
    d = x.get("description") or ""
    try:
        price = float(x.get("price"))
    except (ValueError, TypeError):
        price = 0
    return Product(
        str(x.get("title") or ""),
        " ".join(map(str, d)) if isinstance(d, list) else str(d),
        tuple(dict.fromkeys(s for p in paths for s in p)),
        cats,
        brand,
        price if math.isfinite(price) and price > 0 else 0,
        source,
        str(x.get("store") or ""),
    )


@dataclass(frozen=True, slots=True)
class Request:
    rid: int
    user: int
    y: int
    t: int
    hist: tuple
    times: tuple
    train: tuple

    def block(self, mode: str) -> set:
        return set({"none": (), "train": self.train, "visible": self.hist}[mode])


def leave_last(users, times):
    """Reference chronological split for already sorted records. Keep supplied partitions in production."""
    if np.any((users[1:] == users[:-1]) & (times[1:] < times[:-1])):
        raise ValueError("time inversion")
    end = np.cumsum(np.bincount(users))[users]
    return np.maximum(0, 3 + np.arange(len(users)) - end)


def global_split(times, cuts=None):
    cuts = np.quantile(times, [0.7, 0.85], method="nearest") if cuts is None else cuts
    if cuts[1] <= cuts[0]:
        raise ValueError("need distinct cutoffs")
    return np.searchsorted(cuts, times, side="right")


def source_file(root, name):
    paths = [p for p in (root / name, root / (name + ".gz")) if p.is_file()]
    if len(paths) > 1:
        raise ValueError("ambiguous input: " + name)
    return paths[0] if paths else None


class Data:
    def __init__(self, root: Path, c: dict, output: Path | None = None):
        cache = output / "reviews.parquet" if output else None
        tables = []
        for j, p in enumerate(() if cache and cache.exists() else PARTS):
            file = source_file(root, f"{NAME}.{p}.csv")
            if file is None:
                raise FileNotFoundError(p)
            tab = csv.read_csv(
                file,
                convert_options=csv.ConvertOptions(
                    column_types={
                        "user_id": pa.string(),
                        "parent_asin": pa.string(),
                        "history": pa.string(),
                        "timestamp": pa.int64(),
                        "rating": pa.float32(),
                    }
                ),
            )
            if "history" not in tab.column_names:
                tab = tab.append_column("history", pa.nulls(len(tab), pa.string()))
            tab = tab.select(["user_id", "parent_asin", "timestamp", "rating", "history"])
            tables.append(tab.append_column("part", pa.array(np.full(len(tab), j, np.int8))))
        if tables:
            table = pa.concat_tables(tables)
            del tables, tab
            if cache:
                tmp = cache.with_suffix(".partial")
                pq.write_table(table, tmp, compression="zstd")
                tmp.replace(cache)
        else:
            table = pq.ParquetFile(cache).read()

        def encode(field, table=table):
            col = table[field]
            if col.null_count or pc.any(pc.equal(col, "")).as_py():
                raise ValueError("missing " + field)
            keys = pc.unique(col)
            keys = pc.take(keys, pc.sort_indices(keys))
            return [""] + keys.to_pylist(), pc.index_in(col, value_set=keys).to_numpy() + 1

        self.keys, i = encode("parent_asin")
        self.users, u = encode("user_id")
        self.n = len(self.keys)
        if table["timestamp"].null_count:
            raise ValueError("missing timestamp")
        t = table["timestamp"].to_numpy()
        part = table["part"].to_numpy()
        idx = np.lexsort((part, t, u))
        self.u, self.i, self.t, self.p = (v[idx] for v in (u, i, t, part))
        self.rating = table["rating"].to_numpy()[idx]
        self.offset = np.r_[0, np.bincount(self.u, minlength=len(self.users)).cumsum()]
        check = Counter()
        check["partition_inversions"] = int(
            ((self.u[1:] == self.u[:-1]) & (self.p[1:] < self.p[:-1])).sum()
        )
        check["timestamp_invalid"] = int(((self.t < 10**11) | (self.t >= 10**13)).sum())
        check["rating_invalid"] = int(
            (~np.isfinite(self.rating) | (self.rating < 1) | (self.rating > 5)).sum()
        )
        check["same_time"] = int(((self.u[1:] == self.u[:-1]) & (self.t[1:] == self.t[:-1])).sum())
        check["duplicate_pairs"] = len(i) - len(np.unique(u.astype("int64") * self.n + i))
        for a in (1, 2):
            check[PARTS[a] + "_user_anomalies"] = int(
                np.sum(np.bincount(u[part == a], minlength=len(self.users))[1:] != 1)
            )
        mapping = {v: k for k, v in enumerate(self.keys) if k}
        for r in np.flatnonzero(self.p == 2):
            raw = table["history"][int(idx[r])].as_py()
            if raw is not None:
                ids = [mapping.get(s, -1) for s in raw.split()]
                check["unmapped_history"] += ids.count(-1)
                check["test_history_mismatch"] += int(
                    ids != self.i[self.offset[self.u[r]] : r].tolist()
                )
        del encode, table, idx
        self.meta = [Product()] * self.n
        seen = set()
        meta = source_file(root, f"meta_{NAME}.jsonl")
        if meta:
            with (gzip.open if meta.suffix == ".gz" else open)(meta, "rt", encoding="utf8") as f:
                for line in f:
                    x = json.loads(line)
                    key = x.get("parent_asin")
                    if not key:
                        check["missing_parent_asin"] += 1
                        continue
                    if key in mapping:
                        k = mapping[key]
                        check["duplicate_metadata"] += int(k in seen)
                        self.meta[k] = product(x)
                        seen.add(k)
        check["missing_metadata"] = self.n - 1 - len(seen)
        self.check = check
        if c["split"] not in ("global", "official"):
            raise ValueError("unknown protocol")
        if c["split"] == "global":
            self.p = global_split(self.t, c.get("cuts"))
        self.freq = self.count(self.p == 0)
        self.slice = np.searchsorted([1, 10, 501], self.freq, side="right")
        if output:
            pq.write_table(
                pa.table(
                    {"parent_asin": self.keys, "id": np.arange(self.n), "train_count": self.freq}
                ),
                output / "catalog.parquet",
            )
            pq.write_table(
                pa.table({"user_id": self.users, "id": np.arange(len(self.users))}),
                output / "users.parquet",
            )

    def count(self, mask):
        return np.bincount(self.i[mask], minlength=self.n)

    def request(self, r: int) -> Request:
        a = self.offset[self.u[r]]
        b = a + np.searchsorted(self.t[a:r], self.t[r])
        return Request(
            int(r),
            int(self.u[r]),
            int(self.i[r]),
            int(self.t[r]),
            tuple(self.i[a:b].tolist()),
            tuple(self.t[a:b].tolist()),
            tuple(self.i[a:b][self.p[a:b] == 0].tolist()),
        )

    def audit(self, compare=False):
        n = self.n - 1
        m = len(self.users) - 1
        stats = dict(
            users=m,
            items=n,
            seen=int((self.freq > 0).sum()),
            reviews=len(self.i),
            mean=round(len(self.i) / m, 2),
            **dict(zip(PARTS, np.bincount(self.p, minlength=3).tolist())),
        )
        test = self.count(self.p == 2)
        slices = {}
        for j, name in enumerate(BANDS):
            mask = self.slice == j
            mask[0] = False
            counts = [mask.sum(), test[mask].sum(), self.freq[mask].sum()]
            slices[name] = dict(
                zip(("items", "targets", "interactions"), counts),
                shares=[ratio(a, b) for a, b in zip(counts, [n, test.sum(), self.freq.sum()])],
            )
        result = dict(
            stats=stats,
            density=(len(self.i) - self.check["duplicate_pairs"]) / (m * n),
            quality=self.check,
            slices=slices,
            brand_sources=Counter(x.source or "missing" for x in self.meta[1:]),
            missing={
                k: sum(not getattr(x, k) for x in self.meta[1:]) / n
                for k in ("brand", "cats", "price", "title", "description", "store")
            },
        )
        if compare:
            ref = dict(zip(stats, [729576, 207649, 207385, 6624441, 9.08, 5165289, 729576, 729576]))
            result["delta"] = {k: stats[k] - v for k, v in ref.items()}
            result["slice_delta"] = {
                k: [slices[k]["items"] - a, slices[k]["targets"] - b]
                for k, a, b in zip(
                    BANDS, [264, 101960, 104639, 786], [1040, 104461, 520888, 103187]
                )
            }
            result["checklist"] = [
                "release / 5-core",
                "parent_asin",
                "deduplication or filters",
                "last_out_w_his",
            ]
        return result
