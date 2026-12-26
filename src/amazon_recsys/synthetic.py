"""Small fixtures for protocol validation, without downloading anything."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

NAME = "Beauty_and_Personal_Care"


def generate(root: Path, seed=11, users=112, items=400):
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    rows = [[], [], []]

    def key(i):
        return f"P{i:05d}"

    for u in range(users):
        n = int(rng.integers(8, 16)) if u else 2
        a = rng.choice(items - 4, size=n, replace=False).tolist()
        if u % 3 == 0:
            a[0] = 0
        if u == 2:
            a[2] = a[1]
        if u < 4:
            a[-1] = items - 1 - u
        for j, i in enumerate(a):
            part = max(0, 3 + j - n)
            days = (j * 120 // n if j < n - 2 else 130 + 10 * part) + u % 5
            if u == 2 and j == 2:
                days = 120 // n + 2
            rows[part].append(
                [
                    f"U{u}",
                    key(i),
                    float(rng.integers(1, 6)),
                    1600000000000 + 86400000 * days,
                    " ".join(map(key, a[:j])),
                ]
            )
    for name, records in zip(("train", "valid", "test"), rows):
        with gzip.open(root / f"{NAME}.{name}.csv.gz", "wt", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["user_id", "parent_asin", "rating", "timestamp", "history"])
            w.writerows(records)
    with gzip.open(root / f"meta_{NAME}.jsonl.gz", "wt", encoding="utf8") as f:
        for i in range(items - 1):
            obj = dict(
                parent_asin=key(i),
                title=f"Care type{i % 23} series{i % 9} variant{i}",
                description=["sample"],
                categories=["Beauty", f"Group{i % 8}", f"Leaf{i % 23}"] if i % 17 else [],
                details={"Brand": f"B{i % 13}"} if i % 5 else {},
                store="Marketplace",
                price=i % 49 + 1 if i % 7 else None,
            )
            print(json.dumps(obj), file=f)
