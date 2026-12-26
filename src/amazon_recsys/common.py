from __future__ import annotations

import hashlib
import json
import random
import time
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import faiss
import numpy as np
import torch

ROUTES = ("iuf", "swing", "rp3", "sas", "text", "category")
BANDS = ("Unseen", "Tail", "Mid", "Head")


def band(n: int) -> str:
    return BANDS[int(n > 0) + int(n >= 10) + int(n > 500)]


def dump(file: Path, obj) -> None:
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, (set, tuple)):
            return list(x)
        raise TypeError(type(x))

    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, default=convert, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(file)


def digest(files) -> str:
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.name.encode())
        with p.open("rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    return h.hexdigest()


def seed(c: dict):
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    torch.set_num_threads(c["threads"])
    faiss.omp_set_num_threads(c["threads"])


def batches(seq, n):
    it = iter(seq)
    while group := list(islice(it, n)):
        yield group


@contextmanager
def timer(log: dict, name: str, device="cpu"):
    def sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    sync()
    t = time.perf_counter()
    yield
    sync()
    log[name] = (time.perf_counter() - t) * 1000


def ordered(scores: dict, k: int, blocked=()) -> dict:
    return dict(
        sorted(
            ((int(i), float(v)) for i, v in scores.items() if i not in blocked),
            key=lambda p: (-p[1], p[0]),
        )[:k]
    )


def ratio(a, b):
    return float(a / b) if b else None
