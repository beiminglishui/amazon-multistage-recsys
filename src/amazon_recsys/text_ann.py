from __future__ import annotations

import faiss
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from .common import timer
from .data import Product


def content(p: Product, fields) -> str:
    safe = {
        "title": p.title,
        "description": p.description,
        "brand": p.brand,
        "categories": " ".join(p.path),
    }
    return " ".join(" ".join(safe[k] for k in fields).split())


def vectors(meta, c, folder):
    file = folder / "vectors.npy"
    if not file.exists():
        texts = [content(p, c["fields"]) for p in meta]
        if c["encoder"] == "hash":
            enc = HashingVectorizer(n_features=256, alternate_sign=False, dtype=np.float32)

            def encode(x):
                return enc.transform(x).toarray()

            dim = 256
        else:
            from sentence_transformers import SentenceTransformer

            enc = SentenceTransformer(c["encoder"], device=c["device"], local_files_only=True)
            enc.eval().requires_grad_(False)

            def encode(x):
                return enc.encode(
                    x, batch_size=c["batch"], normalize_embeddings=True, show_progress_bar=False
                )

            dim = enc.get_sentence_embedding_dimension()
        tmp = file.with_suffix(".tmp")
        a = np.lib.format.open_memmap(tmp, "w+", np.float32, (len(meta), dim))
        for j in range(0, len(meta), c["batch"]):
            batch = texts[j : j + c["batch"]]
            a[j : j + len(batch)] = encode(batch)
            a[j + np.flatnonzero([not t for t in batch])] = 0
        del a
        tmp.replace(file)
    return np.load(file, mmap_mode="r")


class TextIndex:
    """FAISS row labels map through ids, never through raw variant ASIN."""

    def __init__(self, vec, allowed, c, folder, log):
        self.v = vec
        self.cfg = c
        self.ids = np.flatnonzero(allowed & (np.einsum("ij,ij->i", vec, vec) > 0))
        self.lookup = np.full(len(vec), -1)
        self.lookup[self.ids] = np.arange(len(self.ids))
        path = folder / "text.faiss"
        with timer(log, "faiss_load" if path.exists() else "faiss_build"):
            if path.exists():
                self.index = faiss.deserialize_index(np.fromfile(path, dtype="uint8"))
            else:
                d = vec.shape[1]
                if c["ann"] == "hnsw":
                    self.index = faiss.IndexHNSWFlat(d, c["M"], faiss.METRIC_INNER_PRODUCT)
                    self.index.hnsw.efConstruction = c["ef_build"]
                    self.index.hnsw.efSearch = c["ef_search"]
                else:
                    self.index = faiss.IndexFlatIP(d)
                for j in range(0, len(self.ids), 8192):
                    self.index.add(vec[self.ids[j : j + 8192]])
                faiss.serialize_index(self.index).tofile(path)
        if self.index.ntotal != len(self.ids):
            raise ValueError("stale FAISS index")

    def compare(self, k=10):
        if not len(self.ids):
            return None
        flat = faiss.IndexFlatIP(self.v.shape[1])
        for a in range(0, len(self.ids), 8192):
            flat.add(self.v[self.ids[a : a + 8192]])
        q = self.v[self.ids[:128]]
        n = min(k + 1, len(self.ids))
        a, b = (index.search(q, n)[1] for index in (flat, self.index))
        return float(
            np.mean(
                [
                    len(set(x) & set(y) - {j}) / max(1, len(set(x) - {j}))
                    for j, (x, y) in enumerate(zip(a, b))
                ]
            )
        )

    def query(self, hist, weights, k) -> tuple[dict, int]:
        pairs = [(i, w) for i, w in zip(hist, weights) if self.lookup[i] >= 0]
        if not pairs:
            return {}, 0
        scores, rows = self.index.search(self.v[[i for i, w in pairs]], min(len(self.ids), k + 1))
        result = {}
        for (i, w), ss, rr in zip(pairs, scores, rows):
            for s, r in zip(ss, rr):
                if r < 0:
                    continue
                j = int(self.ids[r])
                if i != j:
                    result[j] = result.get(j, 0.0) + w * float(s)
        return result, int(rows.size)
