"""Causal next-item prediction with chronological negative pools."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import batches


class SASRec(nn.Module):
    def __init__(self, n: int, c: dict):
        super().__init__()
        self.c = c
        d = c["dim"]
        self.emb = nn.Embedding(n, d, padding_idx=0)
        self.pos = nn.Embedding(c["length"], d)
        layer = nn.TransformerEncoderLayer(
            d, c["heads"], 4 * d, 0.1, batch_first=True, norm_first=True
        )
        self.net = nn.TransformerEncoder(
            layer, c["layers"], nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.register_buffer("known", torch.zeros(n, dtype=torch.bool))
        self.to(c["device"])

    def forward(self, ids: torch.Tensor):
        L = ids.size(1)
        steps = torch.arange(L, device=ids.device)
        mask = ids.eq(0)
        # Right padding and one harmless key for an empty row.
        pad = mask.clone()
        pad[:, 0] = False
        out = self.net(
            self.emb(ids) + self.pos(steps), mask=steps[:, None] < steps, src_key_padding_mask=pad
        )
        return out.masked_fill(mask.unsqueeze(-1), 0)

    def encode(self, seqs):
        size = self.c["length"]
        x = np.zeros((len(seqs), size), np.int64)
        for row, h in enumerate(seqs):
            h = h[-size:]
            x[row, : len(h)] = h
        ids = torch.as_tensor(x, device=self.known.device)
        ids = ids.masked_fill(~self.known[ids], 0)
        # Compact unknowns before assigning positions.
        idx = torch.argsort((ids == 0).int(), stable=True)
        ids = ids.gather(1, idx)
        end = (ids.ne(0).sum(1) - 1).clamp(min=0)
        return self(ids)[torch.arange(len(ids), device=ids.device), end]

    @torch.no_grad()
    def search(self, seqs, k: int, blocked=None):
        """Blockwise stable top-k; ties go to ascending item ID."""
        self.eval()
        device = self.known.device
        h = self.encode(seqs)
        ids = torch.where(self.known)[0]
        best = torch.empty((len(seqs), 0), device=device)
        keys = best.long()
        for sub in ids.split(self.c["item_block"]):
            scores = h @ self.emb(sub).T
            if blocked:
                for row, skip in enumerate(blocked):
                    if skip:
                        scores[
                            row, torch.isin(sub, torch.tensor(list(skip), device=device))
                        ] = -torch.inf
            scores = torch.cat((best, scores), 1)
            keys = torch.cat((keys, sub.expand(len(seqs), -1)), 1)
            order = torch.argsort(scores, descending=True, stable=True)[:, :k]
            best = scores.gather(1, order)
            keys = keys.gather(1, order)
        return [
            {i: v for i, v in zip(ii, ss) if np.isfinite(v)} if active else {}
            for ii, ss, active in zip(keys.tolist(), best.tolist(), h.abs().sum(1).ne(0).tolist())
        ]


def fit_sas(data, mask, c: dict, path) -> SASRec:
    model = SASRec(data.n, c)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=c["device"], weights_only=True))
        return model
    rows = np.flatnonzero(mask)
    t = data.t[rows]
    i = data.i[rows]
    model.known[torch.as_tensor(np.unique(i), device=c["device"])] = True
    order = rows[np.argsort(t, kind="stable")]
    ts = data.t[order]
    rng = np.random.default_rng(c["seed"])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    touched = np.zeros(data.n, dtype=bool)
    history = []
    for epoch in range(c["epochs"]):
        losses = []
        for batch in batches(rng.permutation(rows), c["batch"]):
            seqs = []
            pos = []
            neg = []
            for r in batch:
                q = data.request(r)
                if not q.hist:
                    continue
                # Sample by past frequency only. No rejection using future user positives.
                bound = np.searchsorted(ts, q.t)
                for _ in range(12):
                    j = int(data.i[order[rng.integers(bound)]])
                    if j != q.y:
                        break
                else:
                    continue
                seqs.append(q.hist)
                pos.append(q.y)
                neg.append(j)
            if not seqs:
                continue
            touched[pos + neg] = True
            for seq in seqs:
                touched[list(seq[-c["length"] :])] = True
            h = model.encode(seqs)
            a, b = [(h * model.emb(torch.tensor(x, device=h.device))).sum(1) for x in (pos, neg)]
            loss = {
                "bce": lambda: (F.softplus(-a) + F.softplus(b)).mean(),
                "bpr": lambda: F.softplus(b - a).mean(),
            }[c["loss"]]()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(loss.detach().item())
        history.append(
            dict(epoch=epoch, updates=len(losses), loss=np.mean(losses) if losses else None)
        )
    from .common import dump

    dump(path.with_suffix(".json"), history)
    model.known.copy_(torch.as_tensor(touched, device=c["device"]))
    torch.save(model.state_dict(), path)
    return model
