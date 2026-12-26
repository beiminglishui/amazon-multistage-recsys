import gzip
import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
import torch
from scipy.special import expit

from amazon_recsys.cli import execute
from amazon_recsys.data import Product
from amazon_recsys.metrics import diversity, transition
from amazon_recsys.ranking import DIN, Group, grouped, top
from amazon_recsys.rerank import exact, greedy, mmr, objective
from amazon_recsys.training import load_groups, train


@pytest.mark.parametrize("softmax", [True, False])
def test_pool_mask(d, c, softmax):
    c["softmax"] = softmax
    m = DIN(d, c)
    q = torch.randn(2, 3, c["dim"])
    h = torch.randn(2, 4, c["dim"])
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    a, w = m.pool(q, h, mask)
    h[:, 2:] += 40
    torch.testing.assert_close(a, m.pool(q, h, mask)[0])
    assert torch.isfinite(a).all() and not a[1].any() and not w[:, :, 2:].any()
    assert m.local[0].in_features == 4 * c["dim"]
    if softmax:
        torch.testing.assert_close(w[0].sum(-1), torch.ones(3))


def test_din_chunks(d, c):
    m = DIN(d, c)
    m.seen[1:] = True
    ids = torch.tensor([[1, 2, 3]])
    h = torch.tensor([[2, 4, 0]])
    u = torch.tensor([2])
    ctx = torch.ones(1, 3, 4)
    a = m(ids, h, u, ctx)
    torch.testing.assert_close(a, m(ids, h, u, ctx, 1), atol=1e-6, rtol=1e-5)
    a.sum().backward()
    assert m.local[0].weight.grad.abs().sum() > 0


def test_grouping(d):
    q = replace(d.request(10), y=1)
    gs = [
        Group(replace(q, rid=j), np.array(ids), np.zeros((len(ids), 4)))
        for j, ids in enumerate([[1, 3], [2, 4], [5, 1, 2]])
    ]
    X, y, groups = grouped(gs)
    assert groups == [2, 3] and y.tolist() == [1, 0, 0, 1, 0]
    assert grouped(gs, False)[2] == [2, 2, 3]
    with pytest.raises(ValueError):
        grouped(gs + gs)


def test_order():
    assert list(top(np.array([7, 3, 1]), [2, 2, 1], 3)) == [1, 0, 2]


S = {1: -0.4, 2: 0.8, 3: 0.8, 4: 0.3, 5: -2.0}
P = [
    Product(),
    Product(cats=frozenset(["a", "b"])),
    Product(brand="x", cats=frozenset("c")),
    Product(brand="x", cats=frozenset("c")),
    Product(brand="y"),
    Product(),
]


def test_objective():
    assert objective([], S, P, 0.5) == 0
    assert objective([2, 3], S, P, 0.5) == pytest.approx(2 * expit(0.8) + 1.0)
    with pytest.raises(ValueError):
        greedy(S, P, -1)


def test_submodular():
    def f(s):
        return objective(s, S, P, 0.2)

    for k in range(5):
        for b in combinations(S, k):
            a = b[:1]
            for i in S.keys() - set(b):
                assert f(a + (i,)) - f(a) + 1e-10 >= f(b + (i,)) - f(b) >= 0


@pytest.mark.parametrize("lam", [0, 0.1, 0.5, 1, 2])
def test_lazy(lam):
    out, log = greedy(S, P, lam, 3)
    assert (out, log) == greedy(S, P, lam, 3, lazy=False)
    if not lam:
        assert out == [2, 3, 4]
    for j, (i, gain) in enumerate(log):
        assert gain == pytest.approx(
            objective(out[: j + 1], S, P, lam) - objective(out[:j], S, P, lam)
        )
    optimum = objective(exact(S, P, lam, 3), S, P, lam)
    assert objective(out, S, P, lam) >= (1 - 1 / np.e) * optimum


def test_short():
    assert greedy({}, P, 1) == ([], [])
    assert set(mmr(S, P)) == set(greedy(S, P, 0.1)[0]) == set(S)


def test_missing():
    d = diversity([1, 2, 4, 5], P, np.arange(6))
    assert d["categories"] == 3 and d["brand_entropy"] == pytest.approx(np.log(2))
    assert diversity([], P, np.arange(6))["ild"] == 0
    assert objective([5], S, P, 1) == expit(S[5])


def test_transition():
    t = transition(np.array([1, 2, 8, 23, 0]), np.array([25, 7, 3, 1, 0]))
    assert t["kept"] == 2 and t["dropped"] == t["gained"] == 1 and t["top3_out"] == 2
    assert t["retention"] == pytest.approx(2 / 3)
    assert t["matrix"].sum() == 5 and t["matrix"][3, 0] == 1


def test_full_chain(tmp_path, c):
    from amazon_recsys.data import Data

    c.update(bootstrap=20, bench=3, warmup=1)
    root = tmp_path / "raw"
    execute("demo", root, tmp_path, c, True)

    def read(name):
        return json.loads((tmp_path / name).read_text(encoding="utf8"))

    ev = read("evaluation.json")
    with gzip.open(tmp_path / "requests.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    assert len(rows) == ev["n"] == 112
    assert any(not r["ranks"]["fused"] for r in rows)
    assert any(
        [len(r["pool"]), *[len(r["stages"][k]) for k in ("rough", "fine", "final")]]
        == [300, 100, 50, 20]
        for r in rows
    )
    for r in rows:
        stages = r["stages"]
        assert set(stages["fine"]) <= set(stages["rough"]) <= set(dict(r["pool"]))
        assert set(stages["rank4"]) | set(stages["final"]) <= set(stages["fine"])
        assert all(
            i in set().union(*(dict(v) for v in r["routes"].values())) for i, _ in r["pool"][:2]
        )
        assert len(r["din"]) == len(stages["rough"])
    assert ev["direct_deleted"] == sum(
        bool(r["ranks"]["direct"]) and not r["ranks"]["rough"] for r in rows
    )
    assert ev["funnel"]["rough"]["all"]["retained"] == pytest.approx(
        sum(bool(r["ranks"]["rough"]) for r in rows) / sum(bool(r["ranks"]["fused"]) for r in rows)
    )
    assert read("final/din.json")[0]["updates"] > 0 and read("base/sas.json")[0]["updates"] > 0
    assert read("oof.json")[0]["warmup"]
    assert all(
        w["snapshot"] < w["from_time"] and w["upstream_labels_until"] < w["from_time"]
        for w in read("oof.json")
    )
    d = Data(root, c)
    models = train(d, c, tmp_path)
    g = load_groups(d, tmp_path / "W2" / "raw.npz")[0]
    assert np.isfinite(models["din"].score(g)).all()
    assert models["rank"].num_feature() == models["no_din"].num_feature() + 1
    assert read("sampled_only.json")["available"] is False
    assert len(read("latency.json")["direct"]) == 3
    assert (tmp_path / "report.md").exists() and (tmp_path / "transitions.png").stat().st_size > 100
    with pytest.raises(ValueError, match="cache identity"):
        execute("demo", root, tmp_path, dict(c, seed=9), True)
