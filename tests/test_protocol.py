import numpy as np
import pytest

from amazon_recsys.common import band, ordered
from amazon_recsys.data import global_split, leave_last, product
from amazon_recsys.metrics import (
    change,
    metrics,
    paired,
    popular_audit,
    position,
    sliced,
    unique_text,
)
from amazon_recsys.retrieval import popularity
from amazon_recsys.training import verify, windows


def test_parse(d):
    assert d.keys[1:] == sorted(set(d.keys[1:]))
    assert d.keys[1] == "P00000" and set(d.rating) <= set(range(1, 6))
    assert d.check["missing_metadata"] == 1
    assert d.check["test_history_mismatch"] == 0 and d.check["duplicate_pairs"] > 0


def test_brand():
    p = product(dict(store="shop", price="N/A", details="{}"))
    assert not p.brand and not p.price
    p = product(dict(details={"Brand": " X "}, categories=[["a", "b"], ["a", "c"]]))
    assert p.brand == "x" and p.cats == {"b", "c"}


def test_loo(d):
    np.testing.assert_array_equal(leave_last(d.u, d.t), d.p)
    for r in np.flatnonzero(d.p == 2):
        q = d.request(r)
        assert q.hist[-1] == d.i[r - 1] and d.p[r - 1] == 1
    assert not d.request(0).hist


def test_strict():
    assert list(global_split(np.array([1, 2, 2, 3, 4]), [2, 4])) == [0, 1, 1, 1, 2]


@pytest.mark.parametrize(
    "n,label", [(0, "Unseen"), (1, "Tail"), (9, "Tail"), (10, "Mid"), (500, "Mid"), (501, "Head")]
)
def test_frequency(n, label):
    assert band(n) == label


def test_zero_fill(d):
    audit = d.audit(True)
    assert audit["slices"]["Unseen"]["targets"] > 0
    assert sum(v["items"] for v in audit["slices"].values()) == d.n - 1
    assert sum(v["targets"] for v in audit["slices"].values()) == audit["stats"]["test"]


def test_closure():
    s = sliced(np.array([1, 2, 0, 0, 1]), np.array([0, 1, 2, 3, 3]))
    assert s["all"]["Recall@20"] == 0.6 and s["slices"]["Head"]["contribution"]["Recall@20"] == 0.2


def test_pop():
    assert list(popularity([0, 4, 5, 4, 0])) == [2, 1, 3]


def test_single_target():
    row = metrics([position([2, 2, 1], 1), position([], 1), position([3], 1)])
    assert row["Recall@20"] == 1 / 3 and row["MRR@20"] == 1 / 6
    assert row["NDCG@20"] == pytest.approx(1 / np.log2(3) / 3)


def test_filter(d):
    q = d.request(np.flatnonzero(d.p == 2)[2])
    assert q.block("none") == set()
    assert set(q.train) == q.block("train") <= q.block("visible")
    assert ordered({2: 1, 1: 1}, 10, {1}) == {2: 1}


def test_sample(d):
    base, missing = popular_audit(d, 7)
    assert not missing["available"]
    other, sample = popular_audit(d, 7, 9)
    assert base == other and sample["expected_HR10"] == pytest.approx(1)
    assert sample["sampled"]["Recall@10"] == 1


def test_sample_999():
    class Catalog:
        n = 1001
        keys = list(range(n))
        i = np.array([1, 1000])
        p = np.array([2, 2])
        freq = np.arange(n)[::-1]

    a, b = popular_audit(Catalog, 17)
    assert b["sampled"] == a and b["expected_HR10"] == 0.5


def test_same_time(d):
    r = np.flatnonzero((d.u[1:] == d.u[:-1]) & (d.t[1:] == d.t[:-1]))[0]
    assert d.request(r + 1).hist == d.request(r).hist
    with pytest.raises(ValueError):
        verify(d.request(r), d.t[r], 0)


def test_windows(d, c):
    previous = -1
    for _, mask, rows in windows(d, c):
        assert not (mask & (d.p != 0)).any()
        assert previous <= d.t[mask].max() < d.t[rows].min()
        previous = d.t[rows].max()
        assert all(d.request(r).hist for r in rows)


def test_unique():
    a = np.array([1, 1, 1, 1, 0])
    s = np.array([0, 1, 1, 2, 0])
    out = unique_text(a, a, [np.array([0, 0, 2, 0, 0])], s)
    assert out["Low"]["share"] == 2 / 3 and out["Tail"]["share"] == 0.5
    assert unique_text(a * 0, a, [a], s)["Low"]["share"] is None


def test_change():
    x = change([1, 1, 2, 0], [1, 0, 0, 3])
    assert (x["gain"], x["lost"], x["net"]) == (1, 2, -1)
    assert x["retained"] == 1 / 3


def test_bootstrap():
    users = [1, 1, 2]
    x = paired(users, [1, 0, 1], 100, 42, [1, 0, 1])
    assert x["n_users"] == 2 and np.all(x["ci95"] == 1)
    assert paired([1], [0], 5, 0, [0])["ci95"] is None
