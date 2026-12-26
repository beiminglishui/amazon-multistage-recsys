from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from amazon_recsys.common import ROUTES, seed
from amazon_recsys.graph import similarities, swing
from amazon_recsys.ranking import features
from amazon_recsys.retrieval import Categories, Retriever, fuse, truncate
from amazon_recsys.sasrec import SASRec, fit_sas
from amazon_recsys.text_ann import TextIndex, content, vectors

X = csr_matrix(np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype="f"))


def test_iuf():
    assert similarities(X, "iuf", 2)[0, 1] == pytest.approx(
        (1 / np.log(3) + 1 / np.log(4)) / np.sqrt(6)
    )
    assert similarities(X, "cf", 2)[0, 1] == pytest.approx(2 / np.sqrt(6))


def test_swing():
    s = swing(X, 3)
    assert s[0, 1] == pytest.approx(1 / 3) and s[1, 2] == 0
    np.testing.assert_allclose(s.toarray(), swing(X, 3, cap=3).toarray())
    assert swing(X, 3, cap=1).nnz == 0


@pytest.mark.parametrize("beta", [0.5, 0])
def test_rp3(beta):
    a = X.toarray()
    d = a.sum(0)
    y = (a.T / d[:, None]) ** 0.8 @ (a / a.sum(1, keepdims=True)) ** 0.8 * d**-beta
    np.fill_diagonal(y, 0)
    np.testing.assert_allclose(similarities(X, "rp3", 2, 1, 0.8, beta).toarray(), y, rtol=1e-6)


def test_causal(c):
    m = SASRec(9, c).eval()
    x = m(torch.tensor([[1, 2, 3, 0], [1, 2, 4, 0]]))
    torch.testing.assert_close(x[0, :2], x[1, :2])
    assert not x[:, 3].any()


def test_grad(c):
    m = SASRec(9, c)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    old = m.emb.weight.detach().clone()
    m(torch.tensor([[1, 2]]))[0, 1, 0].backward()
    opt.step()
    assert not torch.equal(old, m.emb.weight)


def test_sas_blocks(c):
    c["item_block"] = 3
    m = SASRec(11, c).eval()
    m.known[1:9] = True
    a, b = m.search([[1, 2, 3], []], 4)
    with torch.no_grad():
        scores = (m.encode([[1, 2, 3]]) @ m.emb.weight.T)[0].numpy()
    assert list(a) == list(1 + np.argsort(-scores[1:9])[:4]) and b == {}
    assert 10 not in a


def test_checkpoint(d, c, tmp_path):
    mask = d.p == 0
    path = tmp_path / "sas.pt"
    a = fit_sas(d, mask, c, path)
    b = fit_sas(d, mask, c, path)
    torch.testing.assert_close(a.emb.weight, b.emb.weight)
    assert not b.known[d.freq == 0].any()


def test_text(d, c, tmp_path):
    x = vectors(d.meta, c, tmp_path)
    assert np.allclose(np.linalg.norm(x, axis=1)[np.any(x, 1)], 1)
    with pytest.raises(KeyError):
        content(d.meta[1], ["rating_number"])


@pytest.mark.parametrize("ann", ["flat", "hnsw"])
def test_ann(d, c, tmp_path, ann):
    c["ann"] = ann
    x = vectors(d.meta, c, tmp_path)
    index = TextIndex(x, np.arange(d.n) > 0, c, tmp_path, {})
    assert any(d.freq[index.ids] == 0)
    a = index.query([1], [1], 15)[0]
    b = TextIndex(x, np.arange(d.n) > 0, c, tmp_path, {}).query([1], [1], 15)[0]
    assert a == b
    if ann == "flat":
        scores = x @ x[1]
        scores[1] = -1
        np.testing.assert_allclose(
            sorted(a.values(), reverse=True), sorted(scores, reverse=True)[:15], atol=1e-6
        )


def test_category(d):
    cat = Categories(d.meta, d.freq, {1: 1, 2: 1, 3: 1})
    out, fallback, _, _ = cat.query([], [], 2, {1})
    assert list(out) == fallback == [2, 3]
    out, fallback, _, _ = cat.query([2], [1], 2, set())
    assert out[2] > 0 and 2 not in fallback


def test_rrf():
    x = fuse({"a": {2: 30, 1: 20}, "b": {1: 2, 2: 1}, "c": {3: 99}}, {"a": 1, "b": 1, "c": 0}, 1)
    assert list(x) == [1, 2] and x[1] == pytest.approx(1 / 2 + 1 / 3)


def test_future_and_label(d, c, tmp_path):
    c.update(content="train", ann="flat")
    mask = (d.p == 0) & (d.t < np.median(d.t))
    r = np.flatnonzero((~mask) & (d.p == 0))[4]
    q = d.request(r)
    a = Retriever(d, mask, c, tmp_path / "a")
    out = truncate(next(a.batch([q]))[0], c)
    assert set(out) == set(ROUTES)
    assert np.all(a.freq[a.text.ids] > 0)
    pool = fuse(out, dict.fromkeys(ROUTES, 1))
    changed = replace(q, y=999)
    g = features(q, out, pool, a)
    h = features(changed, out, pool, a)
    np.testing.assert_equal(g.x, h.x)
    assert np.array_equal(g.x[:, 18], g.x[:, 2:18:3].sum(1))
    d.i[~mask] = 1
    seed(c)
    b = Retriever(d, mask, c, tmp_path / "b")
    assert out == truncate(next(b.batch([changed]))[0], c)
    torch.testing.assert_close(a.sas.emb.weight, b.sas.emb.weight)
