"""Exercise the real SentenceTransformer API using random weights built locally."""

import numpy as np
import pytest

from amazon_recsys.data import Product
from amazon_recsys.text_ann import vectors


def test_tiny_sentence_transformer(c, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    st = pytest.importorskip("sentence_transformers")
    from transformers import BertConfig, BertModel, BertTokenizer

    bert = tmp_path / "bert"
    bert.mkdir()
    vocab = bert / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncare\nskin\n", encoding="utf8")
    BertTokenizer(vocab_file=str(vocab)).save_pretrained(bert)
    model = BertModel(
        BertConfig(
            vocab_size=7,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    )
    model.save_pretrained(bert)
    transformer = st.models.Transformer(str(bert), max_seq_length=8)
    encoder = st.SentenceTransformer(modules=[transformer, st.models.Pooling(16)], device="cpu")
    encoder.save(str(tmp_path / "random"))
    c["encoder"] = str(tmp_path / "random")
    x = vectors([Product(), Product(title="skin care")], c, tmp_path)
    assert x.shape == (2, 16) and not x[0].any() and np.isclose(np.linalg.norm(x[1]), 1.0)
