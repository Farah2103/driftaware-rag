"""Offline unit tests with a fake encoder; not retrieval quality evidence."""
from types import SimpleNamespace
import numpy as np
import pytest
from src.rag import embeddings


class FakeTokenizer:
    is_fast = True
    def __call__(self, texts, **kwargs):
        return {"input_ids": [[1] * (len(text.split()) + 2) for text in texts]}


class FakeModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 512
    def __init__(self):
        self.calls = []
        self.output = None
    def get_sentence_embedding_dimension(self):
        return 384
    def encode(self, batch, **kwargs):
        self.calls.append((batch, kwargs))
        return self.output if self.output is not None else np.ones((len(batch), 384), dtype=np.float64)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    fake = FakeModel()
    calls = []
    def loader(name, **kwargs):
        calls.append((name, kwargs))
        return fake
    monkeypatch.setattr(embeddings, "_load_model", loader)
    settings = SimpleNamespace(embedding_model="intfloat/multilingual-e5-small",
        embedding_revision="a" * 40, device="cpu", storage_dir=tmp_path)
    return settings, fake, calls


def test_loader_and_prefixes(setup):
    settings, fake, calls = setup
    svc = embeddings.EmbeddingService(settings, local_files_only=True)
    svc.encode_queries(["price"])
    svc.encode_passages(["299 MAD"])
    assert fake.calls[0][0] == ["query: price"]
    assert fake.calls[1][0] == ["passage: 299 MAD"]
    assert fake.calls[0][1]["prompt"] == ""
    assert calls[0][1]["revision"] == settings.embedding_revision
    assert calls[0][1]["local_files_only"] is True
    assert calls[0][1]["device"] == "cpu"
    assert calls[0][1]["trust_remote_code"] is False
    assert svc.tokenizer is fake.tokenizer


def test_batch_shape_norm_dtype(setup):
    settings, fake, _ = setup
    svc = embeddings.EmbeddingService(settings, batch_size=2)
    arr = svc.encode_queries(["a", "b", "c"])
    assert arr.shape == (3, 384)
    assert arr.dtype == np.float32 and arr.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(arr, axis=1), 1, atol=1e-6)
    assert [len(c[0]) for c in fake.calls] == [2, 1]


def test_empty(setup):
    settings, fake, _ = setup
    svc = embeddings.EmbeddingService(settings)
    assert svc.encode_passages([]).shape == (0, 384)
    assert not fake.calls


@pytest.mark.parametrize("texts", ["abc", [None], [""], ["  "], ["query: x"], ["passage: y"], [1]])
def test_bad_input(setup, texts):
    svc = embeddings.EmbeddingService(setup[0])
    with pytest.raises(embeddings.EmbeddingError):
        svc.encode_queries(texts)


def test_too_long(setup):
    svc = embeddings.EmbeddingService(setup[0])
    with pytest.raises(embeddings.EmbeddingError, match="exceeds"):
        svc.encode_passages(["word " * 512])


@pytest.mark.parametrize("output", [np.zeros((1,384)), np.full((1,384), np.nan), np.ones((1,10))])
def test_bad_output(setup, output):
    settings, fake, _ = setup
    fake.output = output
    svc = embeddings.EmbeddingService(settings)
    with pytest.raises(embeddings.EmbeddingError):
        svc.encode_queries(["a"])


@pytest.mark.parametrize("revision", [None, "main", "a" * 39])
def test_revision_required(setup, revision):
    settings, _, calls = setup
    settings.embedding_revision = revision
    with pytest.raises(embeddings.EmbeddingError, match="revision"):
        embeddings.EmbeddingService(settings)
    assert not calls


@pytest.mark.parametrize("size", [0, -1, True])
def test_bad_batch(setup, size):
    with pytest.raises(embeddings.EmbeddingError, match="batch_size"):
        embeddings.EmbeddingService(setup[0], batch_size=size)


def test_bad_dimension(setup):
    settings, fake, _ = setup
    fake.get_sentence_embedding_dimension = lambda: 768
    with pytest.raises(embeddings.EmbeddingError, match="dimension"):
        embeddings.EmbeddingService(settings)
