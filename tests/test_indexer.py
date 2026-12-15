"""Offline index tests. Fake embeddings; optional native FAISS round-trip."""
import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.rag import indexer


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        offsets = [m.span() for m in re.finditer(r'\S+', text)]
        return {'input_ids': list(range(len(offsets))), 'offset_mapping': offsets}


class FakeEmbedder:
    dimension = 384
    revision = 'a' * 40
    model_name = 'fixture-model'
    tokenizer = FakeTokenizer()

    def encode_passages(self, texts):
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            vectors[i, 0 if 'Fiber' in text else 1] = 1
        return vectors


class FakeIndex:
    def __init__(self, d):
        self.d = d
        self.metric_type = 0
        self.vectors = np.empty((0, d), dtype=np.float32)

    @property
    def ntotal(self):
        return len(self.vectors)

    def add(self, vectors):
        self.vectors = np.concatenate([self.vectors, vectors])

    def search(self, vectors, k):
        scores = vectors @ self.vectors.T
        ids = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids


def fake_write(index, path):
    with open(path, 'wb') as f:
        np.save(f, index.vectors, allow_pickle=False)


def fake_read(path):
    with open(path, 'rb') as f:
        vectors = np.load(f, allow_pickle=False)
    index = FakeIndex(vectors.shape[1])
    index.add(vectors)
    return index


@pytest.fixture
def fake_faiss(monkeypatch):
    module = SimpleNamespace(IndexFlatIP=FakeIndex, METRIC_INNER_PRODUCT=0,
                             write_index=fake_write, read_index=fake_read)
    monkeypatch.setattr(indexer, '_faiss', lambda: module)
    return module


def make_corpus(tmp_path, version='v1', empty=False):
    path = tmp_path / version
    path.mkdir()
    docs = [] if empty else [dict(document_id=f'DOC-{i:03}', version=1,
        title=title, category='SUBSCRIPTION', language='en', content=content,
        valid_from='2026-01-05T00:00:00Z', valid_to=None, status='active',
        source='fixture') for i, (title, content) in enumerate([
        ('Fiber', 'Fiber costs 299 MAD.'), ('Mobile', 'Mobile costs 49 MAD.')], 1)]
    raw = ''.join(json.dumps(doc) + '\n' for doc in docs).encode()
    (path / 'documents.jsonl').write_bytes(raw)
    (path / 'manifest.json').write_text(json.dumps(dict(schema_version=1,
        corpus_version=version, effective_at='2026-01-05T00:00:00Z',
        documents_sha256=hashlib.sha256(raw).hexdigest(), document_count=len(docs))), encoding='utf-8')
    return path


def build(tmp_path, corpus, embedder=None, **overrides):
    params = dict(top_k=5, chunk_size=256, overlap=32)
    params.update(overrides)
    return indexer.build_index(corpus, tmp_path / 'storage' / 'indexes',
                               embedder or FakeEmbedder(), **params)


def test_build_and_load(tmp_path, fake_faiss):
    m = build(tmp_path, make_corpus(tmp_path))
    store = tmp_path / 'storage'
    assert not (store / 'indexes' / 'CURRENT.json').exists()
    index, chunks, loaded = indexer.load_index(m['index_version'], storage_dir=store)
    assert m == loaded and index.ntotal == 2 and index.d == 384
    assert chunks[0]['document_id'] == 'DOC-001'
    assert chunks[0]['corpus_version'] == 'v1'
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1
    scores, ids = index.search(query, 2)
    assert chunks[ids[0, 0]]['document_id'] == 'DOC-001'
    assert scores[0, 0] == pytest.approx(1.0)


def test_candidate_does_not_switch_pointer(tmp_path, fake_faiss):
    store = tmp_path / 'storage'
    a = build(tmp_path, make_corpus(tmp_path))
    indexer.activate_index(a['index_version'], storage_dir=store)
    pointer = store / 'indexes' / 'CURRENT.json'
    before = pointer.read_bytes()
    b = build(tmp_path, make_corpus(tmp_path, 'v2'))
    assert pointer.read_bytes() == before
    indexer.activate_index(b['index_version'], storage_dir=store)
    assert json.loads(pointer.read_bytes())['index_version'] == b['index_version']
    assert (pointer.parent / a['index_version'] / 'index.faiss').exists()


@pytest.mark.parametrize('filename', ['chunks.json', 'index.faiss'])
def test_corrupt_candidate_cannot_activate(tmp_path, fake_faiss, filename):
    store = tmp_path / 'storage'
    corpus = make_corpus(tmp_path)
    a = build(tmp_path, corpus)
    indexer.activate_index(a['index_version'], storage_dir=store)
    pointer = store / 'indexes' / 'CURRENT.json'
    original = pointer.read_bytes()
    b = build(tmp_path, corpus)
    (pointer.parent / b['index_version'] / filename).write_bytes(b'corrupt')
    with pytest.raises(indexer.IndexValidationError, match='Hash mismatch'):
        indexer.activate_index(b['index_version'], storage_dir=store)
    assert pointer.read_bytes() == original


def test_empty_index_not_activated(tmp_path, fake_faiss):
    m = build(tmp_path, make_corpus(tmp_path, empty=True))
    assert m['chunk_count'] == 0
    with pytest.raises(indexer.IndexValidationError, match='empty'):
        indexer.activate_index(m['index_version'], storage_dir=tmp_path / 'storage')


@pytest.mark.parametrize('kwargs', [dict(top_k=0), dict(chunk_size=0), dict(overlap=256)])
def test_invalid_parameters(tmp_path, fake_faiss, kwargs):
    with pytest.raises(indexer.IndexValidationError):
        build(tmp_path, make_corpus(tmp_path), **kwargs)


@pytest.mark.parametrize('kind', ['shape', 'dtype', 'nan', 'norm'])
def test_invalid_vectors(tmp_path, fake_faiss, kind):
    class Bad(FakeEmbedder):
        def encode_passages(self, texts):
            a = super().encode_passages(texts)
            if kind == 'shape': return a[:, :3]
            if kind == 'dtype': return a.astype(np.float64)
            if kind == 'nan': a[0, 0] = np.nan
            if kind == 'norm': a[0, 0] = 2
            return a
    with pytest.raises(indexer.IndexValidationError):
        build(tmp_path, make_corpus(tmp_path), Bad())
    assert not (tmp_path / 'storage' / 'indexes').exists()


def test_failed_write_leaves_no_candidate(tmp_path, fake_faiss, monkeypatch):
    def fail(*args):
        raise OSError('simulated disk error')
    monkeypatch.setattr(fake_faiss, 'write_index', fail)
    with pytest.raises(OSError):
        build(tmp_path, make_corpus(tmp_path))
    assert not list((tmp_path / 'storage' / 'indexes').iterdir())


def test_path_traversal(tmp_path):
    with pytest.raises(indexer.IndexValidationError):
        indexer.load_index('../other', storage_dir=tmp_path)


def test_native_faiss_roundtrip(tmp_path):
    pytest.importorskip('faiss')
    m = build(tmp_path, make_corpus(tmp_path))
    index, chunks, _ = indexer.load_index(m['index_version'], storage_dir=tmp_path / 'storage')
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1
    scores, ids = index.search(query, 2)
    assert chunks[ids[0, 0]]['document_id'] == 'DOC-001'
    assert scores[0, 0] == pytest.approx(1.0)
