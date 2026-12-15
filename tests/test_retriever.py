"""Offline retriever tests. unittest-compatible, also discovered by pytest."""
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.rag.retriever import RetrievalError, Retriever


class FakeEmbedder:
    model_name = "intfloat/multilingual-e5-small"
    revision = "a" * 40
    dimension = 384

    def __init__(self):
        self.calls = []

    def encode_queries(self, texts):
        self.calls.append(texts)
        vector = np.zeros((1, 384), dtype=np.float32)
        vector[0, 0] = 1
        return vector


class FakeIndex:
    d = 384

    def __init__(self, scores):
        self.scores = scores
        self.ntotal = len(scores)
        self.last_k = None

    def search(self, vector, k):
        self.last_k = k
        positions = np.argsort(-np.asarray(self.scores))[:k]
        return (np.asarray(self.scores, dtype=np.float32)[positions][None, :],
                positions[None, :])


def make_snapshot(version, scores):
    chunks = [
        dict(chunk_id=f"{version}-{i}", document_id=f"DOC-{i+1:03d}",
             version=1, title="Fixture", category="SUBSCRIPTION", language="en",
             text=f"{version} text {i}", corpus_version=version)
        for i in range(len(scores))
    ]
    manifest = dict(index_version=f"idx-{version}-fixture", corpus_version=version,
                    embedding_model=FakeEmbedder.model_name,
                    embedding_revision=FakeEmbedder.revision, dimension=384,
                    metric="inner_product", chunk_count=len(chunks))
    return FakeIndex(scores), chunks, manifest


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.storage = Path(self.tmp.name)
        self.root = self.storage / "indexes"
        self.root.mkdir()
        self.embedder = FakeEmbedder()
        self.snapshots = {
            "idx-v1-fixture": make_snapshot("v1", [0.3, 0.9, 0.1]),
            "idx-v2-fixture": make_snapshot("v2", [0.4, 0.8]),
            "idx-v3-fixture": make_snapshot("v3", []),
        }
        self.loader = patch("src.rag.retriever.load_index",
                            side_effect=lambda key, **kw: self.snapshots[key]).start()
        self.addCleanup(patch.stopall)
        self.activate("v1")
        self.retriever = Retriever(self.embedder, storage_dir=self.storage)

    def activate(self, version, **overrides):
        pointer = dict(schema_version=1, index_version=f"idx-{version}-fixture",
                       corpus_version=version)
        pointer.update(overrides)
        temp = self.root / "pointer.tmp"
        temp.write_text(json.dumps(pointer), encoding="utf-8")
        temp.replace(self.root / "CURRENT.json")

    def test_sorted_hits_and_rank(self):
        hits = self.retriever.search("fiber", 2)
        self.assertEqual([x["document_id"] for x in hits], ["DOC-002", "DOC-001"])
        self.assertEqual([x["rank"] for x in hits], [1, 2])
        self.assertAlmostEqual(hits[0]["score"], 0.9)
        self.assertIsInstance(hits[0]["score"], float)
        self.assertEqual(self.embedder.calls, [["fiber"]])

    def test_top_k_capped_and_no_threshold(self):
        hits = self.retriever.search("fiber", 50)
        self.assertEqual(len(hits), 3)
        self.assertAlmostEqual(hits[-1]["score"], 0.1)
        self.assertEqual(self.snapshots["idx-v1-fixture"][0].last_k, 3)

    def test_cache_and_reload(self):
        self.retriever.search("fiber")
        self.retriever.search("mobile")
        self.assertEqual(self.loader.call_count, 1)
        self.activate("v2")
        hits, manifest = self.retriever.search_with_manifest("fiber")
        self.assertEqual(self.loader.call_count, 2)
        self.assertEqual(manifest["index_version"], "idx-v2-fixture")
        self.assertTrue(all(x["corpus_version"] == "v2" for x in hits))

    def test_fixed_candidate(self):
        candidate = Retriever(self.embedder, storage_dir=self.storage,
                              index_version="idx-v2-fixture")
        pointer = (self.root / "CURRENT.json").read_bytes()
        self.assertTrue(all(x["corpus_version"] == "v2" for x in candidate.search("fiber")))
        self.assertEqual((self.root / "CURRENT.json").read_bytes(), pointer)
        self.assertEqual(self.retriever.search("fiber")[0]["corpus_version"], "v1")

    def test_empty_index(self):
        candidate = Retriever(self.embedder, storage_dir=self.storage,
                              index_version="idx-v3-fixture")
        self.assertEqual(candidate.search("fiber"), [])
        self.assertEqual(self.embedder.calls, [])

    def test_invalid_inputs(self):
        for query, k in [(None, 5), ("", 5), ("  ", 5), (3, 5), ("x", 0),
                         ("x", -1), ("x", True), ("x", 1.5)]:
            with self.subTest(query=query, k=k):
                with self.assertRaises(RetrievalError):
                    self.retriever.search(query, k)
        self.loader.assert_not_called()

    def test_missing_or_invalid_pointer(self):
        p = self.root / "CURRENT.json"
        p.unlink()
        with self.assertRaises(RetrievalError):
            self.retriever.search("fiber")
        p.write_text("bad json", encoding="utf-8")
        with self.assertRaises(RetrievalError):
            self.retriever.search("fiber")

    def test_incompatible_revision_fails_without_stale_fallback(self):
        self.retriever.search("fiber")
        self.snapshots["idx-v2-fixture"][2]["embedding_revision"] = "b" * 40
        self.activate("v2")
        with self.assertRaises(RetrievalError):
            self.retriever.search("fiber")
        self.activate("v1")
        self.assertEqual(self.retriever.search("fiber")[0]["corpus_version"], "v1")

    def test_pointer_corpus_mismatch_even_on_cached_snapshot(self):
        self.retriever.search("fiber")
        self.activate("v1", corpus_version="v2")
        with self.assertRaises(RetrievalError):
            self.retriever.search("fiber")

    def test_invalid_vectors(self):
        for vector in [np.ones((1, 384), dtype=np.float32),
                       np.zeros((1, 3), dtype=np.float32),
                       np.full((1, 384), np.nan, dtype=np.float32),
                       np.zeros((1, 384), dtype=np.float64)]:
            with self.subTest(shape=vector.shape, dtype=vector.dtype):
                with patch.object(self.embedder, "encode_queries", return_value=vector):
                    with self.assertRaises(RetrievalError):
                        self.retriever.search("fiber")

    def test_missing_faiss_id_is_not_python_negative_index(self):
        idx = self.snapshots["idx-v1-fixture"][0]
        with patch.object(idx, "search", return_value=(
                np.array([[0.9, -3.4e38]], dtype=np.float32), np.array([[1, -1]]))):
            hits = self.retriever.search("fiber", 2)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["document_id"], "DOC-002")

    def test_bad_faiss_position(self):
        idx = self.snapshots["idx-v1-fixture"][0]
        with patch.object(idx, "search", return_value=(
                np.array([[0.9]], dtype=np.float32), np.array([[999]]))):
            with self.assertRaises(RetrievalError):
                self.retriever.search("fiber", 1)

    def test_returned_metadata_cannot_mutate_cache(self):
        hits, manifest = self.retriever.search_with_manifest("fiber")
        hits[0]["text"] = "modified"
        manifest["corpus_version"] = "modified"
        hits2, manifest2 = self.retriever.search_with_manifest("fiber")
        self.assertNotEqual(hits2[0]["text"], "modified")
        self.assertEqual(manifest2["corpus_version"], "v1")

    def test_inflight_search_uses_original_snapshot(self):
        entered, release = threading.Event(), threading.Event()
        old_index = self.snapshots["idx-v1-fixture"][0]
        original = old_index.search

        def slow_search(vector, k):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test synchronization timeout")
            return original(vector, k)

        with patch.object(old_index, "search", side_effect=slow_search):
            with ThreadPoolExecutor(max_workers=2) as pool:
                future = pool.submit(self.retriever.search_with_manifest, "fiber", 2)
                try:
                    self.assertTrue(entered.wait(5))
                    self.activate("v2")
                    new_hits, new_manifest = self.retriever.search_with_manifest("fiber", 2)
                    self.assertEqual(new_manifest["corpus_version"], "v2")
                    self.assertTrue(all(x["corpus_version"] == "v2" for x in new_hits))
                finally:
                    release.set()
                old_hits, old_manifest = future.result(timeout=5)
        self.assertEqual(old_manifest["corpus_version"], "v1")
        self.assertTrue(all(x["corpus_version"] == "v1" for x in old_hits))


if __name__ == "__main__":
    unittest.main()
