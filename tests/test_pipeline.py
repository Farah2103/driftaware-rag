"""Offline integration tests using real ingestion, guard and fallback."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from src.llm.fallback import generate_fallback
from src.rag.pipeline import RAGPipeline


DATE1 = "2026-01-05T00:00:00Z"
DATE3 = "2026-02-09T00:00:00Z"


def document(version, price, start):
    return dict(document_id="DOC-002", version=version, title="Fiber plans",
                category="SUBSCRIPTION", language="en",
                content=f"Fiber 100 Mbps costs {price} MAD per month.",
                valid_from=start, valid_to=None, status="active", source="fixture")


def make_hit(doc, version, score=0.95):
    return dict(chunk_id=f"fixture-{doc['version']}", document_id=doc["document_id"],
                version=doc["version"], title=doc["title"], category=doc["category"],
                language=doc["language"], text=doc["content"], corpus_version=version,
                score=score, rank=1)


def write_corpus(root, version, date, docs):
    p = root / "corpus" / version
    p.mkdir(parents=True)
    raw = "".join(json.dumps(doc) + "\n" for doc in docs).encode("utf-8")
    (p / "documents.jsonl").write_bytes(raw)
    (p / "manifest.json").write_text(json.dumps(dict(schema_version=1,
        corpus_version=version, effective_at=date, document_count=len(docs),
        documents_sha256=hashlib.sha256(raw).hexdigest())), encoding="utf-8")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.v1 = document(1, 299, DATE1)
        self.v3 = document(2, 249, DATE3)
        write_corpus(self.root, "v1", DATE1, [self.v1])
        write_corpus(self.root, "v3", DATE3, [self.v3])
        self.settings = SimpleNamespace(data_dir=self.root, top_k=5,
                                        llm_mode="deterministic", retrieval_threshold=0.8)
        self.retriever = Mock()
        self.set_index("v1", [make_hit(self.v1, "v1")])
        self.pipeline = RAGPipeline(self.retriever, settings=self.settings)

    def set_index(self, version, hits):
        self.retriever.search_with_manifest.return_value = (
            hits, dict(index_version=f"idx-{version}-fixture", corpus_version=version))

    def answer(self, version="v1", **kwargs):
        return self.pipeline.answer("How much is fiber?", context={
            "query_id": "Q-1", "official_corpus_version": version,
            "timestamp": DATE3, "week": 6, "scenario": "fixture",
        }, **kwargs)

    def test_exact_answer_and_citations(self):
        r = self.answer()
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["answer"], self.v1["content"])
        self.assertEqual(r["generation_mode"], "fallback")
        self.assertEqual(r["provider"], "fallback")
        self.assertEqual(r["citations"], [dict(document_id="DOC-002", version=1, chunk_id="fixture-1")])
        self.assertEqual(r["accepted_chunk_ids"], ["fixture-1"])
        self.assertFalse(r["fallback_used"])
        self.assertEqual(r["provider_attempts"], [])
        self.assertEqual(r["nlp_status"], "unavailable")
        self.assertIsNone(r["ood_score"])
        self.assertIsNone(r["trace_id"])
        self.assertIsNone(r["error_code"])
        self.assertGreaterEqual(r["latency_ms"], 0)
        self.retriever.search_with_manifest.assert_called_once_with("How much is fiber?", 5)
        json.dumps(r, allow_nan=False)

    def test_corpus_drift_stale_high_score(self):
        r = self.answer("v3")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["generation_mode"], "abstention")
        self.assertEqual(r["abstention_reason"], "no_acceptable_hits")
        self.assertEqual(r["official_corpus_version"], "v3")
        self.assertEqual(r["indexed_corpus_version"], "v1")
        self.assertEqual(r["retrieval_score"], 0.95)
        self.assertEqual(len(r["retrieved_documents"]), 1)
        self.assertEqual(r["citations"], [])

    def test_reindexed_snapshot(self):
        self.set_index("v3", [make_hit(self.v3, "v3")])
        r = self.answer("v3")
        self.assertEqual(r["answer"], self.v3["content"])
        self.assertEqual(r["citations"][0]["version"], 2)

    def test_uncalibrated_threshold(self):
        self.settings.retrieval_threshold = None
        r = self.answer()
        self.assertEqual(r["generation_mode"], "abstention")
        self.assertEqual(r["abstention_reason"], "threshold_not_calibrated")
        self.assertEqual(len(r["retrieved_documents"]), 1)

    def test_empty_retrieval(self):
        self.set_index("v1", [])
        r = self.answer()
        self.assertEqual(r["abstention_reason"], "no_hits")
        self.assertIsNone(r["retrieval_score"])

    def test_low_score(self):
        self.set_index("v1", [make_hit(self.v1, "v1", score=0.79)])
        self.assertEqual(self.answer()["generation_mode"], "abstention")

    def test_unsupported_mode_not_fake_fallback(self):
        r = self.answer(mode="local_first")
        self.assertEqual(r["status"], "error")
        self.assertEqual(r["error_code"], "MODE_UNAVAILABLE")
        self.assertEqual(r["generation_mode"], "none")
        self.retriever.search_with_manifest.assert_not_called()

    def test_retrieval_error(self):
        self.retriever.search_with_manifest.side_effect = RuntimeError("secret details")
        r = self.answer()
        self.assertEqual(r["error_code"], "RETRIEVAL_ERROR")
        self.assertEqual(r["status"], "error")
        self.assertIsNone(r["answer"])
        self.assertNotIn("secret details", json.dumps(r))

    def test_guard_error(self):
        self.settings.retrieval_threshold = 3
        r = self.answer()
        self.assertEqual(r["error_code"], "GUARD_ERROR")
        self.assertEqual(len(r["retrieved_documents"]), 1)
        self.assertEqual(r["citations"], [])

    def test_official_hash_error(self):
        p = self.root / "corpus/v1/documents.jsonl"
        p.write_bytes(p.read_bytes() + b" ")
        r = self.answer()
        self.assertEqual(r["error_code"], "OFFICIAL_CORPUS_ERROR")
        self.retriever.search_with_manifest.assert_not_called()

    def test_future_snapshot_not_effective(self):
        r = self.pipeline.answer("fiber", context={
            "official_corpus_version": "v3", "timestamp": DATE1})
        self.assertEqual(r["error_code"], "OFFICIAL_CORPUS_ERROR")

    def test_context_cannot_leak_ground_truth(self):
        for context in ({"reference_answer": "299 MAD"}, {"expected_documents": []},
                        {"is_ood": False}, {"index_version": "arbitrary"},
                        {"official_corpus_version": "../v3"}):
            with self.subTest(context=context), self.assertRaises(ValueError):
                self.pipeline.answer("fiber", context=context)
        self.retriever.search_with_manifest.assert_not_called()

    def test_invalid_query_and_timestamp(self):
        for q in ("", None, " "):
            with self.subTest(q=q), self.assertRaises(ValueError):
                self.pipeline.answer(q)
        with self.assertRaises(ValueError):
            self.pipeline.answer("fiber", context={"timestamp": "2026-01-05T00:00:00"})

    def test_default_state_does_not_use_active_index_as_official(self):
        self.set_index("v3", [make_hit(self.v3, "v3")])
        r = self.pipeline.answer("fiber")
        self.assertEqual(r["official_corpus_version"], "v1")
        self.assertEqual(r["indexed_corpus_version"], "v3")
        self.assertEqual(r["generation_mode"], "abstention")
        self.assertIsNone(r["week"])


class FallbackTest(unittest.TestCase):
    def test_no_hits_abstains(self):
        r = generate_fallback([])
        self.assertEqual(r["generation_mode"], "abstention")
        self.assertEqual(r["citations"], [])

    def test_only_first_approved_passage_cited(self):
        a = make_hit(document(1, 299, DATE1), "v1")
        b = dict(a, chunk_id="other", text="Another relevant chunk")
        r = generate_fallback([a, b])
        self.assertEqual(r["answer"], a["text"])
        self.assertEqual(r["citations"][0]["chunk_id"], a["chunk_id"])
        self.assertEqual(len(r["citations"]), 1)

    def test_invalid_passage_refused(self):
        with self.assertRaises(ValueError):
            generate_fallback([{"text": "missing citation"}])


if __name__ == "__main__":
    unittest.main()
