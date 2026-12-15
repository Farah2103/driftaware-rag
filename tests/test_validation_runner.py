"""A runner must never send the annotated answers/documents to the pipeline."""

import unittest
from unittest.mock import Mock

from scripts.evaluate_validation import run_validation


class ValidationRunnerTests(unittest.TestCase):
    def test_labels_do_not_enter_rag_and_metrics_join_by_version(self):
        annotation = {
            "query_id": "Q-0001", "query": "How much is Fiber 100 Mbps?",
            "official_corpus_version": "v3", "week": 6,
            "timestamp": "2026-02-09T10:00:00Z", "scenario": "stale_corpus",
            "intent": "sign_up_for_plan", "is_ood": False,
            "expected_documents": [{"document_id": "DOC-002", "version": 2}],
            "answerable": True, "reference_answer": "249 MAD per month",
        }
        rag = Mock()
        rag.answer.return_value = {
            "query_id": "Q-0001", "official_corpus_version": "v3",
            "timestamp": annotation["timestamp"], "status": "ok",
            "retrieved_documents": [{"chunk_id": "old", "document_id": "DOC-002",
                                     "version": 1, "score": 0.9, "rank": 1}],
            "retrieval_score": 0.9, "accepted_chunk_ids": [], "citations": [],
            "generation_mode": "abstention", "index_version": "idx-v1-fixture",
            "indexed_corpus_version": "v1",
        }
        docs = [{"document_id": "DOC-002", "version": 2, "status": "active",
                 "valid_from": "2026-02-09T00:00:00Z", "valid_to": None}]
        result = run_validation(rag, [annotation], docs)
        rag.answer.assert_called_once_with(annotation["query"], context={
            key: annotation[key] for key in ("query_id", "official_corpus_version",
                                               "timestamp", "week", "scenario")
        }, mode="deterministic")
        self.assertEqual(result["retrieval"]["recall_at_5"], 0)
        self.assertEqual(result["health"]["stale_retrieval_rate"], 1)
        self.assertIsNone(result["health"]["stale_citation_rate"])
        self.assertEqual(result["generation"]["false_abstention_rate"], 1)
        self.assertEqual(result["observed_indexed_corpus_versions"], ["v1"])
