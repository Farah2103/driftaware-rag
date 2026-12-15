"""Deterministic unit tests for version-aware evaluation."""

import json
import unittest
from copy import deepcopy

from src.evaluation.generation import evaluate_generation
from src.evaluation.retrieval import evaluate_retrieval


def doc(document_id, version=1):
    return {"document_id": document_id, "version": version}


def hit(document_id, version, rank):
    return {**doc(document_id, version), "rank": rank,
            "chunk_id": f"{document_id}-{version}-{rank}", "score": 0.9}


def truth(qid, version, expected, answerable=True):
    return {"query_id": qid, "official_corpus_version": version,
            "expected_documents": expected, "answerable": answerable,
            "reference_answer": "fixture" if answerable else None}


def interaction(qid, version="v1", *, hits=None, accepted=None, citations=None,
                mode="fallback", status="ok", **kwargs):
    return {
        "query_id": qid, "official_corpus_version": version,
        "timestamp": "2026-02-09T10:00:00Z", "status": status,
        "generation_mode": mode if status == "ok" else "none",
        "retrieved_documents": hits or [], "accepted_chunk_ids": accepted or [],
        "citations": citations or [], "retrieval_score": 0.9 if hits else None,
        "is_ood": None, "latency_ms": 100.0, "requested_mode": "deterministic",
        "fallback_used": False, "provider_attempts": [], **kwargs,
    }


class RetrievalTests(unittest.TestCase):
    def test_document_deduplication_before_top_k(self):
        hits = [hit("B", 1, 4), hit("A", 1, 1), hit("A", 1, 2), hit("Z", 1, 3)]
        row = interaction("Q", hits=hits)
        ground = [truth("Q", "v1", [doc("B"), doc("A")])]
        before = deepcopy(row)
        result = evaluate_retrieval([row], ground, k=2)
        self.assertEqual(result["recall_at_2"], 0.5)
        self.assertEqual(result["precision_at_2"], 0.5)
        self.assertEqual(result["mrr_at_2"], 1)
        self.assertEqual(result["hit_rate_at_2"], 1)
        result = evaluate_retrieval([row], ground, k=3)
        self.assertEqual(result["recall_at_3"], 1)
        self.assertAlmostEqual(result["precision_at_3"], 2 / 3)
        self.assertEqual(row, before)

    def test_rank_of_first_relevant_unique_document(self):
        row = interaction("Q", hits=[hit("A", 1, 1), hit("A", 1, 2), hit("B", 1, 3)])
        result = evaluate_retrieval([row], [truth("Q", "v1", [doc("B")])])
        self.assertEqual(result["mrr_at_5"], 0.5)
        self.assertEqual(result["precision_at_5"], 0.2)

    def test_versioned_join_stale_high_score(self):
        hits = [hit("DOC-002", 1, 1)]
        rows = [interaction("Q", "v1", hits=hits),
                interaction("Q", "v3", hits=hits, mode="abstention")]
        labels = [truth("Q", "v1", [doc("DOC-002", 1)]),
                  truth("Q", "v3", [doc("DOC-002", 2)])]
        result = evaluate_retrieval(rows, labels)
        for name in ("recall_at_5", "hit_rate_at_5", "mrr_at_5", "no_relevant_document_rate"):
            self.assertEqual(result[name], 0.5)
        self.assertEqual(result["counts"]["no_relevant_document_rate"],
                         {"numerator": 1, "denominator": 2})

    def test_errors_missing_and_unanswerable_are_separate(self):
        rows = [interaction("good", hits=[hit("A", 1, 1)]),
                interaction("failed", status="error"),
                interaction("unknown", mode="abstention"),
                interaction("no-label", hits=[hit("A", 1, 1)]),
                interaction("wrong-snapshot", "v3")]
        labels = [truth("good", "v1", [doc("A")]), truth("failed", "v1", [doc("A")]),
                  truth("unknown", "v1", [], False),
                  truth("wrong-snapshot", "v1", [doc("A")])]
        result = evaluate_retrieval(rows, labels)
        self.assertEqual(result["recall_at_5"], 1)
        self.assertEqual(result["recall_at_5_end_to_end"], 0.5)
        self.assertEqual(result["error_rate"], 0.2)
        self.assertEqual(result["n_unannotated_successful"], 2)
        self.assertEqual(result["n_unanswerable_successful"], 1)
        self.assertEqual(result["n_answerable_errors"], 1)

    def test_explicit_null_annotation(self):
        label = {"query_id": "Q", "official_corpus_version": "v1",
                 "expected_documents": None, "answerable": None, "reference_answer": None}
        result = evaluate_retrieval([interaction("Q")], [label])
        self.assertIsNone(result["recall_at_5"])
        self.assertEqual(result["n_unannotated_successful"], 1)

    def test_empty_and_no_hit(self):
        result = evaluate_retrieval([], [])
        self.assertIsNone(result["recall_at_5"])
        self.assertIsNone(result["error_rate"])
        json.dumps(result, allow_nan=False)
        result = evaluate_retrieval([interaction("Q")], [truth("Q", "v1", [doc("A")])])
        self.assertEqual(result["recall_at_5"], 0)
        self.assertEqual(result["no_relevant_document_rate"], 1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval([], [], k=True)
        label = truth("Q", "v1", [doc("A")])
        with self.assertRaisesRegex(ValueError, "Duplicate annotation"):
            evaluate_retrieval([], [label, label])
        with self.assertRaisesRegex(ValueError, "Inconsistent answerability"):
            evaluate_retrieval([], [truth("Q", "v1", [])])
        with self.assertRaisesRegex(ValueError, "ranks"):
            evaluate_retrieval([interaction("Q", hits=[hit("A", 1, 1), hit("B", 1, 1)])], [label])


class GenerationTests(unittest.TestCase):
    def test_citation_precision_and_provenance(self):
        h1 = hit("DOC-002", 1, 1)
        h2 = hit("DOC-002", 2, 2)
        c1 = {**doc("DOC-002", 1), "chunk_id": h1["chunk_id"]}
        c2 = {**doc("DOC-002", 2), "chunk_id": h2["chunk_id"]}
        row = interaction("Q", "v3", hits=[h1, h2], accepted=[h2["chunk_id"]], citations=[c1, c2])
        r = evaluate_generation([row], [truth("Q", "v3", [doc("DOC-002", 2)])])
        self.assertEqual(r["citation_precision"], 0.5)
        self.assertEqual(r["accepted_citation_rate"], 0.5)
        self.assertIsNone(r["factual_accuracy"])
        self.assertTrue(r["factual_review_required"])

    def test_abstention_denominators(self):
        rows = [interaction("unanswerable", mode="abstention"),
                interaction("false-abstain", mode="abstention"),
                interaction("answered"), interaction("unknown", mode="abstention"),
                interaction("failed", status="error")]
        labels = [truth("unanswerable", "v1", [], False),
                  truth("false-abstain", "v1", [doc("A")]),
                  truth("answered", "v1", [], False),
                  truth("failed", "v1", [], False)]
        r = evaluate_generation(rows, labels)
        self.assertEqual(r["abstention_rate"], 0.75)
        self.assertEqual(r["correct_abstention_rate"], 0.5)
        self.assertEqual(r["false_abstention_rate"], 1)
        self.assertEqual(r["abstention_precision"], 0.5)
        self.assertEqual(r["no_source_rate"], 1)
        self.assertEqual(r["counts"]["no_source_rate"]["denominator"], 1)
        self.assertIsNone(r["citation_precision"])

    def test_citation_on_unanswerable_is_not_relevant(self):
        h = hit("A", 1, 1)
        row = interaction("Q", hits=[h], accepted=[h["chunk_id"]], citations=[h])
        r = evaluate_generation([row], [truth("Q", "v1", [], False)])
        self.assertEqual(r["citation_precision"], 0)
        self.assertEqual(r["accepted_citation_rate"], 1)

    def test_unannotated_citation_excluded_from_precision(self):
        h = hit("A", 1, 1)
        row = interaction("Q", hits=[h], accepted=[h["chunk_id"]], citations=[h])
        r = evaluate_generation([row], [])
        self.assertIsNone(r["citation_precision"])
        self.assertEqual(r["accepted_citation_rate"], 1)
        self.assertEqual(r["n_unannotated_successful"], 1)
