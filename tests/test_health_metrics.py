"""Monitoring KPI tests without network, model loading or real index."""

import json
import unittest

from src.monitoring.health_metrics import compute_health_metrics
from src.monitoring._freshness import evaluate_freshness


def doc(document_id, version=1, **kwargs):
    return {"document_id": document_id, "version": version,
            "valid_from": "2026-01-05T00:00:00Z", "valid_to": None,
            "status": "active", **kwargs}


def hit(document_id, version=1, rank=1):
    return {"document_id": document_id, "version": version, "rank": rank,
            "chunk_id": f"{document_id}-{version}-{rank}", "score": 0.9}


def row(qid, version="v3", **kwargs):
    return {"query_id": qid, "official_corpus_version": version,
            "timestamp": "2026-02-09T10:00:00Z", "status": "ok",
            "generation_mode": "abstention", "retrieved_documents": [],
            "accepted_chunk_ids": [], "citations": [], "retrieval_score": None,
            "is_ood": None, "latency_ms": None, "requested_mode": "deterministic",
            "fallback_used": False, "provider_attempts": [], **kwargs}


class HealthTests(unittest.TestCase):
    def test_guard_hides_stale_citations_not_raw_stale_hits(self):
        old = hit("DOC-002", 1)
        fresh = hit("DOC-002", 2)
        rows = [row("Q1", retrieved_documents=[old], retrieval_score=0.9),
                row("Q2", generation_mode="fallback", retrieved_documents=[fresh],
                    accepted_chunk_ids=[fresh["chunk_id"]], citations=[fresh],
                    retrieval_score=0.9)]
        official = [doc("DOC-002", 2)]
        out = compute_health_metrics(rows, official_documents=official)
        self.assertEqual(out["stale_retrieval_rate"], 0.5)
        self.assertEqual(out["stale_query_rate"], 0.5)
        self.assertEqual(out["stale_citation_rate"], 0)
        self.assertEqual(out["retrieval_reject_rate"], 0.5)
        self.assertEqual(out["mean_retrieval_score"], 0.9)
        self.assertEqual(out["abstention_rate"], 0.5)
        self.assertEqual(out["counts"]["stale_citation_rate"],
                         {"numerator": 0, "denominator": 1})
        self.assertIsNone(out["no_relevant_document_rate"])

    def test_no_citations_means_unknown_stale_citation_rate(self):
        old = hit("DOC-002", 1)
        out = compute_health_metrics([row("Q", retrieved_documents=[old], retrieval_score=0.9)],
                                     official_documents=[doc("DOC-002", 2)])
        self.assertEqual(out["stale_retrieval_rate"], 1)
        self.assertIsNone(out["stale_citation_rate"])
        self.assertEqual(out["counts"]["stale_citation_rate"]["denominator"], 0)

    def test_real_stale_citation_detected(self):
        old = hit("DOC-002", 1)
        out = evaluate_freshness([row("Q", generation_mode="fallback",
                                      retrieved_documents=[old], citations=[old])],
                                 [doc("DOC-002", 2)])
        self.assertEqual(out["stale_citation_rate"], 1)

    def test_deleted_expired_future_and_inactive_documents(self):
        hits = [hit("deleted", rank=1), hit("expired", rank=2),
                hit("future", rank=3), hit("inactive", rank=4), hit("valid", rank=5)]
        docs = [doc("expired", valid_to="2026-02-09T10:00:00Z"),
                doc("future", valid_from="2026-02-10T00:00:00Z"),
                doc("inactive", status="retired"), doc("valid")]
        r = evaluate_freshness([row("Q", retrieved_documents=hits)], docs)
        self.assertEqual(r["stale_retrieval_rate"], 0.8)
        self.assertEqual(r["stale_query_rate"], 1)

    def test_multiple_official_versions(self):
        old = hit("A", 1)
        rows = [row("Q", "v1", retrieved_documents=[old]),
                row("Q", "v3", retrieved_documents=[old])]
        r = evaluate_freshness(rows, {"v1": [doc("A", 1)], "v3": [doc("A", 2)]})
        self.assertEqual(r["stale_retrieval_rate"], 0.5)
        with self.assertRaises(ValueError):
            evaluate_freshness(rows, [doc("A")])
        with self.assertRaises(ValueError):
            evaluate_freshness(rows, {"v1": [doc("A")]})

    def test_missing_official_snapshot_not_fake_zero(self):
        out = compute_health_metrics([row("Q")])
        self.assertFalse(out["freshness_available"])
        self.assertIsNone(out["stale_retrieval_rate"])
        self.assertIsNone(out["stale_citation_rate"])
        self.assertIsNone(out["stale_query_rate"])

    def test_error_latency_ood_and_fallback_denominators(self):
        rows = [row("Q1", latency_ms=100.0, is_ood=True),
                row("Q2", latency_ms=200.0, is_ood=False, requested_mode="local_first",
                    generation_mode="fallback", provider_attempts=[{"status": "error"}],
                    fallback_used=True),
                row("Q3", status="error", generation_mode="none", latency_ms=300.0,
                    requested_mode="offline", provider_attempts=[{"status": "error"}])]
        r = compute_health_metrics(rows)
        self.assertEqual(r["error_rate"], 1 / 3)
        self.assertEqual(r["latency_p95_ms"], 290)
        self.assertEqual(r["ood_rate"], 0.5)
        self.assertEqual(r["fallback_rate"], 0.5)
        self.assertEqual(r["counts"]["fallback_rate"]["denominator"], 2)
        self.assertEqual(r["counts"]["ood_rate"]["denominator"], 2)

    def test_health_empty_and_nonfinite(self):
        r = compute_health_metrics([])
        for key in ("error_rate", "ood_rate", "abstention_rate", "recall_at_5", "mean_retrieval_score",
                    "latency_p95_ms", "fallback_rate", "retrieval_reject_rate"):
            self.assertIsNone(r[key])
        json.dumps(r, allow_nan=False)
        with self.assertRaises(ValueError):
            compute_health_metrics([row("Q", latency_ms=float("nan"))])

    def test_invalid_guard_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "accepted/raw"):
            compute_health_metrics([row("Q", accepted_chunk_ids=["not-a-hit"])])
