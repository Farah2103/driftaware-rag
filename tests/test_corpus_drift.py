"""Corpus-level comparison, raw-hit drift and fixed-query diagnostics."""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from src.monitoring.corpus_drift import compute_corpus_drift, normalized_content_sha256
from scripts.diagnose_corpus_drift import verify_index_source

NOW = "2026-02-09T10:00:00Z"


def doc(did, version=1, content=None, corpus="v1"):
    return {"document_id": did, "version": version, "content": content or f"content {did}",
            "corpus_version": corpus, "status": "active",
            "valid_from": "2026-01-05T00:00:00Z", "valid_to": None}


def hit(did, version=1, score=.9, rank=1):
    return {"document_id": did, "version": version, "chunk_id": f"{did}-{rank}",
            "score": score, "rank": rank}


def interaction(qid, *, official="v3", indexed="v1", hits=None, citations=None, score=None, **kwargs):
    return {"query_id": qid, "query": f"question {qid}", "timestamp": NOW,
            "official_corpus_version": official, "indexed_corpus_version": indexed,
            "status": "ok", "retrieved_documents": hits or [], "citations": citations or [],
            "retrieval_score": score, **kwargs}


class CorpusStructureTests(unittest.TestCase):
    def test_matching_snapshots(self):
        docs = [doc("A"), doc("B")]
        r = compute_corpus_drift([], docs, indexed_documents=deepcopy(docs))
        for key in ("missing_document_count", "obsolete_document_count", "modified_document_count"):
            self.assertEqual(r[key], 0)
        self.assertEqual(r["document_coverage"], 1)
        self.assertEqual(r["verified_document_coverage"], 1)
        self.assertFalse(r["version_mismatch"])
        self.assertIsNone(r["stale_retrieval_rate"])

    def test_added_removed_modified_pair_counts(self):
        old = [doc("A"), doc("B"), doc("C")]
        new = [doc("A", 2, "changed", "v3"), doc("C", corpus="v3"), doc("D", corpus="v3")]
        before = deepcopy((old, new))
        r = compute_corpus_drift([], new, indexed_documents=old)
        self.assertTrue(r["version_mismatch"])
        self.assertEqual(r["missing_document_count"], 2)  # A v2 + D v1
        self.assertEqual(r["obsolete_document_count"], 2)  # A v1 + B v1
        self.assertEqual(r["modified_document_count"], 1)
        self.assertEqual(r["added_document_count"], 1)
        self.assertEqual(r["removed_document_count"], 1)
        self.assertEqual(r["document_coverage"], 1 / 3)
        self.assertEqual(r["details"]["added_document_ids"], ["D"])
        self.assertEqual(r["details"]["removed_document_ids"], ["B"])
        self.assertEqual(r["details"]["modified_documents"][0]["document_id"], "A")
        self.assertEqual((old, new), before)

    def test_same_version_hash_change_distinguished_from_pair_coverage(self):
        old = [doc("A", content="299 MAD")]
        new = [doc("A", content="249 MAD")]
        r = compute_corpus_drift([], new, indexed_documents=old)
        self.assertEqual(r["document_coverage"], 1)
        self.assertEqual(r["verified_document_coverage"], 0)
        self.assertEqual(r["same_version_content_mismatch_count"], 1)
        self.assertEqual(r["modified_document_count"], 1)
        self.assertFalse(r["document_pair_mismatch"])
        self.assertFalse(r["version_mismatch"])

    def test_hash_normalization_preserves_facts(self):
        self.assertEqual(normalized_content_sha256("Café  299\nMAD"),
                         normalized_content_sha256("Cafe\u0301 299 MAD"))
        self.assertNotEqual(normalized_content_sha256("299 MAD"), normalized_content_sha256("249 MAD"))
        self.assertNotEqual(normalized_content_sha256("MAD"), normalized_content_sha256("mad"))

    def test_version_only_change(self):
        old = [doc("A")]
        new = [doc("A", 2, corpus="v3")]
        r = compute_corpus_drift([], new, indexed_documents=old)
        self.assertEqual(r["modified_document_count"], 1)
        self.assertFalse(r["details"]["modified_documents"][0]["content_changed"])
        self.assertEqual(r["document_coverage"], 0)

    def test_missing_index_unknown_not_empty(self):
        r = compute_corpus_drift([], [doc("A")])
        self.assertIsNone(r["missing_document_count"])
        self.assertIsNone(r["document_coverage"])
        self.assertFalse(r["indexed_snapshot_available"])
        r = compute_corpus_drift([], [doc("A")], indexed_documents=[])
        self.assertEqual(r["missing_document_count"], 1)
        self.assertEqual(r["document_coverage"], 0)
        self.assertTrue(r["indexed_snapshot_available"])

    def test_empty_official_snapshot_and_json(self):
        r = compute_corpus_drift([], [], indexed_documents=[doc("A")])
        self.assertEqual(r["obsolete_document_count"], 1)
        self.assertIsNone(r["document_coverage"])
        self.assertIsNone(r["document_semantic_change"])
        json.dumps(r, allow_nan=False)

    def test_duplicate_or_mixed_snapshots_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compute_corpus_drift([], [doc("A"), doc("A", 2)])
        with self.assertRaisesRegex(ValueError, "Mixed"):
            compute_corpus_drift([], [doc("A"), doc("B", corpus="v3")])
        with self.assertRaisesRegex(ValueError, "Mixed"):
            compute_corpus_drift([interaction("q", official="v1")], [doc("A", corpus="v3")])

    def test_semantic_change_optional_and_numeric(self):
        old = [doc("A", content="old")]
        new = [doc("A", 2, "new", "v3")]
        embedder = Mock()
        embedder.encode_passages.return_value = [[1.0, 0.0], [0.0, 1.0]]
        r = compute_corpus_drift([], new, indexed_documents=old, embedder=embedder)
        embedder.encode_passages.assert_called_once_with(["old", "new"])
        self.assertEqual(r["document_semantic_change"], 1)
        self.assertEqual(r["counts"]["document_semantic_change"]["n_observations"], 1)
        self.assertEqual(r["details"]["semantic_changes"][0]["document_id"], "A")
        embedder.reset_mock()
        compute_corpus_drift([], old, indexed_documents=old, embedder=embedder)
        embedder.encode_passages.assert_not_called()


class RetrievalDriftTests(unittest.TestCase):
    def test_stale_retrieval_with_no_stale_citation(self):
        old = hit("A", 1)
        good = hit("B", 1, rank=2)
        current = [interaction("q", hits=[old, good], citations=[good], score=.9)]
        indexed = [doc("A"), doc("B")]
        official = [doc("A", 2, corpus="v3"), doc("B", corpus="v3")]
        r = compute_corpus_drift(current, official, indexed_documents=indexed)
        self.assertEqual(r["stale_retrieval_rate"], .5)
        self.assertEqual(r["stale_query_rate"], 1)
        self.assertEqual(r["stale_citation_rate"], 0)
        self.assertEqual(r["counts"]["stale_retrieval_rate"], {"numerator": 1, "denominator": 2})

    def test_no_citations_does_not_imply_zero_stale_citation(self):
        r = compute_corpus_drift([interaction("q", hits=[hit("A")], score=.9)],
                                 [doc("A", 2, corpus="v3")])
        self.assertEqual(r["stale_retrieval_rate"], 1)
        self.assertIsNone(r["stale_citation_rate"])
        self.assertIsNone(r["missing_document_count"])
        self.assertTrue(r["version_mismatch"])

    def test_same_scores_with_version_drift(self):
        ref = [interaction("a", official="v1", hits=[hit("A")], score=.9),
               interaction("b", official="v1", hits=[hit("A")], score=.8)]
        current = [{**r, "official_corpus_version": "v3"} for r in ref]
        report = compute_corpus_drift(current, [doc("A", 2, corpus="v3")],
                                      indexed_documents=[doc("A")], reference_interactions=ref)
        self.assertEqual(report["retrieval_score_wasserstein"], 0)
        self.assertEqual(report["retrieval_score_ks_statistic"], 0)
        self.assertEqual(report["fixed_query_mean_absolute_score_delta"], 0)
        self.assertEqual(report["counts"]["fixed_query_score_wasserstein"]["n_paired_queries"], 2)
        self.assertEqual(report["stale_retrieval_rate"], 1)

    def test_score_shift_and_fixed_query_selection(self):
        ref = [interaction("a", official="v1", hits=[hit("A")], score=.8),
               interaction("b", official="v1", hits=[hit("A")], score=.7)]
        current = [interaction("a", hits=[hit("A")], score=.6),
                   interaction("c", hits=[hit("A")], score=.5)]
        r = compute_corpus_drift(current, [doc("A", corpus="v3")],
                                 reference_interactions=ref)
        self.assertAlmostEqual(r["retrieval_score_wasserstein"], .2)
        self.assertEqual(r["retrieval_score_ks_statistic"], 1)
        self.assertAlmostEqual(r["fixed_query_mean_score_delta"], -.2)
        self.assertEqual(r["counts"]["fixed_query_score_ks_statistic"]["n_paired_queries"], 1)

    def test_no_scores_or_reference_null(self):
        r = compute_corpus_drift([interaction("a")], [doc("A", corpus="v3")])
        self.assertIsNone(r["retrieval_score_wasserstein"])
        self.assertIsNone(r["retrieval_score_ks_pvalue"])
        self.assertIsNone(r["fixed_query_mean_score_delta"])


class SourceVerificationTests(unittest.TestCase):
    def test_manifest_source_and_exact_chunk_pairs(self):
        documents = [doc("A", content="fiber price"), doc("B")]
        index_manifest = {"corpus_version": "v1", "documents_sha256": "fixture", "document_count": 2}
        corpus_manifest = {"corpus_version": "v1", "documents_sha256": "fixture"}
        chunks = [{"document_id": "A", "version": 1, "text": "fiber"},
                  {"document_id": "B", "version": 1, "text": "content B"}]
        verify_index_source(index_manifest, chunks, documents, corpus_manifest)
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_index_source(index_manifest, chunks[:1], documents, corpus_manifest)
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_index_source(index_manifest, chunks, documents,
                                {**corpus_manifest, "documents_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "does not belong"):
            verify_index_source(index_manifest, [{**chunks[0], "text": "injected"}, chunks[1]],
                                documents, corpus_manifest)


class CalibrationReplayTests(unittest.TestCase):
    def test_replay_uses_recorded_hits_and_validation_only(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from scripts.diagnose_corpus_drift import replay_validation

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            evaluation = data / "evaluation"
            evaluation.mkdir(parents=True)
            run = Path(tmp) / "run"
            run.mkdir()
            rows = [{"query_id": "Q", "query": "fiber?", "official_corpus_version": v,
                     "timestamp": NOW, "answerable": True,
                     "expected_documents": [{"document_id": "A", "version": 1 if v == "v1" else 2}],
                     "reference_answer": "fixture"} for v in ("v1", "v3")]
            raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
            groups = json.dumps({"Q": {"split": "validation", "group_id": "fiber"}}).encode()
            hashes = {"validation_sha256": hashlib.sha256(raw).hexdigest(),
                      "query_groups_sha256": hashlib.sha256(groups).hexdigest()}
            (evaluation / "validation.jsonl").write_bytes(raw)
            (evaluation / "query_groups.json").write_bytes(groups)
            (evaluation / "test.jsonl").write_text("invalid JSON - must never be read")
            (evaluation / "manifest.json").write_text(json.dumps(hashes))
            manifest = {"index_version": "idx-v1-fixture", "corpus_version": "v1"}
            (run / "report.json").write_text(json.dumps({
                "split": "validation", "index_manifest": manifest,
                "official_versions": ["v1", "v3"], "n_unique_questions": 1, "top_k": 5, **hashes}))
            h = hit("A")
            (run / "validation_hits.jsonl").write_text(json.dumps({
                "method": "e5", "query_id": "Q", "hits": [h]}) + "\n")
            chunks = [{"chunk_id": h["chunk_id"], "document_id": "A", "version": 1, "text": "fiber"}]
            replay, _, _ = replay_validation(run, data, ["v1", "v3"], manifest, chunks)
            self.assertEqual(replay["v1"][0]["retrieval_score"], replay["v3"][0]["retrieval_score"])
            self.assertEqual(replay["v3"][0]["official_corpus_version"], "v3")
            self.assertNotIn("expected_documents", replay["v3"][0])
            self.assertEqual(replay["v3"][0]["citations"], [])
            (run / "validation_hits.jsonl").write_text(json.dumps({
                "method": "e5", "query_id": "Q", "hits": [{**h, "version": 2}]}) + "\n")
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                replay_validation(run, data, ["v1", "v3"], manifest, chunks)
