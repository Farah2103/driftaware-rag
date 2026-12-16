"""Offline regression tests of real pipeline orchestration with injected policies."""

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.validate_reranking_pipeline import expected_citations, summarize_validation
from src.rag.pipeline import RAGPipeline
from src.rag.reranking_policy import ExperimentalRerankingPolicy

DATE = "2026-02-09T00:00:00Z"


def doc(id_, text, version=1):
    return dict(document_id=id_, version=version, title=id_, language="en", category="SERVICES",
                content=text, valid_from=DATE, valid_to=None, status="active", source="fixture")


def write_corpus(data, version, docs):
    root = data / "corpus" / version
    root.mkdir(parents=True)
    raw = "".join(json.dumps(d)+"\n" for d in docs).encode()
    (root / "documents.jsonl").write_bytes(raw)
    manifest = dict(schema_version=1, corpus_version=version, effective_at=DATE,
                    document_count=len(docs), documents_sha256=hashlib.sha256(raw).hexdigest())
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def chunk(d):
    return {**{k: d[k] for k in ("document_id", "version", "title", "category", "language")},
            "chunk_id": d["document_id"]+"-chunk", "text": d["content"], "corpus_version": "v3"}


def hit(c, score, rank):
    return {**c, "score": score, "rank": rank}


def annotation(qid, query, expected=None):
    return dict(query_id=qid, query=query, official_corpus_version="v3", timestamp=DATE,
                week=7, scenario="fixture", answerable=expected is not None,
                reference_answer=expected["text"] if expected else None,
                expected_documents=[{"document_id": expected["document_id"], "version": expected["version"]}]
                if expected else [])


class RerankingPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.a = doc("A", "fiber price 299 MAD")
        self.b = doc("B", "mobile data 10 GB")
        self.chunks = [chunk(self.a), chunk(self.b)]
        self.official = write_corpus(self.data, "v3", [self.a, self.b])
        self.manifest = {"index_version": "idx-v3-fixture", "corpus_version": "v3",
                         "documents_sha256": self.official["documents_sha256"], "chunk_count": 2}
        selected = {"threshold": .8, "eligible": True, "wrong_source_rate": 0.,
                    "n_answered_groups": 1, "n_emitted": 1, "n_relevant_source_answers": 1,
                    "n_wrong_source_answers": 0, "n_wrong_unanswerable_answers": 0,
                    "correct_source_coverage": 1.0}
        chosen = {"policy_id": "hybrid-a0.05-m0.01", "status": "candidate_found",
                  "recommended_raw_threshold": .8, "alpha": .05, "min_margin": .01,
                  "selected": selected}
        self.report = {"schema_version": 1, "split": "validation", "status": "candidate_found",
                       "baseline_calibration_reproduced": True, "deployment_approved": False,
                       "index_manifest": deepcopy(self.manifest), "official_versions": ["v3"],
                       "official_documents_sha256": {"v3": self.official["documents_sha256"]},
                       "raw_top_k": 5, "selected_policy": chosen, "policies": [deepcopy(chosen)],
                       "policy_search": {"lexical_weights": [.05, .10, .20],
                                         "minimum_margins": [0, .01, .02],
                                         "max_wrong_source_rate": .10, "min_answer_groups": 1}}
        self.policy = ExperimentalRerankingPolicy(self.report, self.chunks, self.manifest)
        self.settings = SimpleNamespace(data_dir=self.data, top_k=5,
                                        llm_mode="deterministic", retrieval_threshold=None)
        self.retriever = Mock()
        self.hits = [hit(self.chunks[1], .91, 1), hit(self.chunks[0], .90, 2)]
        self.retriever.search_with_manifest.return_value = self.hits, self.manifest
        self.pipeline = RAGPipeline(self.retriever, settings=self.settings,
                                    official_corpus_version="v3", experimental_reranking=self.policy)

    def ask(self, query="fiber price", qid="Q1", pipeline=None):
        return (pipeline or self.pipeline).answer(query, context={
            "query_id": qid, "timestamp": DATE, "official_corpus_version": "v3"})

    def test_hybrid_selects_correct_source_and_preserves_raw_hits(self):
        hits = deepcopy(self.hits)
        r = self.ask()
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["generation_mode"], "fallback")
        self.assertEqual(r["answer"], self.a["content"])
        self.assertEqual(r["accepted_chunk_ids"], ["A-chunk"])
        self.assertEqual(r["citations"][0]["chunk_id"], "A-chunk")
        self.assertEqual(r["retrieval_score"], .91)
        self.assertEqual(r["retrieved_documents"], hits)
        self.assertEqual(self.hits, hits)
        json.dumps(r, allow_nan=False)

    def test_default_pipeline_still_uses_null_config(self):
        regular = RAGPipeline(self.retriever, settings=self.settings, official_corpus_version="v3")
        r = self.ask(pipeline=regular)
        self.assertEqual(r["abstention_reason"], "threshold_not_calibrated")
        self.assertEqual(r["citations"], [])

    def test_margin_rejection(self):
        r = self.ask("unknown")
        self.assertEqual(r["abstention_reason"], "reranking_margin_not_met")
        self.assertEqual(r["citations"], [])

    def test_raw_cutoff_rejects_chosen_source_without_substitution(self):
        self.retriever.search_with_manifest.return_value = (
            [hit(self.chunks[1], .81, 1), hit(self.chunks[0], .79, 2)], self.manifest)
        r = self.ask()
        self.assertEqual(r["abstention_reason"], "reranking_raw_threshold_not_met")
        self.assertEqual(r["citations"], [])

    def test_other_index_or_top_k_abstains(self):
        self.retriever.search_with_manifest.return_value = self.hits, {**self.manifest, "index_version": "idx-v3-new"}
        self.assertEqual(self.ask()["abstention_reason"], "reranking_scope_mismatch")
        self.retriever.search_with_manifest.return_value = self.hits, self.manifest
        self.settings.top_k = 3
        self.assertEqual(self.ask()["abstention_reason"], "reranking_scope_mismatch")

    def test_changed_official_snapshot_abstains(self):
        p = self.data / "corpus" / "v3"
        for f in p.iterdir():
            f.unlink()
        p.rmdir()
        write_corpus(self.data, "v3", [doc("A", "fiber price 100 MAD", 2), self.b])
        self.assertEqual(self.ask()["abstention_reason"], "reranking_scope_mismatch")

    def test_guard_never_promotes_stale_source(self):
        accepted, reason = self.policy.select("fiber price", self.hits,
            index_manifest=self.manifest, official_manifest=self.official,
            official_documents=[doc("A", "fiber price 100 MAD", 2), self.b],
            top_k=5, timestamp=DATE)
        self.assertEqual(accepted, [])
        self.assertEqual(reason, "reranking_margin_not_met")

    def test_tampered_raw_hit_errors(self):
        self.retriever.search_with_manifest.return_value = (
            [{**self.hits[0], "text": "changed"}, self.hits[1]], self.manifest)
        r = self.ask()
        self.assertEqual(r["status"], "error")
        self.assertEqual(r["error_code"], "RERANKING_ERROR")
        self.assertEqual(r["citations"], [])

    def test_wrong_report_scope_refused(self):
        report = deepcopy(self.report)
        report["official_versions"] = ["v1", "v3"]
        with self.assertRaises(ValueError):
            ExperimentalRerankingPolicy(report, self.chunks, self.manifest)

    def test_ineligible_policy_refused(self):
        report = deepcopy(self.report)
        report["selected_policy"]["selected"]["wrong_source_rate"] = .2
        report["policies"] = [deepcopy(report["selected_policy"])]
        with self.assertRaises(ValueError):
            ExperimentalRerankingPolicy(report, self.chunks, self.manifest)

    def test_validation_compares_live_decisions_and_metrics(self):
        labels = [annotation("Q1", "fiber price", self.chunks[0]), annotation("Q2", "unknown")]
        groups = {"Q1": "G1", "Q2": "G2"}
        rows = [self.ask(), self.ask("unknown", "Q2")]
        expected = {("Q1", "v3"): "A-chunk", ("Q2", "v3"): None}
        result = summarize_validation(rows, labels, groups, [self.a, self.b], self.report, expected)
        self.assertEqual(result["status"], "pipeline_validation_passed")
        self.assertEqual(result["source_metrics"]["wrong_source_rate"], 0)
        self.assertFalse(result["deployment_approved"])
        expected[("Q2", "v3")] = "B-chunk"
        result = summarize_validation(rows, labels, groups, [self.a, self.b], self.report, expected)
        self.assertEqual(result["status"], "pipeline_validation_failed")
        self.assertEqual(result["n_replay_mismatches"], 1)

    def test_replay_cutoff_applied_to_selected_source(self):
        p = self.data / "decisions.jsonl"
        pid = self.report["selected_policy"]["policy_id"]
        p.write_text("\n".join(json.dumps({"policy_id": pid, "query_id": q,
            "official_version": "v3", "selected_chunk_id": cid, "selected_raw_e5_score": score})
            for q, cid, score in [("Q1", "A-chunk", .8), ("Q2", "B-chunk", .79)]), encoding="utf-8")
        self.assertEqual(expected_citations(p, pid, .8, [annotation("Q1", "fiber"), annotation("Q2", "mobile")]),
                         {("Q1", "v3"): "A-chunk", ("Q2", "v3"): None})
