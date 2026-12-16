"""Offline tests for orchestration, gates and immutable index management."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.evaluation.candidate import (
    DEFAULT_QUALITY_POLICY, calibration_valid, collect_validation_interactions, evaluate_candidate,
)
from src.monitoring.remediation import REQUIRED_GATES, apply_remediation, plan_remediation
from src.rag.index_manager import IndexManager

DATE = "2026-02-09T10:00:00Z"
OLD = "idx-v1-fixture"
NEW = "idx-v3-fixture"


def manifest(index_version=NEW, version="v3"):
    return {"index_version": index_version, "corpus_version": version,
            "documents_sha256": "a" * 64, "chunks_sha256": "b" * 64, "index_sha256": "c" * 64,
            "embedding_model": "fixture", "embedding_revision": "d" * 40,
            "dimension": 384, "chunk_size": 256, "overlap": 32}


def plan():
    return {**plan_remediation([], official_version="v3", deployed_version="v1"),
            "old_index_version": OLD}


def evaluation(gates=None):
    return {"old_index_version": OLD, "candidate_index_version": NEW, "official_corpus_version": "v3",
            "before": {}, "after": {},
            "gates": gates if gates is not None else {k: {"passed": True} for k in REQUIRED_GATES}}


class OrchestrationTests(unittest.TestCase):
    def test_version_mismatch_and_stale_alert_trigger_reindex(self):
        self.assertEqual(plan()["action"], "reindex")
        result = plan_remediation([{"code": "CORPUS_STALE", "status": "open"}],
                                  official_version="v1", deployed_version="v1")
        self.assertTrue(result["should_reindex"])

    def test_query_drift_and_outage_do_not_reindex(self):
        for code, action in (("QUERY_DRIFT", "monitor"), ("SEMANTIC_DRIFT", "monitor"),
                             ("LLM_OUTAGE", "fallback"), ("KNOWLEDGE_GAP", "review_corpus"),
                             ("RETRIEVAL_DEGRADED", "review_retrieval")):
            result = plan_remediation([{"code": code}], official_version="v1", deployed_version="v1")
            self.assertEqual(result["action"], action)
            self.assertFalse(result["should_reindex"])
        r = plan_remediation([{"code": "CORPUS_STALE", "status": "resolved"}],
                             official_version="v1", deployed_version="v1")
        self.assertFalse(r["should_reindex"])

    def test_all_gates_pass_activation_once_in_order(self):
        recorder = Mock()
        recorder.build.return_value = manifest()
        recorder.evaluate.return_value = evaluation()
        result = apply_remediation(plan(), build_candidate=recorder.build,
                                   evaluate_candidate=recorder.evaluate, activate_candidate=recorder.activate)
        self.assertEqual(result["status"], "applied")
        self.assertEqual([c[0] for c in recorder.method_calls], ["build", "evaluate", "activate"])
        recorder.build.assert_called_once_with("v3")
        recorder.activate.assert_called_once_with(NEW)
        json.dumps(result, allow_nan=False)

    def test_each_required_gate_and_unknown_gate_blocks(self):
        for key in REQUIRED_GATES:
            for invalid in (False, None, 1):
                gates = evaluation()["gates"]
                gates[key]["passed"] = invalid
                activate = Mock()
                result = apply_remediation(plan(), build_candidate=Mock(return_value=manifest()),
                                           evaluate_candidate=Mock(return_value=evaluation(gates)),
                                           activate_candidate=activate)
                self.assertEqual(result["status"], "rejected")
                self.assertIn(key, result["blocked_gates"])
                activate.assert_not_called()
        gates = evaluation()["gates"]
        del gates["recall"]
        activate = Mock()
        r = apply_remediation(plan(), build_candidate=Mock(return_value=manifest()),
                              evaluate_candidate=Mock(return_value=evaluation(gates)), activate_candidate=activate)
        self.assertIn("recall", r["blocked_gates"])
        activate.assert_not_called()

    def test_preview_gate_blocks_even_when_required_gates_pass(self):
        ev = evaluation()
        ev["gates"]["activation_requested"] = {"passed": False}
        activate = Mock()
        result = apply_remediation(plan(), build_candidate=Mock(return_value=manifest()),
                                   evaluate_candidate=Mock(return_value=ev), activate_candidate=activate)
        self.assertEqual(result["status"], "rejected")
        activate.assert_not_called()

    def test_invalid_candidate_or_evaluation_does_not_activate(self):
        for candidate, ev in ((manifest(version="v2"), evaluation()),
                              (manifest(index_version=OLD), evaluation()),
                              (manifest(), {**evaluation(), "candidate_index_version": OLD})):
            activate = Mock()
            result = apply_remediation(plan(), build_candidate=Mock(return_value=candidate),
                                       evaluate_candidate=Mock(return_value=ev), activate_candidate=activate)
            self.assertEqual(result["status"], "failed")
            activate.assert_not_called()

    def test_callback_failures_and_no_reindex(self):
        build, evaluate, activate = Mock(side_effect=RuntimeError("secret")), Mock(), Mock()
        r = apply_remediation(plan(), build_candidate=build, evaluate_candidate=evaluate, activate_candidate=activate)
        self.assertEqual(r["reason"], "build_candidate_failed")
        self.assertNotIn("secret", json.dumps(r))
        evaluate.assert_not_called()
        activate.assert_not_called()
        r = apply_remediation(plan(), build_candidate=Mock(return_value=manifest()),
                              evaluate_candidate=Mock(side_effect=RuntimeError()), activate_candidate=activate)
        self.assertEqual(r["reason"], "evaluate_candidate_failed")
        activate.assert_not_called()
        r = apply_remediation(plan(), build_candidate=Mock(return_value=manifest()),
                              evaluate_candidate=Mock(return_value=evaluation()),
                              activate_candidate=Mock(side_effect=OSError()))
        self.assertEqual(r["reason"], "activate_candidate_failed")
        build = Mock()
        other = plan_remediation([], official_version="v1", deployed_version="v1")
        r = apply_remediation(other, build_candidate=build, evaluate_candidate=evaluate, activate_candidate=activate)
        self.assertEqual(r["status"], "rejected")
        build.assert_not_called()


def doc(did, version=1, corpus="v3"):
    return {"document_id": did, "version": version, "content": f"{did} {version}",
            "status": "active", "valid_from": "2026-01-05T00:00:00Z",
            "valid_to": None, "corpus_version": corpus}


def ref(did, version):
    return {"document_id": did, "version": version}


def label(qid, expected):
    return {"query_id": qid, "query": f"question {qid}", "official_corpus_version": "v3",
            "timestamp": DATE, "week": 6, "scenario": "stale_corpus",
            "answerable": bool(expected), "expected_documents": expected,
            "reference_answer": "fixture" if expected else None}


def hit(did, version):
    return {**ref(did, version), "score": .9, "rank": 1, "chunk_id": f"{did}-{version}-0"}


def interaction(qid, index, hit_value=None, emit=False):
    hits = [hit_value] if hit_value else []
    return {"query_id": qid, "query": f"question {qid}", "official_corpus_version": "v3",
            "indexed_corpus_version": "v1" if index == OLD else "v3",
            "index_version": index, "timestamp": DATE, "status": "ok",
            "retrieved_documents": hits, "retrieval_score": .9 if hits else None,
            "accepted_chunk_ids": [hit_value["chunk_id"]] if emit else [],
            "citations": [hit_value] if emit else [], "generation_mode": "fallback" if emit else "abstention",
            "latency_ms": 10, "is_ood": None, "requested_mode": "deterministic",
            "provider_attempts": [], "fallback_used": False}


def calibration_report():
    return {"split": "validation", "validation_sha256": "valid", "query_groups_sha256": "groups",
            "top_k": 5, "human_review_status": "reviewed",
            "official_documents_sha256": {"v3": "a" * 64}, "index_manifest": manifest(),
            "calibration": {"status": "candidate_found", "recommended_threshold": .85,
                            "selected": {"eligible": True, "threshold": .85,
                                         "wrong_source_rate": 0.0, "n_answered_groups": 2},
                            "selected_by_official_version": {"v3": {}},
                            "selection_policy": {"max_wrong_source_rate": .1, "min_answer_groups": 2}}}


class CandidateGateTests(unittest.TestCase):
    def setUp(self):
        self.labels = [label("stable", [ref("A", 1)]), label("changed", [ref("B", 2)]), label("unknown", [])]
        self.official = [doc("A"), doc("B", 2)]
        self.old_docs = [doc("A", corpus="v1"), doc("B", 1, "v1")]
        self.before = [interaction("stable", OLD, hit("A", 1), True),
                       interaction("changed", OLD, hit("B", 1)), interaction("unknown", OLD)]
        self.after = [interaction("stable", NEW, hit("A", 1), True),
                      interaction("changed", NEW, hit("B", 2), True), interaction("unknown", NEW)]

    def run_evaluation(self, **kwargs):
        defaults = dict(official_documents=self.official, indexed_before=self.old_docs,
                        indexed_after=self.official, old_manifest=manifest(OLD, "v1"),
                        candidate_manifest=manifest(), group_by_query={a["query_id"]: a["query_id"] for a in self.labels},
                        threshold=.85, validation_sha256="valid", query_groups_sha256="groups",
                        raw_top_k=5, human_review_status="reviewed", calibration_report=calibration_report(),
                        quality_policy={**DEFAULT_QUALITY_POLICY, "min_answer_groups": 2},
                        quality_policy_approved=True, activation_requested=True)
        return evaluate_candidate(self.labels, self.before, self.after, **{**defaults, **kwargs})

    def test_candidate_improvement_with_reviewed_fixture_passes(self):
        r = self.run_evaluation()
        self.assertEqual(r["before"]["health"]["recall_at_5"], .5)
        self.assertEqual(r["after"]["health"]["recall_at_5"], 1)
        self.assertTrue(all(g["passed"] for g in r["gates"].values()))
        self.assertFalse(r["factual_accuracy_evaluated"])

    def test_null_threshold_never_passes_even_with_perfect_retrieval(self):
        self.after = [interaction("stable", NEW, hit("A", 1)), interaction("changed", NEW, hit("B", 2)),
                      interaction("unknown", NEW)]
        r = self.run_evaluation(threshold=None, calibration_report=None)
        self.assertTrue(r["gates"]["recall"]["passed"])
        self.assertFalse(r["gates"]["stale_citations"]["passed"])
        self.assertFalse(r["gates"]["source_quality"]["passed"])
        self.assertFalse(r["gates"]["threshold_calibrated"]["passed"])
        self.assertEqual(r["after"]["health"]["abstention_rate"], 1)
        self.assertIsNone(r["after"]["health"]["stale_citation_rate"])

    def test_pending_review_scope_and_policy_block(self):
        for kwargs in ({"human_review_status": "pending"}, {"validation_sha256": "different"},
                       {"threshold": .86}, {"calibration_report": None}):
            self.assertFalse(self.run_evaluation(**kwargs)["gates"]["threshold_calibrated"]["passed"])
        self.assertFalse(self.run_evaluation(quality_policy_approved=False)["gates"]["quality_policy_approved"]["passed"])
        self.assertFalse(self.run_evaluation(activation_requested=False)["gates"]["activation_requested"]["passed"])

    def test_regression_gate_detects_stable_query_loss(self):
        self.after[0] = interaction("stable", NEW, hit("B", 2), True)
        r = self.run_evaluation()
        self.assertFalse(r["gates"]["regression"]["passed"])
        self.assertEqual(r["gates"]["regression"]["lost_hit_query_ids"], ["stable"])

    def test_wrong_index_and_incomplete_keys_rejected(self):
        self.after[0]["index_version"] = OLD
        with self.assertRaisesRegex(ValueError, "Wrong index"):
            self.run_evaluation()
        self.after.pop(0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.run_evaluation()

    def test_collection_does_not_leak_truth(self):
        rag = Mock()
        rag.answer.return_value = self.after[0]
        collect_validation_interactions(rag, self.labels[:1], NEW)
        context = rag.answer.call_args.kwargs["context"]
        self.assertEqual(set(context), {"query_id", "official_corpus_version", "timestamp", "week", "scenario"})
        self.assertNotIn("expected_documents", context)


class IndexManagerTests(unittest.TestCase):
    def test_activation_checks_compatibility_and_old_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "indexes").mkdir()
            pointer = root / "indexes" / "CURRENT.json"
            pointer.write_text(json.dumps({"schema_version": 1, "index_version": OLD, "corpus_version": "v1"}))
            settings = SimpleNamespace(data_dir=root, storage_dir=root, top_k=5, chunk_size=256, chunk_overlap=32)
            manager = IndexManager(Mock(), settings=settings)
            with patch.object(manager, "_snapshot", return_value=(root, [], {"documents_sha256": "a" * 64})):
                manager.set_official_version("v3")
                with patch("src.rag.index_manager.build_index", return_value=manifest()) as build:
                    candidate = manager.build_candidate("v3")
                    build.assert_called_once()
                self.assertEqual(manager.get_active_index()["index_version"], OLD)
                with patch.object(manager, "inspect_candidate", return_value=(manifest(version="v1"), [])), \
                     patch("src.rag.index_manager.activate_index") as activate:
                    with self.assertRaisesRegex(ValueError, "obsolete"):
                        manager.activate_candidate(NEW)
                    activate.assert_not_called()
                with patch.object(manager, "inspect_candidate", return_value=(candidate, [])), \
                     patch("src.rag.index_manager.activate_index") as activate:
                    with self.assertRaisesRegex(ValueError, "changed since"):
                        manager.activate_candidate(NEW, expected_old_index_version="idx-other")
                    with self.assertRaisesRegex(ValueError, "manifest changed"):
                        manager.activate_candidate(NEW, expected_manifest={})
                    activate.assert_not_called()
                    manager.activate_candidate(NEW, expected_old_index_version=OLD, expected_manifest=candidate)
                    activate.assert_called_once_with(NEW, storage_dir=root)
