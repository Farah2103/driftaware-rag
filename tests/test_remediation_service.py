"""Offline tests for corpus administration and remediation orchestration."""
import os
import tempfile
import unittest
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.corpus import router, get_remediation_service
from src.monitoring.remediation import REQUIRED_GATES
from src.monitoring.remediation_service import RemediationService


class RemediationServiceTests(unittest.TestCase):
    def setUp(self):
        self.old = {"index_version": "idx-v1-old", "corpus_version": "v1"}
        self.new = {"index_version": "idx-v3-new", "corpus_version": "v3",
                    "documents_sha256": "a" * 64, "chunks_sha256": "b" * 64,
                    "index_sha256": "c" * 64}
        self.manager = Mock()
        self.manager.remediation_lock = RLock()
        self.manager.official_version = "v3"
        self.manager.settings = SimpleNamespace(data_dir="data", storage_dir="storage",
                                                retrieval_threshold=0.8, top_k=5)
        self.manager.get_active_index.return_value = self.old
        self.manager.get_official_snapshot.return_value = ([], {"documents_sha256": "a" * 64})
        self.manager.build_candidate.return_value = self.new
        self.manager.inspect_candidate.side_effect = lambda index: (
            self.new if index == "idx-v3-new" else self.old, [])
        self.repo = Mock()
        self.service = RemediationService(self.manager, self.repo)

    def run_remediation(self, blocked=False):
        validation = ([{"query": "fixture"}], {"q": "group"},
                      {"source_corpora": {"v3": {"documents_sha256": "a" * 64}},
                       "provenance": {"human_review_status": "reviewed"}}, "vsha", "gsha")

        def evaluate(*args, **kwargs):
            gates = {name: {"passed": True} for name in REQUIRED_GATES}
            if blocked:
                gates["recall"]["passed"] = False
            return {"old_index_version": "idx-v1-old", "candidate_index_version": "idx-v3-new",
                    "official_corpus_version": "v3", "before": {}, "after": {}, "gates": gates}

        with patch("scripts.calibrate_retrieval.read_validation", return_value=validation), \
             patch("src.evaluation.candidate.collect_validation_interactions", return_value=[]), \
             patch("src.evaluation.candidate.evaluate_candidate", side_effect=evaluate), \
             patch("src.rag.pipeline.RAGPipeline"), patch("src.rag.retriever.Retriever"), \
             patch("src.tracking.experiment_tracker.ExperimentTracker") as tracker, \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop("REMEDIATION_CALIBRATION_RUN", None)
            tracker.return_value.log_run.return_value = "run-123"
            return self.service.run_for_alerts([{"code": "CORPUS_STALE"}],
                                               campaign_id="campaign-1", week=2)

    def test_passed_gates_activate_once_and_audit(self):
        result = self.run_remediation()
        self.assertEqual(result["status"], "applied")
        self.manager.activate_candidate.assert_called_once_with(
            "idx-v3-new", expected_old_index_version="idx-v1-old", expected_manifest=self.new)
        self.repo.save_remediation.assert_called_once_with(result)
        self.repo.set_state.assert_called_once()

    def test_failed_gate_never_activates(self):
        result = self.run_remediation(blocked=True)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("recall", result["blocked_gates"])
        self.manager.activate_candidate.assert_not_called()

    def test_wrong_official_version_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.reindex("v2")
        self.manager.build_candidate.assert_not_called()

    def test_mixed_campaigns_are_rejected(self):
        with self.assertRaises(ValueError):
            self.service.run_for_alerts([{"code": "QUERY_DRIFT", "campaign_id": "a"},
                                         {"code": "CORPUS_STALE", "campaign_id": "b"}])
        self.manager.build_candidate.assert_not_called()


class CorpusRouteTests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.storage = tempfile.TemporaryDirectory()
        self.addCleanup(self.storage.cleanup)
        self.service.manager.settings.storage_dir = Path(self.storage.name)
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.dependency_overrides[get_remediation_service] = lambda: self.service
        self.client = TestClient(self.app)
        self.env = patch.dict(os.environ, {"CORPUS_ADMIN_TOKEN": "test-only-token"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.client.close)

    def test_versions(self):
        self.service.versions.return_value = {"official_version": "v3", "indexed_version": "v1"}
        self.assertEqual(self.client.get("/v1/corpus/versions").status_code, 200)

    def test_reindex_requires_token(self):
        response = self.client.post("/v1/corpus/reindex", json={"corpus_version": "v3"})
        self.assertEqual(response.status_code, 403)
        self.service.reindex.assert_not_called()

    def test_rejected_gates_return_conflict(self):
        self.service.reindex.return_value = {"status": "rejected", "reason": "quality_gates_not_met"}
        response = self.client.post("/v1/corpus/reindex", json={"corpus_version": "v3"},
                                    headers={"X-Admin-Token": "test-only-token"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"], "QUALITY_GATES_BLOCKED")

    def test_invalid_version_is_rejected(self):
        response = self.client.post("/v1/corpus/reindex", json={"corpus_version": "../v3"},
                                    headers={"X-Admin-Token": "test-only-token"})
        self.assertEqual(response.status_code, 422)
        self.service.reindex.assert_not_called()
