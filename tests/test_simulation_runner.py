"""Tests sans réseau du runner. Les doubles sont réservés à ces tests."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.run_simulation import CampaignRAG, make_outage_router
from src.monitoring.corpus_drift import compute_corpus_drift
from src.monitoring.health_metrics import compute_health_metrics
from src.rag.persisted import PersistedRAG
from src.rag.pipeline import RAGPipeline
from src.simulation import runner
from src.simulation.scenarios import load_scenarios
from src.storage.database import create_database
from src.storage.repositories import Repository

ROOT = Path(__file__).resolve().parents[1]


class FakeManager:
    def __init__(self, runtime):
        self.settings = SimpleNamespace(storage_dir=runtime)
        self.remediation_lock = RLock()
        self.official = self.indexed = "v1"

    def set_official_version(self, version):
        self.official = version

    def get_active_index(self):
        return {"index_version": "idx-" + self.indexed, "corpus_version": self.indexed}

    def documents(self, version):
        return [{"document_id": "D1", "version": 2 if version == "v3" else 1,
                 "content": "New fee" if version == "v3" else "Old fee",
                 "corpus_version": version, "status": "active",
                 "valid_from": "2026-01-01T00:00:00Z", "valid_to": None}]

    def get_official_snapshot(self):
        return self.documents(self.official), {"corpus_version": self.official}

    def inspect_candidate(self, index):
        version = index.removeprefix("idx-")
        return {"corpus_version": version}, self.documents(version)


class FakeEmbedder:
    def encode_queries(self, texts):
        return [[1., 0.] for _ in texts]

    def encode_passages(self, texts):
        return [[1., 0.] for _ in texts]


class FakePipeline:
    def __init__(self, calls, manager=None, fail=False):
        self.calls, self.manager, self.fail = calls, manager, fail

    def answer(self, query, *, context, mode):
        self.calls.append((query, dict(context), mode))
        if self.fail:
            raise RuntimeError("test failure")
        return {**context, "query": query, "status": "ok", "nlp_status": "ready",
                "predicted_intent": "invoices", "is_ood": None,
                "indexed_corpus_version": self.manager.indexed if self.manager else "v1", "retrieval_score": None,
                "retrieved_documents": [], "accepted_chunk_ids": [], "citations": [],
                "generation_mode": "abstention", "latency_ms": 1., "fallback_used": False,
                "provider_attempts": [], "requested_mode": mode}


class FakeTracker:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def log_run(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.fail:
            raise OSError("tracking down")
        return "run-" + str(len(self.calls))


def fake_traffic(scenario, *, seed, n_queries):
    return [dict(query_id=f"Q-{scenario['code']}-{i}", query=f"question {i}",
                 language="en", intent="SECRET_LABEL", category="BILLING", topic="billing",
                 is_ood=False, expected_documents=[], answerable=False, reference_answer=None,
                 week=scenario["week"], scenario=scenario["code"],
                 timestamp=scenario["timestamp"],
                 official_corpus_version=scenario["official_corpus_version"])
            for i in range(n_queries)]


def fake_alerts(report, thresholds):
    if report["official_corpus_version"] == report["indexed_corpus_version"]:
        return []
    code = "KNOWLEDGE_GAP" if report["official_corpus_version"] == "v2" else "CORPUS_STALE"
    return [{"alert_id": f"A-{report['week']}", "campaign_id": report["campaign_id"],
             "week": report["week"], "phase": report["phase"], "code": code,
             "status": "open", "severity": "warning"}]


def fake_remediation(manager, repository, alerts, campaign_id, week):
    manager.indexed = manager.official
    result = {"remediation_id": f"REM-{week}", "campaign_id": campaign_id,
              "week": week, "status": "applied"}
    repository.save_remediation(result)
    return result


def fake_services():
    return SimpleNamespace(
        fit_lexical=lambda texts: object(),
        compute_query_drift=lambda ref, current, **kw: {"lexical_distance": None, "counts": {}},
        compute_semantic_drift=lambda ref, current, **kw: {"centroid_cosine_distance": None},
        compute_health_metrics=compute_health_metrics,
        compute_corpus_drift=compute_corpus_drift,
        compute_llm_metrics=lambda rows: {"fallback_rate": None, "counts": {}},
        evaluate_alerts=fake_alerts,
    )


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        (self.data / "processed").mkdir(parents=True)
        (self.data / "processed/train.csv").write_text("query\ntraining query\n", encoding="utf-8")
        self.reports = self.root / "reports"
        self.manager = FakeManager(self.reports / "C1/runtime")
        self.repo = Repository(create_database("sqlite:///" + (self.root / "app.db").as_posix()))
        self.calls = []
        self.rag = CampaignRAG(PersistedRAG(FakePipeline(self.calls, self.manager), self.repo),
                               PersistedRAG(FakePipeline(self.calls, self.manager), self.repo), ["llm_outage"])
        self.tracker = FakeTracker()
        options = dict(campaign_id="C1", n_queries=3, data_dir=str(self.data),
                       report_dir=str(self.reports), lock_dir=str(self.root / "storage"),
                       thresholds={"test_only": True})
        self.scenarios = [dict(s, **options) for s in load_scenarios(ROOT / "configs/scenarios.yaml")]
        self.patches = [
            patch.object(runner, "load_science", return_value=fake_services()),
            patch.object(runner, "generate_traffic", side_effect=fake_traffic),
            patch.object(runner, "_remediate", side_effect=fake_remediation),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def run_campaign(self):
        return runner.run_campaign(self.scenarios, rag=self.rag, repository=self.repo,
                                   tracker=self.tracker, embedder=FakeEmbedder(),
                                   index_manager=self.manager)

    def test_full_campaign_replays_and_persistence(self):
        result = self.run_campaign()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["completed_weeks"], 8)
        self.assertEqual(len(result["remediations"]), 2)
        reports = self.repo.list_reports(campaign_id="C1")
        self.assertEqual(len(reports), 8)
        self.assertEqual(len(self.tracker.calls), 8)
        self.assertEqual(len(self.calls), 24)
        self.assertEqual(len({ctx["request_id"] for _, ctx, _ in self.calls}), 24)
        for _, context, mode in self.calls:
            self.assertNotIn("intent", context)
            self.assertNotIn("expected_documents", context)
            if context["week"] == 8:
                self.assertEqual(mode, "offline")
        for a, b in ((4, 5), (6, 7)):
            def read(week):
                path = self.data / f"traffic/C1/S{week:02d}.jsonl"
                return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            for before, after in zip(read(a), read(b)):
                for key in ("query_id", "query", "expected_documents", "answerable"):
                    self.assertEqual(before[key], after[key])
        by_week = {r["week"]: r for r in reports}
        self.assertEqual(by_week[4]["phase"], "before")
        self.assertEqual(by_week[5]["phase"], "after")
        self.assertEqual(by_week[5]["indexed_corpus_version"], "v2")
        self.assertEqual(by_week[7]["indexed_corpus_version"], "v3")
        self.assertTrue(by_week[8]["simulated_provider_failure"])
        self.assertTrue((self.reports / "C1/campaign.json").is_file())
        self.assertFalse((self.root / "storage/.rag-simulation.lock").exists())
        self.assertEqual(len(self.repo.list_interactions(campaign_id="C1")), 24)

    def test_tracking_failure_keeps_local_reports(self):
        self.tracker.fail = True
        result = self.run_campaign()
        self.assertIn("MLflow indisponible ou non configuré", result["warnings"])
        report = json.loads((self.reports / "C1/weekly_01_normal.json").read_text(encoding="utf-8"))
        self.assertIsNone(report["tracking_run_id"])
        self.assertEqual(report["tracking_status"], "degraded")

    def test_busy_and_missing_outage_are_rejected(self):
        with runner.campaign_lock(self.root / "storage"):
            with self.assertRaises(runner.CampaignBusy):
                self.run_campaign()
        self.rag.supports_simulated_outage = False
        with self.assertRaisesRegex(ValueError, "providers"):
            self.run_campaign()
        self.assertIsNone(self.repo.get_campaign("C1"))

    def test_failure_is_persisted_and_lock_released(self):
        self.rag.normal = PersistedRAG(FakePipeline(self.calls, fail=True), self.repo)
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            self.run_campaign()
        self.assertEqual(self.repo.get_campaign("C1")["status"], "failed")
        self.assertFalse((self.root / "storage/.rag-simulation.lock").exists())

    def test_original_index_cannot_be_used(self):
        self.manager.settings.storage_dir = self.root / "production"
        with self.assertRaisesRegex(ValueError, "runtime"):
            self.run_campaign()


class TestManualRemediationLock(unittest.TestCase):
    def test_manual_reindex_is_blocked_during_campaign(self):
        from api.routes.corpus import ReindexRequest, reindex
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as temporary:
            service = Mock()
            service.manager.settings.storage_dir = Path(temporary)
            with runner.campaign_lock(temporary):
                with self.assertRaises(HTTPException) as error:
                    reindex(ReindexRequest(corpus_version="v1"), service=service)
            self.assertEqual(error.exception.status_code, 409)
            service.reindex.assert_not_called()


    def test_manual_cli_is_blocked_during_campaign(self):
        from scripts import run_remediation
        with tempfile.TemporaryDirectory() as temporary:
            settings = SimpleNamespace(storage_dir=Path(temporary))
            with runner.campaign_lock(temporary), patch(
                    "src.config.get_settings", return_value=settings), patch(
                    "sys.argv", ["run_remediation", "--official-version", "v1"]), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    run_remediation.main()
            self.assertEqual(error.exception.code, 2)


class TestPipelineOutage(unittest.TestCase):
    def test_real_guard_and_router_with_test_retriever(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "corpus/v1"
            folder.mkdir(parents=True)
            doc = dict(document_id="D1", version=1, title="Fiber", category="SUBSCRIPTION",
                       language="en", content="Fiber costs 299 MAD per month.",
                       valid_from="2026-01-01T00:00:00Z", valid_to=None,
                       status="active", source="fixture")
            raw = (json.dumps(doc) + "\n").encode("utf-8")
            (folder / "documents.jsonl").write_bytes(raw)
            (folder / "manifest.json").write_text(json.dumps(dict(
                schema_version=1, corpus_version="v1", effective_at="2026-01-01T00:00:00Z",
                document_count=1, documents_sha256=hashlib.sha256(raw).hexdigest())),
                encoding="utf-8")
            hit = dict(chunk_id="C1", document_id="D1", version=1, title="Fiber",
                       category="SUBSCRIPTION", language="en", text=doc["content"],
                       corpus_version="v1", score=.95, rank=1)
            retriever = Mock()
            retriever.search_with_manifest.return_value = (
                [hit], {"index_version": "idx-v1", "corpus_version": "v1"})
            settings = SimpleNamespace(data_dir=root, top_k=5, retrieval_threshold=.8,
                                       llm_mode="deterministic")
            repo = Repository(create_database("sqlite:///" + (root / "app.db").as_posix()))
            normal = PersistedRAG(RAGPipeline(retriever, settings=settings), repo)
            outage = PersistedRAG(RAGPipeline(retriever, settings=settings,
                                               llm_router=make_outage_router()), repo)
            rag = CampaignRAG(normal, outage, ["llm_outage"])
            context = dict(campaign_id="C", request_id="R1", query_id="Q1", week=8,
                           scenario="llm_outage", timestamp="2026-02-23T10:00:00Z",
                           official_corpus_version="v1")
            with patch("socket.create_connection", side_effect=AssertionError("network forbidden")):
                result = rag.answer("How much is fiber?", context=context, mode="offline")
            self.assertEqual(result["status"], "ok")
            self.assertTrue(result["fallback_used"])
            self.assertEqual(result["generation_mode"], "fallback")
            self.assertEqual(len(result["provider_attempts"]), 2)
            self.assertEqual(len(repo.list_interactions(campaign_id="C")), 1)


class TestOutageRouter(unittest.TestCase):
    def test_real_router_uses_failing_local_providers(self):
        router = make_outage_router()
        hits = [{"chunk_id": "C1", "document_id": "D1", "version": 1, "text": "Approved fact."}]
        with patch("socket.create_connection", side_effect=AssertionError("network forbidden")):
            result = router.generate(None, query="Question?", accepted_hits=hits, mode="offline")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["generation_mode"], "fallback")
        self.assertEqual([x["provider"] for x in result["provider_attempts"]], ["ollama", "llama_cpp"])
        self.assertTrue(all(x["status"] == "error" for x in result["provider_attempts"]))


if __name__ == "__main__":
    unittest.main()
