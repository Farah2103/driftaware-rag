import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.storage.database import create_database, database_path, StorageError
from src.storage.repositories import Repository
from src.rag.persisted import PersistedRAG


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "nested" / "app.db"
        self.db = create_database("sqlite:///" + self.path.as_posix())
        self.repo = Repository(self.db)
        self.record = {"request_id": "r1", "timestamp": "2026-02-09T00:00:00Z",
                       "campaign_id": "c1", "week": 1, "query": "email me at test@example.com",
                       "retrieved_documents": [{"chunk_id": "c", "text": "source", "score": .9}],
                       "citations": [{"chunk_id": "c"}]}

    def test_save_idempotence_filters_redaction(self):
        self.repo.save_interaction(self.record)
        self.repo.save_interaction(self.record)
        self.assertEqual(len(self.repo.list_interactions(campaign_id="c1", week=1)), 1)
        self.assertEqual(self.repo.list_interactions(campaign_id="other"), [])
        saved = self.repo.list_interactions()[0]
        self.assertNotIn("test@example.com", json.dumps(saved))
        self.assertNotIn("text", saved["retrieved_documents"][0])
        self.assertIn("text", self.record["retrieved_documents"][0])
        with self.assertRaises(StorageError):
            self.repo.save_interaction({**self.record, "query": "different"})

    def test_all_contract_tables(self):
        self.repo.save_campaign({"campaign_id": "c1", "status": "running"})
        self.assertEqual(self.repo.get_campaign("c1")["status"], "running")
        self.assertIsNone(self.repo.get_campaign("missing"))
        for phase in ("before", "after"):
            self.repo.save_report({"campaign_id": "c1", "week": 1, "phase": phase})
        self.assertEqual(len(self.repo.list_reports(campaign_id="c1")), 2)
        self.repo.save_alerts([{"alert_id": "a1", "campaign_id": "c1"}])
        self.assertEqual(len(self.repo.list_alerts(campaign_id="c1")), 1)
        self.repo.save_remediation({"remediation_id": "r", "campaign_id": "c1"})
        self.repo.set_state("official_version", "v3")
        self.assertEqual(self.repo.get_state("official_version"), "v3")
        self.assertIsNone(self.repo.get_state("missing"))

    def test_service_saves_once_and_propagates_failure(self):
        rag = Mock()
        rag.answer.return_value = self.record
        repo = Mock()
        service = PersistedRAG(rag, repo)
        self.assertEqual(service.answer("q", mode="offline"), self.record)
        repo.save_interaction.assert_called_once_with(self.record)
        repo.save_interaction.side_effect = StorageError("failure")
        with self.assertRaises(StorageError):
            service.answer("q")

    def test_reject_unsupported_urls_and_limits(self):
        for url in ("postgresql://host", "sqlite:///:memory:", "sqlite:///", "sqlite:///a?x=1"):
            with self.assertRaises(ValueError):
                database_path(url)
        with self.assertRaises(ValueError):
            self.repo.list_interactions(limit=0)

    def test_reopen_and_wal(self):
        self.repo.save_interaction(self.record)
        reopened = Repository(create_database("sqlite:///" + self.path.as_posix()))
        self.assertEqual(len(reopened.list_interactions()), 1)
        with self.db.connection() as conn:
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
