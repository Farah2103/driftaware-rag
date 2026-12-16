"""API tests using a fake pipeline and configuration."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from api.main import app
from api.services import get_rag


class ChatAPITests(unittest.TestCase):
    def setUp(self):
        self.rag = Mock()
        app.dependency_overrides[get_rag] = lambda: self.rag
        self.client = TestClient(app)
        self.addCleanup(app.dependency_overrides.clear)
        self.addCleanup(self.client.close)

    def test_chat_filters_raw_text(self):
        self.rag.answer.return_value = {"status": "ok", "answer": "Price",
            "retrieved_documents": [{"chunk_id": "C", "text": "private", "score": .9}]}
        response = self.client.post("/v1/chat", json={"query": "Price?", "mode": "offline"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("text", response.json()["retrieved_documents"][0])
        self.rag.answer.assert_called_once_with("Price?", mode="offline")

    def test_invalid_request(self):
        for body in ({"query": " "}, {"query": "x", "mode": "invalid"}):
            self.assertEqual(self.client.post("/v1/chat", json=body).status_code, 422)
        self.rag.answer.assert_not_called()

    def test_pipeline_error(self):
        self.rag.answer.return_value = {"status": "error", "error_code": "RETRIEVAL_ERROR"}
        self.assertEqual(self.client.post("/v1/chat", json={"query": "x"}).status_code, 503)

    def test_provider_status_no_secrets(self):
        settings = SimpleNamespace(llm_mode="deterministic", allow_cloud_fallback=False)
        provider = Mock(name="provider")
        provider.name, provider.model = "gemini", "test"
        provider.is_available.return_value = True
        with patch("api.routes.providers.get_settings", return_value=settings), patch(
                "api.routes.providers.providers_from_settings", return_value=[provider]):
            response = self.client.get("/v1/providers")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["providers"][0]["available"])
        provider.generate.assert_not_called()
