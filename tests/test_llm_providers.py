import unittest

from src.llm.base import ProviderError
from src.llm.providers import HTTPProvider
from src.llm.router import LLMRouter

SOURCE = {"document_id": "D", "version": 1, "chunk_id": "C", "text": "Price 10 MAD"}
VALID = '{"status":"answer","answer":"10 MAD","citation_chunk_ids":["C"]}'


class AdapterTests(unittest.TestCase):
    def test_all_providers_request_and_parse(self):
        fixtures = {
            "ollama": {"response": VALID, "prompt_eval_count": 4, "eval_count": 3},
            "llama_cpp": {"choices": [{"message": {"content": VALID}}], "usage": {"prompt_tokens": 4, "completion_tokens": 3}},
            "mistral": {"choices": [{"message": {"content": VALID}}], "usage": {"prompt_tokens": 4, "completion_tokens": 3}},
            "gemini": {"candidates": [{"content": {"parts": [{"text": VALID}]}}], "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 3}},
        }
        for name, fixture in fixtures.items():
            calls = []
            def transport(url, headers, payload, timeout):
                calls.append((url, headers, payload, timeout))
                return fixture
            p = HTTPProvider(name, "model", base_url="https://example.test", api_key="secret", transport=transport)
            result = p.generate("prompt", timeout_s=2)
            self.assertEqual(result["text"], VALID)
            self.assertEqual(result["prompt_tokens"], 4)
            self.assertEqual(calls[0][3], 2)
            self.assertNotIn("secret", calls[0][0])
            self.assertIn("api/generate" if name == "ollama" else
                          "generateContent" if name == "gemini" else "chat/completions", calls[0][0])

    def test_missing_cloud_key_and_invalid_response(self):
        cloud = HTTPProvider("gemini", "model", base_url="https://example.test")
        self.assertFalse(cloud.is_available())
        with self.assertRaises(ProviderError):
            cloud.generate("prompt")
        local = HTTPProvider("ollama", "model", base_url="http://localhost:11434",
                             transport=lambda *args: {"response": ""})
        with self.assertRaises(ProviderError):
            local.generate("prompt")

    def test_cloud_disabled_through_router(self):
        calls = []
        cloud = HTTPProvider("gemini", "model", base_url="https://example.test", api_key="secret",
                             transport=lambda *args: calls.append(args))
        router = LLMRouter([cloud])
        result = router.generate(None, query="price?", accepted_hits=[SOURCE], mode="cloud_first")
        self.assertEqual(calls, [])
        self.assertEqual(result["generation_mode"], "fallback")

    def test_no_insecure_cloud(self):
        with self.assertRaises(ValueError):
            HTTPProvider("mistral", "model", base_url="http://example.test", api_key="secret")
