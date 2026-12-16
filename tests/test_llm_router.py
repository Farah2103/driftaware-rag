"""Mock-only routing, deadlines, citation validation and safe integration."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.demo_llm_router import SimulatedProvider, SOURCE, QUESTION
from src.llm.base import ProviderError
from src.llm.prompts import build_grounded_prompt, parse_grounded_output, InvalidLLMOutput
from src.llm.router import LLMRouter
from src.rag.pipeline import RAGPipeline


class SlowProvider(SimulatedProvider):
    def generate(self, prompt, *, timeout_s=15.):
        time.sleep(.20)
        return super().generate(prompt, timeout_s=timeout_s)


class AbstainingProvider(SimulatedProvider):
    def generate(self, prompt, *, timeout_s=15.):
        result = super().generate(prompt, timeout_s=timeout_s)
        result["text"] = json.dumps({"status": "abstain", "answer": "", "citation_chunk_ids": []})
        return result


class RouterTests(unittest.TestCase):
    def call(self, providers, mode="offline", hits=None, **kwargs):
        router = LLMRouter(providers, **kwargs)
        return router.generate(None, query=QUESTION, accepted_hits=[SOURCE] if hits is None else hits, mode=mode)

    def test_deterministic_no_provider_call(self):
        local = SimulatedProvider("ollama")
        result = self.call([local], "deterministic")
        self.assertEqual(result["generation_mode"], "fallback")
        self.assertFalse(result["fallback_used"])
        self.assertEqual(local.calls, 0)

    def test_no_accepted_sources_no_provider_call(self):
        local = SimulatedProvider("ollama")
        result = self.call([local], hits=[])
        self.assertEqual(result["generation_mode"], "abstention")
        self.assertEqual(result["citations"], [])
        self.assertEqual(local.calls, 0)

    def test_local_generation(self):
        result = self.call([SimulatedProvider("ollama")])
        self.assertEqual(result["generation_mode"], "llm")
        self.assertEqual(result["citations"], [{"document_id": "DOC-DEMO", "version": 1, "chunk_id": "demo-1"}])
        self.assertEqual(result["provider_attempts"][0]["status"], "ok")

    def test_offline_never_cloud_even_if_enabled(self):
        cloud = SimulatedProvider("gemini")
        result = self.call([cloud], allow_cloud_fallback=True)
        self.assertEqual(cloud.calls, 0)
        self.assertEqual(result["provider_attempts"], [])

    def test_cloud_first_requires_permission(self):
        cloud, local = SimulatedProvider("gemini"), SimulatedProvider("ollama")
        result = self.call([cloud, local], "cloud_first")
        self.assertEqual(result["provider"], "ollama")
        self.assertEqual(cloud.calls, 0)

    def test_cloud_first_approved_and_preferred_in_tier(self):
        cloud, other, local = SimulatedProvider("gemini"), SimulatedProvider("mistral"), SimulatedProvider("ollama")
        result = self.call([cloud, other, local], "cloud_first",
                           allow_cloud_fallback=True, preferred_provider="mistral")
        self.assertEqual(result["provider"], "mistral")
        self.assertEqual(local.calls, 0)
        self.assertEqual(cloud.calls, 0)

    def test_local_first_prefers_local_even_with_cloud_favorite(self):
        local, cloud = SimulatedProvider("ollama"), SimulatedProvider("gemini")
        result = self.call([local, cloud], "local_first",
                           allow_cloud_fallback=True, preferred_provider="gemini")
        self.assertEqual(result["provider"], "ollama")
        self.assertEqual(cloud.calls, 0)

    def test_failure_then_second_provider(self):
        result = self.call([SimulatedProvider("ollama", failure=True), SimulatedProvider("llama_cpp")])
        self.assertEqual(result["provider"], "llama_cpp")
        self.assertEqual([a["status"] for a in result["provider_attempts"]], ["error", "ok"])
        self.assertFalse(result["fallback_used"])

    def test_all_failures_fallback(self):
        result = self.call([SimulatedProvider("ollama", failure=True), SimulatedProvider("llama_cpp", failure=True)])
        self.assertEqual(result["answer"], SOURCE["text"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(result["provider_attempts"]), 2)

    def test_unavailable_provider_is_not_an_attempt(self):
        result = self.call([SimulatedProvider("ollama", available=False)])
        self.assertEqual(result["generation_mode"], "fallback")
        self.assertEqual(result["provider_attempts"], [])
        self.assertFalse(result["fallback_used"])

    def test_invalid_citation_abstains(self):
        result = self.call([SimulatedProvider("ollama", invalid=True)])
        self.assertEqual(result["generation_mode"], "abstention")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["provider_attempts"][0]["error_code"], "INVALID_LLM_OUTPUT")

    def test_invalid_output_then_valid_provider(self):
        result = self.call([SimulatedProvider("ollama", invalid=True), SimulatedProvider("llama_cpp")])
        self.assertEqual(result["generation_mode"], "llm")
        self.assertEqual(result["provider"], "llama_cpp")

    def test_valid_explicit_abstention_stops_routing(self):
        other = SimulatedProvider("llama_cpp")
        result = self.call([AbstainingProvider("ollama"), other])
        self.assertEqual(result["abstention_reason"], "llm_abstained")
        self.assertEqual(other.calls, 0)
        self.assertEqual(result["provider"], "ollama")

    def test_timeout_returns_and_total_budget_blocks_second_provider(self):
        other = SimulatedProvider("llama_cpp")
        tick = time.perf_counter()
        result = self.call([SlowProvider("ollama"), other], timeout_s=.035, total_timeout_s=.035)
        self.assertLess(time.perf_counter() - tick, .19)
        self.assertEqual(result["provider_attempts"][0]["error_code"], "PROVIDER_TIMEOUT")
        self.assertEqual(other.calls, 0)
        self.assertTrue(result["fallback_used"])

    def test_timeout_can_try_next_provider_within_budget(self):
        result = self.call([SlowProvider("ollama"), SimulatedProvider("llama_cpp")],
                           timeout_s=.035, total_timeout_s=.30)
        self.assertEqual(result["provider"], "llama_cpp")
        self.assertEqual(result["provider_attempts"][0]["error_code"], "PROVIDER_TIMEOUT")

    def test_error_secrets_not_logged(self):
        provider = SimulatedProvider("ollama")
        provider.generate = Mock(side_effect=ProviderError("private-api-key"))
        result = self.call([provider])
        self.assertNotIn("private-api-key", json.dumps(result))
        self.assertEqual(result["provider_attempts"][0]["error_code"], "PROVIDER_ERROR")

    def test_invalid_json_and_duplicate_ids(self):
        for text in ('not JSON', '{"status":"answer","answer":"x","citation_chunk_ids":[]}',
                     '{"status":"answer","answer":"x","citation_chunk_ids":["demo-1","demo-1"]}',
                     '{"status":"answer","answer":"x","answer":"y","citation_chunk_ids":["demo-1"]}'):
            with self.subTest(text=text), self.assertRaises(InvalidLLMOutput):
                parse_grounded_output(text, [SOURCE])

    def test_prompt_contains_only_approved_source_fields(self):
        prompt = build_grounded_prompt(QUESTION, [{**SOURCE, "score": .9, "reference_answer": "SECRET_LABEL"}])
        self.assertNotIn("SECRET_LABEL", prompt)
        self.assertIn("untrusted data", prompt)
        router = LLMRouter([SimulatedProvider("ollama")])
        with self.assertRaises(ValueError):
            router.generate("unsafe prompt", query=QUESTION, accepted_hits=[SOURCE], mode="offline")


class PipelineLLMTests(unittest.TestCase):
    def setUp(self):
        import hashlib
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        p = root / "corpus" / "v1"
        p.mkdir(parents=True)
        date = "2026-01-01T00:00:00Z"
        doc = dict(document_id=SOURCE["document_id"], version=1, title="Demo", category="SERVICES",
                   language="en", content=SOURCE["text"], status="active", valid_from=date,
                   valid_to=None, source="fixture")
        raw = (json.dumps(doc)+"\n").encode()
        (p / "documents.jsonl").write_bytes(raw)
        (p / "manifest.json").write_text(json.dumps(dict(schema_version=1, corpus_version="v1",
            effective_at=date, document_count=1, documents_sha256=hashlib.sha256(raw).hexdigest())), encoding="utf-8")
        self.settings = SimpleNamespace(data_dir=root, retrieval_threshold=.8, top_k=5, llm_mode="deterministic")
        self.retriever = Mock()
        self.retriever.search_with_manifest.return_value = ([{**SOURCE, "score": .9, "rank": 1}],
                                                          {"corpus_version": "v1", "index_version": "idx-v1-test"})
        self.provider = SimulatedProvider("ollama")
        self.pipeline = RAGPipeline(self.retriever, settings=self.settings, llm_router=LLMRouter([self.provider]))

    def test_actual_pipeline_routes_accepted_hits(self):
        result = self.pipeline.answer(QUESTION, mode="offline")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["generation_mode"], "llm")
        self.assertEqual(result["accepted_chunk_ids"], ["demo-1"])
        self.assertEqual(result["retrieval_score"], .9)

    def test_guard_reject_never_calls_provider(self):
        self.settings.retrieval_threshold = None
        result = self.pipeline.answer(QUESTION, mode="offline")
        self.assertEqual(result["generation_mode"], "abstention")
        self.assertEqual(result["abstention_reason"], "threshold_not_calibrated")
        self.assertEqual(self.provider.calls, 0)

    def test_deterministic_pipeline_unchanged(self):
        result = self.pipeline.answer(QUESTION)
        self.assertEqual(result["generation_mode"], "fallback")
        self.assertEqual(self.provider.calls, 0)
