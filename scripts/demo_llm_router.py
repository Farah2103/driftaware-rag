"""Offline smoke demo: explicit simulated providers, never real LLM calls."""

import json

from src.llm.base import BaseLLMProvider, ProviderError
from src.llm.router import LLMRouter

SOURCE = {"document_id": "DOC-DEMO", "version": 1, "chunk_id": "demo-1",
          "text": "The fictional NovaTel demo plan costs 299 MAD per month."}
QUESTION = "How much does the demo plan cost?"


class SimulatedProvider(BaseLLMProvider):
    def __init__(self, name, *, failure=False, invalid=False, available=True):
        super().__init__(name, "mock-model")
        self.failure, self.invalid, self.available = failure, invalid, available
        self.calls = 0

    def is_available(self):
        return self.available

    def generate(self, prompt, *, timeout_s=15.):
        self.calls += 1
        if self.failure:
            raise ProviderError("PROVIDER_UNAVAILABLE")
        answer = {"status": "answer", "answer": "The demo plan costs 299 MAD per month.",
                  "citation_chunk_ids": ["fake-source" if self.invalid else "demo-1"]}
        return {"text": json.dumps(answer), "provider": self.name, "model": self.model,
                "latency_ms": 0., "prompt_tokens": None, "completion_tokens": None}


def main():
    print("SIMULATION ONLY: mock providers; no real network or LLM inference.")
    cases = [
        ("deterministic", "deterministic", [SimulatedProvider("ollama")], [SOURCE], False),
        ("local success", "offline", [SimulatedProvider("ollama")], [SOURCE], False),
        ("local provider failure then second local", "local_first",
         [SimulatedProvider("ollama", failure=True), SimulatedProvider("llama_cpp")], [SOURCE], False),
        ("all attempted providers fail", "offline",
         [SimulatedProvider("ollama", failure=True), SimulatedProvider("llama_cpp", failure=True)], [SOURCE], False),
        ("fabricated citation", "offline", [SimulatedProvider("ollama", invalid=True)], [SOURCE], False),
        ("no acceptable source", "local_first", [SimulatedProvider("ollama")], [], False),
        ("cloud not authorized", "cloud_first", [SimulatedProvider("gemini")], [SOURCE], False),
        ("cloud authorized (mock)", "cloud_first", [SimulatedProvider("gemini")], [SOURCE], True),
    ]
    for label, mode, providers, hits, cloud in cases:
        router = LLMRouter(providers, allow_cloud_fallback=cloud)
        result = router.generate(None, query=QUESTION, accepted_hits=hits, mode=mode)
        print(f"{label}: mode={result['generation_mode']} | provider={result['provider']} | "
              f"fallback_used={result['fallback_used']} | attempts={len(result['provider_attempts'])} | "
              f"reason={result['abstention_reason']}")


if __name__ == "__main__":
    main()
