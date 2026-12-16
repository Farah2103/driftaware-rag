"""Provider interface shared by local and cloud adapters."""

from abc import ABC, abstractmethod

LOCAL_PROVIDERS = ("ollama", "llama_cpp")
CLOUD_PROVIDERS = ("gemini", "mistral")
PROVIDER_NAMES = LOCAL_PROVIDERS + CLOUD_PROVIDERS


class ProviderError(RuntimeError):
    """Technical failure; only safe fixed codes may be exposed in logs."""

    def __init__(self, code="PROVIDER_ERROR"):
        super().__init__(code)
        self.code = code


class BaseLLMProvider(ABC):
    def __init__(self, name: str, model: str):
        if name not in PROVIDER_NAMES or not isinstance(model, str) or not model.strip():
            raise ValueError("Invalid provider or model")
        self.name = name
        self.model = model

    @abstractmethod
    def is_available(self) -> bool:
        """Local configuration check only. No network calls or secret logging."""

    @abstractmethod
    def generate(self, prompt: str, *, timeout_s: float = 15.) -> dict:
        """Return text, provider, model, latency_ms, prompt_tokens, completion_tokens.

        Adapters must honor timeout_s, including connect/read timeouts.
        Raise a technical exception on failure; never return error-as-text.
        """
