"""HTTP adapters. Availability checks only configuration; transport is injectable."""

import json
import socket
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler

from src.llm.base import BaseLLMProvider, ProviderError


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _post(url, headers, payload, timeout_s):
    request = Request(url, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout_s) as response:
            raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ProviderError("PROVIDER_ERROR")
            return json.loads(raw.decode("utf-8"))
    except HTTPError as exc:
        code = "PROVIDER_AUTH" if exc.code in (401, 403) else (
            "PROVIDER_RATE_LIMIT" if exc.code == 429 else "PROVIDER_HTTP_ERROR")
        raise ProviderError(code) from None
    except (TimeoutError, socket.timeout):
        raise ProviderError("PROVIDER_TIMEOUT") from None
    except (URLError, ValueError, UnicodeError, OSError):
        raise ProviderError("PROVIDER_ERROR") from None


def _url(base):
    parts = urlsplit(base)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username
            or parts.password or parts.query or parts.fragment):
        raise ValueError("Invalid server URL")
    return base.rstrip("/")


class HTTPProvider(BaseLLMProvider):
    def __init__(self, name, model, *, base_url, api_key=None, transport=None):
        super().__init__(name, model)
        self._base = _url(base_url)
        self._key = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else api_key
        if self._key is not None and not isinstance(self._key, str):
            raise ValueError("Invalid API key")
        if name in ("gemini", "mistral") and urlsplit(self._base).scheme != "https":
            raise ValueError("Cloud providers require HTTPS")
        self._transport = transport or _post

    def is_available(self):
        return bool(self.model.strip() and (self.name in ("ollama", "llama_cpp") or
                                            (self._key and self._key.strip())))

    def generate(self, prompt, *, timeout_s=15.):
        if not self.is_available():
            raise ProviderError("PROVIDER_UNAVAILABLE")
        if not isinstance(prompt, str) or not prompt.strip() or timeout_s <= 0:
            raise ValueError("Invalid prompt or timeout")
        headers = {}
        if self.name == "ollama":
            url, payload = self._base + "/api/generate", {
                "model": self.model, "prompt": prompt, "stream": False, "format": "json"}
        elif self.name == "gemini":
            url = self._base + "/v1beta/models/" + quote(self.model, safe="") + ":generateContent"
            headers["x-goog-api-key"] = self._key
            payload = {"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"responseMimeType": "application/json"}}
        else:
            url = self._base + "/v1/chat/completions"
            if self.name == "mistral":
                headers["Authorization"] = "Bearer " + self._key
            payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                       "stream": False}
        start = perf_counter()
        response = self._transport(url, headers, payload, timeout_s)
        elapsed = (perf_counter() - start) * 1000
        try:
            if self.name == "ollama":
                text = response["response"]
                input_tokens, output_tokens = response.get("prompt_eval_count"), response.get("eval_count")
            elif self.name == "gemini":
                text = response["candidates"][0]["content"]["parts"][0]["text"]
                usage = response.get("usageMetadata", {})
                input_tokens, output_tokens = usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
            else:
                text = response["choices"][0]["message"]["content"]
                usage = response.get("usage") or {}
                input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty result")
            for token in (input_tokens, output_tokens):
                if token is not None and (type(token) is not int or token < 0):
                    raise ValueError("Invalid token count")
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError("PROVIDER_ERROR") from None
        return {"text": text, "provider": self.name, "model": self.model, "latency_ms": elapsed,
                "prompt_tokens": input_tokens, "completion_tokens": output_tokens}


def providers_from_settings(settings, *, transport=None):
    """Instantiate adapters only from existing configured settings; no network call."""
    return [
        HTTPProvider("ollama", settings.ollama_model, base_url=settings.ollama_base_url, transport=transport),
        HTTPProvider("llama_cpp", settings.llama_cpp_model, base_url=settings.llama_cpp_base_url, transport=transport),
        HTTPProvider("gemini", settings.gemini_model, base_url="https://generativelanguage.googleapis.com",
                     api_key=settings.gemini_api_key, transport=transport),
        HTTPProvider("mistral", settings.mistral_model, base_url="https://api.mistral.ai",
                     api_key=settings.mistral_api_key, transport=transport),
    ]
