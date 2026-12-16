"""Budgeted LLM routing; deterministic default; no cloud without opt-in."""

from math import isfinite
from queue import Queue, Empty
from threading import Lock, Thread
from time import perf_counter

from src.llm.base import (
    BaseLLMProvider, ProviderError, LOCAL_PROVIDERS, CLOUD_PROVIDERS, PROVIDER_NAMES,
)
from src.llm.fallback import generate_fallback
from src.llm.prompts import build_grounded_prompt, parse_grounded_output, InvalidLLMOutput

MODES = ("deterministic", "offline", "local_first", "cloud_first")
SAFE_ERRORS = {"PROVIDER_ERROR", "PROVIDER_TIMEOUT", "PROVIDER_UNAVAILABLE",
               "PROVIDER_AUTH", "PROVIDER_RATE_LIMIT", "PROVIDER_HTTP_ERROR"}


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _usage(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Invalid token usage")
    return value


class LLMRouter:
    """Inject providers; no adapter is initialized or contacted by default.

    Availability checks are configuration-only. Each adapter must implement
    transport timeouts. An additional wait deadline protects the caller if
    the adapter hangs; one in-flight operation per provider prevents runaway
    parallel calls. Python cannot forcibly cancel a running provider thread.
    """

    def __init__(self, providers=(), *, settings=None, allow_cloud_fallback=None,
                 preferred_provider=None, timeout_s=None, total_timeout_s=None):
        self._providers = {}
        for provider in providers:
            if not isinstance(provider, BaseLLMProvider) or provider.name in self._providers:
                raise ValueError("Unique BaseLLMProvider implementations required")
            self._providers[provider.name] = provider
        cloud = getattr(settings, "allow_cloud_fallback", False) if allow_cloud_fallback is None else allow_cloud_fallback
        preferred = getattr(settings, "llm_provider", "auto") if preferred_provider is None else preferred_provider
        timeout = getattr(settings, "llm_timeout_s", 15.) if timeout_s is None else timeout_s
        total = getattr(settings, "llm_total_timeout_s", 45.) if total_timeout_s is None else total_timeout_s
        if type(cloud) is not bool or preferred not in (None, "auto", *PROVIDER_NAMES):
            raise ValueError("Invalid cloud permission or preferred provider")
        if not _positive(timeout) or not _positive(total):
            raise ValueError("Timeouts must be finite and positive")
        self._cloud, self._preferred = cloud, preferred
        self._timeout, self._total = timeout, total
        self._busy = {name: Lock() for name in self._providers}

    def _order(self, mode):
        def preferred_first(tier):
            return sorted(tier, key=lambda name: name != self._preferred)
        local = preferred_first(LOCAL_PROVIDERS)
        cloud = preferred_first(CLOUD_PROVIDERS) if self._cloud else []
        if mode == "offline":
            return local
        if mode == "cloud_first":
            return cloud + local
        return local + cloud

    def _invoke(self, provider, prompt, timeout):
        """Bound caller wait even if an adapter ignores the cooperative timeout."""
        lock = self._busy[provider.name]
        if not lock.acquire(blocking=False):
            return None, False
        result = Queue(maxsize=1)

        def call():
            try:
                value = (True, provider.generate(prompt, timeout_s=timeout))
            except Exception as exc:
                value = (False, exc)
            finally:
                lock.release()
            result.put(value)

        thread = Thread(target=call, daemon=True)
        try:
            thread.start()
        except Exception:
            lock.release()
            raise
        try:
            success, value = result.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError("Provider deadline exceeded") from exc
        if not success:
            raise value
        return value, True

    def generate(self, prompt: str | None, *, query: str, accepted_hits: list[dict], mode: str) -> dict:
        if mode not in MODES:
            raise ValueError("Invalid mode")
        fallback = generate_fallback(accepted_hits)
        default = {**fallback, "provider_attempts": [], "fallback_used": False,
                   "prompt_tokens": None, "completion_tokens": None,
                   "abstention_reason": "no_acceptable_hits" if not accepted_hits else None}
        if mode == "deterministic" or not accepted_hits:
            return default
        canonical_prompt = build_grounded_prompt(query, accepted_hits)
        if prompt is not None and prompt != canonical_prompt:
            raise ValueError("Prompt must match approved sources and question")
        attempts = []
        start = perf_counter()
        malformed = False
        for name in self._order(mode):
            remaining = self._total - (perf_counter() - start)
            if remaining <= 0:
                break
            provider = self._providers.get(name)
            if provider is None:
                continue
            try:
                available = provider.is_available() is True
            except Exception:
                available = False  # configuration check only, no generation attempted
            if not available:
                continue
            remaining = self._total - (perf_counter() - start)
            if remaining <= 0:
                break
            timeout = min(self._timeout, remaining)
            tick = perf_counter()
            code = None
            try:
                result, invoked = self._invoke(provider, canonical_prompt, timeout)
                if not invoked:  # an earlier timed-out invocation is still running
                    continue
                if perf_counter() - tick > timeout or perf_counter() - start > self._total:
                    raise TimeoutError("Provider deadline exceeded")
                if (not isinstance(result, dict) or result.get("provider") != name
                        or result.get("model") != provider.model
                        or type(result.get("latency_ms")) not in (int, float)
                        or not isfinite(result["latency_ms"]) or result["latency_ms"] < 0
                        or not {"text", "prompt_tokens", "completion_tokens"}.issubset(result)):
                    raise InvalidLLMOutput("Invalid provider response")
                try:
                    prompt_tokens = _usage(result["prompt_tokens"])
                    completion_tokens = _usage(result["completion_tokens"])
                    response = parse_grounded_output(result["text"], accepted_hits)
                except (ValueError, TypeError, RecursionError) as exc:
                    raise InvalidLLMOutput("Invalid generation payload") from exc
            except InvalidLLMOutput:
                malformed, code = True, "INVALID_LLM_OUTPUT"
            except TimeoutError:
                code = "PROVIDER_TIMEOUT"
            except ProviderError as exc:
                code = exc.code if exc.code in SAFE_ERRORS else "PROVIDER_ERROR"
            except Exception:
                code = "PROVIDER_ERROR"
            attempts.append({"provider": name, "model": provider.model,
                             "status": "ok" if code is None else "error",
                             "latency_ms": (perf_counter() - tick) * 1000, "error_code": code})
            if code is None:
                return {**response, "provider": name, "model": provider.model,
                        "provider_attempts": attempts, "fallback_used": False,
                        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
        if malformed:
            # Do not treat a fabricated citation as a successful generation.
            return {**generate_fallback([]), "provider_attempts": attempts, "fallback_used": False,
                    "prompt_tokens": None, "completion_tokens": None,
                    "abstention_reason": "invalid_llm_output"}
        # No availability check is itself an LLM attempt. Technical failures
        # after an attempted generation use the deterministic verified excerpt.
        return {**default, "provider_attempts": attempts, "fallback_used": bool(attempts)}
