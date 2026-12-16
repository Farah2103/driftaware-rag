from types import SimpleNamespace

from src.llm.providers import providers_from_settings
from api.routes import providers as route


def settings(**overrides):
    values = dict(ollama_model=None, llama_cpp_model=None, gemini_model="gemini-test",
                  mistral_model=None, ollama_base_url="http://127.0.0.1:11434",
                  llama_cpp_base_url="http://127.0.0.1:8080", gemini_api_key="test-key",
                  mistral_api_key=None, allow_cloud_fallback=True, llm_mode="cloud_first")
    values.update(overrides)
    return SimpleNamespace(**values)


def test_missing_models_do_not_create_adapters():
    assert [p.name for p in providers_from_settings(settings())] == ["gemini"]


def test_empty_models():
    assert providers_from_settings(settings(ollama_model=" ", gemini_model="")) == []


def test_status_keeps_all_providers(monkeypatch):
    monkeypatch.setattr(route, "get_settings", lambda: settings())
    result = {p["provider"]: p for p in route.providers()["providers"]}
    assert len(result) == 4
    assert result["gemini"]["available"] is True
    assert result["ollama"]["model"] is None
    assert result["ollama"]["reason"] == "not_configured"
    assert "test-key" not in str(result)


def test_cloud_disabled(monkeypatch):
    monkeypatch.setattr(route, "get_settings", lambda: settings(allow_cloud_fallback=False))
    result = {p["provider"]: p for p in route.providers()["providers"]}
    assert result["gemini"]["available"] is False
    assert result["gemini"]["reason"] == "cloud_disabled"
