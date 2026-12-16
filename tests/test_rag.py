"""Tests de configuration RAG, sans modele ni appel reseau."""

from pathlib import Path

import pytest
import yaml

from src import config


@pytest.fixture
def config_root(tmp_path, monkeypatch):
    """Isole le YAML et les variables d'environnement de la machine."""
    source = Path(config.__file__).resolve().parents[1] / "configs" / "rag.yaml"
    directory = tmp_path / "configs"
    directory.mkdir()
    (directory / "rag.yaml").write_bytes(source.read_bytes())
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    for field in config.Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    return tmp_path


def test_config_defaults(config_root):
    settings = config.get_settings()
    assert settings.embedding_model == "intfloat/multilingual-e5-small"
    assert settings.device == "cpu"
    assert (settings.top_k, settings.chunk_size, settings.chunk_overlap) == (5, 256, 32)
    assert settings.seed == 42
    assert settings.retrieval_threshold == pytest.approx(0.87)
    assert settings.llm_mode == "deterministic"
    assert settings.allow_cloud_fallback is False
    assert settings.storage_dir == config_root / "storage"


def test_config_env_precedence(config_root, monkeypatch):
    (config_root / ".env").write_text("TOP_K=7\nTRACE_ENABLED=false\n", encoding="utf-8")
    assert config.get_settings().top_k == 7
    assert config.get_settings().trace_enabled is False
    monkeypatch.setenv("TOP_K", "9")
    assert config.get_settings().top_k == 9


@pytest.mark.parametrize("key,value", [
    ("TOP_K", "0"), ("CHUNK_SIZE", "0"), ("CHUNK_OVERLAP", "256"),
    ("RETRIEVAL_THRESHOLD", "1.1"), ("LLM_MODE", "invalid"),
    ("LLM_TOTAL_TIMEOUT_S", "10"), ("LLM_TIMEOUT_S", "inf"),
])
def test_config_rejects_invalid_values(config_root, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="Configuration RAG invalide"):
        config.get_settings()


def test_config_nullable_and_secrets(config_root, monkeypatch):
    (config_root / ".env").write_text(
        "RETRIEVAL_THRESHOLD=null\nGEMINI_API_KEY=secret-test-value\nMISTRAL_API_KEY=\n",
        encoding="utf-8",
    )
    settings = config.get_settings()
    assert settings.retrieval_threshold is None
    assert settings.gemini_api_key == "secret-test-value"
    assert settings.mistral_api_key is None
    assert "secret-test-value" not in repr(settings)
    assert "gemini_api_key" not in settings.model_dump()
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", "0.72")
    assert config.get_settings().retrieval_threshold == pytest.approx(0.72)


def test_config_rejects_secrets_in_yaml(config_root):
    path = config_root / "configs" / "rag.yaml"
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    values["gemini_api_key"] = "not-for-git"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match="pas YAML"):
        config.get_settings()


def test_config_missing_yaml(config_root):
    (config_root / "configs" / "rag.yaml").unlink()
    with pytest.raises(ValueError, match="Impossible de lire"):
        config.get_settings()
