"""Configuration commune, sans chargement de modele ni reseau a l'import."""

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    """Parametres valides, immuables et partages entre les composants."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    data_dir: Path
    storage_dir: Path
    seed: int = Field(ge=0)
    embedding_model: str = Field(min_length=1)
    embedding_revision: str | None
    device: str = Field(min_length=1)
    top_k: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    retrieval_threshold: float | None = Field(ge=-1, le=1)
    llm_mode: Literal["deterministic", "offline", "local_first", "cloud_first"]
    llm_provider: Literal["gemini", "mistral", "ollama", "llama_cpp"] | None
    allow_cloud_fallback: bool
    gemini_api_key: str | None = Field(repr=False, exclude=True)
    gemini_model: str | None
    mistral_api_key: str | None = Field(repr=False, exclude=True)
    mistral_model: str | None
    ollama_base_url: str = Field(min_length=1)
    ollama_model: str | None
    llama_cpp_base_url: str = Field(min_length=1)
    llama_cpp_model: str | None
    llm_timeout_s: float = Field(gt=0, allow_inf_nan=False)
    llm_total_timeout_s: float = Field(gt=0, allow_inf_nan=False)
    mlflow_tracking_uri: str = Field(min_length=1)
    trace_enabled: bool
    database_url: str = Field(min_length=1, repr=False)

    @model_validator(mode="after")
    def validate_consistency(self) -> "Settings":
        """Verifie les relations entre les parametres."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.llm_total_timeout_s < self.llm_timeout_s:
            raise ValueError("llm_total_timeout_s must be >= llm_timeout_s")
        return self


# Seuls ces champs peuvent etre explicitement mis a null via l'environnement.
_NULLABLE = {
    "embedding_revision", "retrieval_threshold", "llm_provider",
    "gemini_api_key", "gemini_model", "mistral_api_key", "mistral_model",
    "ollama_model", "llama_cpp_model",
}


def get_settings() -> Settings:
    """Charge YAML < .env < environnement systeme et valide la configuration.

    Les chemins de donnees sont resolus depuis la racine du depot.
    Aucun repertoire, fichier, modele ou client reseau n'est cree ici.
    """
    config_path = PROJECT_ROOT / "configs" / "rag.yaml"
    try:
        with config_path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Impossible de lire la configuration: {config_path}") from exc

    if not isinstance(raw, dict):
        raise ValueError("rag.yaml doit contenir un mapping YAML")
    values = dict(raw)
    for key in ("gemini_api_key", "mistral_api_key"):
        if values.get(key) is not None:
            raise ValueError(f"{key} doit etre defini dans .env ou l'environnement, pas YAML")

    env_path = PROJECT_ROOT / ".env"
    local = dotenv_values(env_path, interpolate=False) if env_path.is_file() else {}

    # Ne pas importer les variables etrangeres au schema de configuration.
    for field in Settings.model_fields:
        env_key = field.upper()
        if env_key in os.environ:
            value = os.environ[env_key]
        elif local.get(env_key) is not None:
            value = local[env_key]
        else:
            continue
        if field in _NULLABLE and value.strip().lower() in {"", "null", "none"}:
            values[field] = None
        else:
            values[field] = value

    for key in ("data_dir", "storage_dir"):
        if key in values:
            path = values[key]
            if not isinstance(path, (str, Path)) or not str(path).strip():
                raise ValueError(f"Chemin invalide: {key}")
            values[key] = (PROJECT_ROOT / Path(path)).resolve()

    try:
        return Settings.model_validate(values)
    except ValidationError as exc:
        # Ne pas inclure les entrees brutes (elles peuvent contenir des secrets).
        errors = "; ".join(
            f"{'.'.join(map(str, error['loc'])) or 'configuration'}: {error['msg']}"
            for error in exc.errors(include_input=False, include_context=False, include_url=False)
        )
        raise ValueError(f"Configuration RAG invalide: {errors}") from None
