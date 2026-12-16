"""Provider configuration status. Does not contact providers or reveal keys."""
from fastapi import APIRouter
from src.llm.base import PROVIDER_NAMES
from src.llm.providers import providers_from_settings

router = APIRouter(prefix="/v1", tags=["providers"])


def get_settings():
    from src.config import get_settings as load_settings
    return load_settings()


@router.get("/providers")
def providers():
    settings = get_settings()
    configured_providers = {p.name: p for p in providers_from_settings(settings)}
    entries = []
    for name in PROVIDER_NAMES:
        provider = configured_providers.get(name)
        configured = provider is not None and provider.is_available()
        permitted = name not in ("gemini", "mistral") or settings.allow_cloud_fallback
        entries.append({"provider": name, "model": provider.model if provider else None,
                        "available": bool(configured and permitted),
                        "reason": "cloud_disabled" if not permitted else
                                  "configured_unchecked" if configured else "not_configured"})
    return {"providers": entries, "default_mode": settings.llm_mode}
