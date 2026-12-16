"""Minimal FastAPI app. Merge router registration into an existing app if needed."""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from api.routes.monitoring import router as monitoring_router
from api.routes.simulation import router as simulation_router
from api.routes.corpus import router as corpus_router
from api.routes.chatbot import router as chatbot_router
from api.routes.providers import router as providers_router

app = FastAPI(title="DriftAware RAG")
app.include_router(chatbot_router)
app.include_router(providers_router)
app.include_router(corpus_router)
app.include_router(monitoring_router)
app.include_router(simulation_router)


@app.get("/health")
def health():
    from src.config import get_settings
    settings = get_settings()
    storage = Path(settings.storage_dir)
    return {"status": "ok", "components": {
        "database": "available" if (storage/"app.db").is_file() else "not_initialized",
        "index": "available" if (storage/"indexes/CURRENT.json").is_file() else "not_initialized",
        "nlp": "available" if (storage/"models/nlp/manifest.json").is_file() else "unavailable",
        "tracking_uri_configured": bool(settings.mlflow_tracking_uri)}}

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

@app.get("/ready")
def ready():
    try:
        from api.services import get_rag
        get_rag()
        from api.services import get_remediation_service
        return {"status":"ready", "components":get_remediation_service().versions()}
    except Exception:
        raise HTTPException(503,detail={"code":"NOT_READY","message":"Check local E5 and index"})

@app.get("/",include_in_schema=False)
def home():
    return FileResponse(FRONTEND/"index.html")

@app.get("/{page}",include_in_schema=False)
def page_view(page:str):
    if page not in {"chatbot","dashboard","simulation","alerts"}:
        raise HTTPException(404)
    return FileResponse(FRONTEND/(page+".html"))
