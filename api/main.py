"""Minimal FastAPI app. Merge router registration into an existing app if needed."""
from fastapi import FastAPI
from api.routes.corpus import router as corpus_router
from api.routes.chatbot import router as chatbot_router
from api.routes.providers import router as providers_router

app = FastAPI(title="DriftAware RAG")
app.include_router(chatbot_router)
app.include_router(providers_router)
app.include_router(corpus_router)


@app.get("/health")
def health():
    return {"status": "ok"}
