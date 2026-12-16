"""Create the shared RAG service lazily. Initialization never calls LLM APIs."""
import os
from functools import lru_cache
from threading import Lock

_service_lock = Lock()


@lru_cache(maxsize=1)
def _build_service():
    from src.config import get_settings
    from src.llm.providers import providers_from_settings
    from src.llm.router import LLMRouter
    from src.rag.embeddings import EmbeddingService
    from src.rag.retriever import Retriever
    from src.rag.pipeline import RAGPipeline

    settings = get_settings()
    # Explicit server-side official version, independent of the active index.
    version = os.environ.get("OFFICIAL_CORPUS_VERSION", "v1")
    embedder = EmbeddingService(settings, local_files_only=True)
    retriever = Retriever(embedder, storage_dir=settings.storage_dir)
    router = LLMRouter(providers_from_settings(settings), settings=settings)
    from src.storage.database import create_database
    from src.storage.repositories import Repository
    from src.rag.persisted import PersistedRAG

    from src.tracking.tracing import RAGTracer, TracedRetriever, TracedRouter, TracedRAG

    tracer = RAGTracer(settings)
    rag = RAGPipeline(TracedRetriever(retriever, tracer), settings=settings,
                      official_corpus_version=version, llm_router=TracedRouter(router, tracer))
    return PersistedRAG(TracedRAG(rag, tracer), Repository(create_database(settings.database_url)))


def get_rag():
    # lru_cache alone permits duplicate concurrent initializations.
    with _service_lock:
        return _build_service()
