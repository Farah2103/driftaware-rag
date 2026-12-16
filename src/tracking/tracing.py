"""Privacy-conscious, optional MLflow spans for the RAG service."""
import logging
import re
from contextlib import contextmanager
from threading import Lock

from src.tracking.mlflow_config import configure_mlflow

log = logging.getLogger(__name__)


def _identifier(value):
    # Only bounded identifiers; never include user text, prompts or passages.
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value) else None


class _Span:
    def __init__(self, span=None):
        self._span = span

    @property
    def trace_id(self):
        return getattr(self._span, "trace_id", None) if self._span else None

    def outputs(self, data):
        if self._span is not None:
            try:
                self._span.set_outputs(data)
            except Exception:
                log.warning("MLflow span output unavailable")


class RAGTracer:
    def __init__(self, settings, *, mlflow_module=None):
        self.settings = settings
        self._mlflow = mlflow_module
        self._ready = mlflow_module is not None
        self._lock = Lock()

    @contextmanager
    def span(self, name, *, outputs=None):
        """Tracing failures never repeat or suppress the underlying operation."""
        manager = None
        span = None
        if getattr(self.settings, "trace_enabled", False):
            try:
                if not self._ready:
                    with self._lock:
                        if not self._ready:
                            configure_mlflow(self.settings)
                            import mlflow
                            # Set once. ExperimentTracker uses explicit experiment IDs.
                            mlflow.set_experiment("rag-requests")
                            self._mlflow = mlflow
                            self._ready = True
                manager = self._mlflow.start_span(name=name)
                span = manager.__enter__()
            except Exception:
                manager = None
                log.warning("MLflow tracing unavailable")
        safe = _Span(span)
        try:
            yield safe
        finally:
            if outputs is not None:
                safe.outputs(outputs)
            if manager is not None:
                try:
                    # Avoid exporting exception messages or stack traces.
                    manager.__exit__(None, None, None)
                except Exception:
                    log.warning("MLflow span could not be closed")


class TracedRetriever:
    def __init__(self, retriever, tracer):
        self.retriever, self.tracer = retriever, tracer

    def search_with_manifest(self, query, top_k):
        with self.tracer.span("rag.retrieval") as span:
            hits, manifest = self.retriever.search_with_manifest(query, top_k)
            span.outputs({"n_hits": len(hits), "index_version": _identifier(manifest.get("index_version"))})
            return hits, manifest


class TracedRouter:
    def __init__(self, router, tracer):
        self.router, self.tracer = router, tracer

    def generate(self, *args, **kwargs):
        with self.tracer.span("rag.generation") as span:
            result = self.router.generate(*args, **kwargs)
            span.outputs({"generation_mode": _identifier(result.get("generation_mode")),
                          "provider": _identifier(result.get("provider")),
                          "n_attempts": len(result.get("provider_attempts", []))})
            return result


class TracedRAG:
    """Wrap inside PersistedRAG so the trace ID is saved with the interaction."""
    def __init__(self, rag, tracer):
        self.rag, self.tracer = rag, tracer

    def answer(self, query, *, context=None, mode=None):
        with self.tracer.span("rag.request") as span:
            result = self.rag.answer(query, context=context, mode=mode)
            result["trace_id"] = span.trace_id
            span.outputs({"status": _identifier(result.get("status")),
                          "generation_mode": _identifier(result.get("generation_mode")),
                          "index_version": _identifier(result.get("index_version")),
                          "n_citations": len(result.get("citations", [])),
                          "latency_ms": result.get("latency_ms")})
            return result
