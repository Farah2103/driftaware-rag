"""Guarded RAG orchestration, independent of API and database."""

import json
import re
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from src.llm.fallback import generate_fallback
from src.rag.guard import validate_context
from src.rag.ingestion import load_documents


_CONTEXT_FIELDS = {
    "request_id", "campaign_id", "query_id", "week", "scenario",
    "timestamp", "official_corpus_version",
}


def _utc(value: str) -> datetime:
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Expected ISO 8601 UTC timestamp")
    # Python 3.10 does not support the Z suffix in fromisoformat.
    dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if dt.utcoffset() != timedelta(0):
        raise ValueError("UTC timestamp required")
    return dt


def _version(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"v[1-9][0-9]*", value):
        raise ValueError("Invalid official corpus version")
    return value


def _metadata(context, default_version: str) -> dict:
    if context is None:
        context = {}
    if not isinstance(context, dict) or set(context) - _CONTEXT_FIELDS:
        raise ValueError("Only contract context metadata is accepted; no ground-truth labels")
    result = {key: context.get(key) for key in _CONTEXT_FIELDS}
    if result["request_id"] is None:
        result["request_id"] = str(uuid4())
    for key in ("request_id", "query_id", "campaign_id", "scenario"):
        value = result[key]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Invalid {key}")
    if result["week"] is not None and (type(result["week"]) is not int or result["week"] < 1):
        raise ValueError("Invalid week")
    timestamp = result["timestamp"]
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    result["timestamp"] = _utc(timestamp).isoformat().replace("+00:00", "Z")
    version = result["official_corpus_version"]
    result["official_corpus_version"] = _version(default_version if version is None else version)
    return result


class RAGPipeline:
    """Guarded RAG with optional internally injected LLM router.

    Inject the shared Retriever and Settings. The official snapshot is
    independent of CURRENT.json. NLP, repository and tracing
    are not yet wired, and are not simulated as if available.
    """

    def __init__(self, retriever, *, settings=None, official_corpus_version: str = "v1",
                 experimental_reranking=None, llm_router=None):
        if settings is None:
            from src.config import get_settings
            settings = get_settings()
        self._retriever = retriever
        self._settings = settings
        self._official_version = _version(official_corpus_version)
        # Trusted internal injection only; never accepted from request context.
        self._experimental_reranking = experimental_reranking
        self._llm_router = llm_router

    def answer(self, query: str, *, context: dict | None = None, mode: str | None = None) -> dict:
        """Build a canonical Interaction; technical failures use status=error.

        Invalid caller inputs raise ValueError. Technical errors after request
        validation produce an interaction with a stage-specific error code.
        This stage returns records in memory; persistence/tracing comes later.
        """
        start = perf_counter()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        metadata = _metadata(context, self._official_version)
        requested_mode = self._settings.llm_mode if mode is None else mode
        if not isinstance(requested_mode, str) or requested_mode not in (
                "deterministic", "offline", "local_first", "cloud_first"):
            raise ValueError("Invalid requested_mode")

        record = {
            "schema_version": 1,
            **metadata,
            "trace_id": None,
            "query": query,
            "predicted_intent": None,
            "predicted_category": None,
            "intent_confidence": None,
            "is_ood": None,
            "ood_score": None,
            "nlp_status": "unavailable",
            "indexed_corpus_version": None,
            "index_version": None,
            "retrieval_score": None,
            "retrieved_documents": [],
            "accepted_chunk_ids": [],
            "citations": [],
            "answer": None,
            "generation_mode": "none",
            "provider": None,
            "model": None,
            "requested_mode": requested_mode,
            "fallback_used": False,
            "provider_attempts": [],
            "abstention_reason": None,
            "latency_ms": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "status": "ok",
            "error_code": None,
        }

        stage = "MODE_UNAVAILABLE"
        try:
            if requested_mode != "deterministic" and self._llm_router is None:
                raise RuntimeError("LLM router not injected")

            stage = "OFFICIAL_CORPUS_ERROR"
            version = metadata["official_corpus_version"]
            directory = Path(self._settings.data_dir) / "corpus" / version
            manifest_path = directory / "manifest.json"
            manifest_bytes = manifest_path.read_bytes()
            official = load_documents(directory)
            if manifest_path.read_bytes() != manifest_bytes:
                raise ValueError("Official manifest changed during loading")
            manifest = json.loads(manifest_bytes)
            if manifest["corpus_version"] != version:
                raise ValueError("Official corpus version mismatch")
            if _utc(metadata["timestamp"]) < _utc(manifest["effective_at"]):
                raise ValueError("Official snapshot is not effective yet")

            stage = "RETRIEVAL_ERROR"
            hits, index_manifest = self._retriever.search_with_manifest(query, self._settings.top_k)
            record["indexed_corpus_version"] = index_manifest["corpus_version"]
            record["index_version"] = index_manifest["index_version"]
            record["retrieved_documents"] = deepcopy(hits)
            record["retrieval_score"] = max((float(h["score"]) for h in hits), default=None)

            if self._experimental_reranking is None:
                stage = "GUARD_ERROR"
                guarded = validate_context(hits, official,
                                           self._settings.retrieval_threshold,
                                           metadata["timestamp"])
                accepted, reason = guarded["accepted_hits"], guarded["reason"]
            else:
                stage = "RERANKING_ERROR"
                accepted, reason = self._experimental_reranking.select(
                    query, hits, index_manifest=index_manifest, official_manifest=manifest,
                    official_documents=official, top_k=self._settings.top_k,
                    timestamp=metadata["timestamp"])
            record["accepted_chunk_ids"] = [h["chunk_id"] for h in accepted]

            stage = "FALLBACK_ERROR"
            if requested_mode == "deterministic" or not accepted:
                response = generate_fallback(accepted)
            else:
                stage = "LLM_ROUTER_ERROR"
                response = self._llm_router.generate(
                    None, query=query, accepted_hits=accepted, mode=requested_mode)
            record.update(response)
            if not accepted:
                record["abstention_reason"] = reason

        except Exception:
            # Do not leak paths, credentials or raw exception messages.
            # Available retrieval data is preserved for diagnosis, but a
            # failed request never returns answer text or citations.
            record.update(status="error", error_code=stage, answer=None,
                          generation_mode="none", provider=None, model=None,
                          citations=[], accepted_chunk_ids=[],
                          abstention_reason=None)

        record["latency_ms"] = (perf_counter() - start) * 1000
        return record
