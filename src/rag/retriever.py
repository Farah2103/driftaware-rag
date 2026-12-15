"""Raw semantic retrieval against a coherent, immutable index snapshot."""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np

from src.rag.indexer import load_index


class RetrievalError(ValueError):
    """Invalid query, pointer, or incompatible index."""


@dataclass(frozen=True)
class _Snapshot:
    index: Any
    chunks: tuple[dict, ...]
    manifest: dict


class Retriever:
    """Reuse a shared embedder; reload CURRENT.json on demand.

    By default follow the active index. A fixed index_version is useful for
    offline candidate evaluation without modifying CURRENT.json. Index
    artifacts must be trusted and immutable, as required by the indexer.
    """

    def __init__(self, embedder, *, storage_dir: Path | None = None,
                 index_version: str | None = None):
        if storage_dir is None:
            from src.config import get_settings
            storage_dir = get_settings().storage_dir
        self._embedder = embedder
        self._storage_dir = Path(storage_dir)
        self._fixed_version = index_version
        self._snapshot: _Snapshot | None = None
        self._lock = RLock()
        self._embedding_lock = RLock()

    def _target(self) -> tuple[str, str | None]:
        if self._fixed_version is not None:
            return self._fixed_version, None
        path = self._storage_dir / "indexes" / "CURRENT.json"
        try:
            pointer = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RetrievalError(f"Cannot read active index pointer: {path}") from exc
        if (not isinstance(pointer, dict)
                or type(pointer.get("schema_version")) is not int
                or pointer["schema_version"] != 1
                or not isinstance(pointer.get("index_version"), str)
                or not pointer["index_version"].strip()
                or not isinstance(pointer.get("corpus_version"), str)
                or not pointer["corpus_version"].strip()):
            raise RetrievalError("Invalid CURRENT.json")
        return pointer["index_version"], pointer["corpus_version"]

    def _get_snapshot(self) -> _Snapshot:
        # Reading, loading and swapping the snapshot are serialized. A search
        # retains its local reference even if another request reloads the index.
        with self._lock:
            target, corpus_version = self._target()
            snapshot = self._snapshot
            if snapshot is None or snapshot.manifest["index_version"] != target:
                index, chunks, manifest = load_index(
                    target, storage_dir=self._storage_dir
                )
                if (manifest.get("index_version") != target
                        or manifest.get("embedding_model") != self._embedder.model_name
                        or manifest.get("embedding_revision") != self._embedder.revision
                        or manifest.get("dimension") != self._embedder.dimension
                        or self._embedder.dimension != 384
                        or manifest.get("metric") != "inner_product"
                        or index.d != 384
                        or index.ntotal != len(chunks)):
                    raise RetrievalError("Index and embedding service are incompatible")
                snapshot = _Snapshot(index, tuple(deepcopy(chunks)), deepcopy(manifest))
            if corpus_version is not None and snapshot.manifest.get("corpus_version") != corpus_version:
                raise RetrievalError("CURRENT.json corpus version differs from index manifest")
            # Only install a fully validated snapshot. On failure, the request
            # raises instead of silently using a previous index.
            self._snapshot = snapshot
            return snapshot

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return unfiltered raw hits (chunk + score + 1-based rank)."""
        hits, _ = self.search_with_manifest(query, top_k)
        return hits

    def search_with_manifest(self, query: str, top_k: int = 5) -> tuple[list[dict], dict]:
        """Return hits and the exact manifest used, for future pipeline logs."""
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("query must be a nonempty string")
        if type(top_k) is not int or top_k <= 0:
            raise RetrievalError("top_k must be a positive integer")
        snapshot = self._get_snapshot()
        if snapshot.index.ntotal == 0:
            return [], deepcopy(snapshot.manifest)

        k = min(top_k, snapshot.index.ntotal)
        with self._embedding_lock:
            vector = self._embedder.encode_queries([query])
        if (not isinstance(vector, np.ndarray)
                or vector.shape != (1, 384) or vector.dtype != np.float32
                or not np.isfinite(vector).all()
                or not np.allclose(np.linalg.norm(vector, axis=1), 1.0,
                                   rtol=0, atol=1e-5)):
            raise RetrievalError("Expected one finite, normalized float32 query vector")

        # IndexFlatIP is read-only after publication; concurrent searches
        # retain the same index/chunk pair throughout the request.
        scores, indices = snapshot.index.search(np.ascontiguousarray(vector), k)
        if scores.shape != (1, k) or indices.shape != (1, k):
            raise RetrievalError("Invalid FAISS result shape")
        results = []
        seen = set()
        for score, idx in zip(scores[0], indices[0]):
            pos = int(idx)
            if pos == -1:
                continue
            if pos < 0 or pos >= len(snapshot.chunks) or pos in seen:
                raise RetrievalError("Invalid or duplicate FAISS position")
            value = float(score)
            if not np.isfinite(value):
                raise RetrievalError("Nonfinite FAISS score")
            seen.add(pos)
            results.append((value, pos))
        # Preserve raw scores; no threshold or validity filtering. Break ties
        # by position among the results returned by FAISS.
        results.sort(key=lambda item: (-item[0], item[1]))
        hits = [
            {**deepcopy(snapshot.chunks[pos]), "score": score, "rank": rank}
            for rank, (score, pos) in enumerate(results, start=1)
        ]
        return hits, deepcopy(snapshot.manifest)
