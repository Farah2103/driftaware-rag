"""Process-local index administration shared by the future API and campaign runner."""

import json
import re
from pathlib import Path
from threading import RLock

from src.rag.ingestion import load_documents
from src.rag.indexer import build_index, load_index, activate_index


class IndexManager:
    """Build immutable candidates and publish compatible indexes.

    Share ONE instance/lock between manual and simulation remediation.
    The low-level activation method is a callback for apply_remediation;
    quality gates are checked by that orchestrator. External processes must
    not publish indexes concurrently (the lock is deliberately process-local).
    """

    def __init__(self, embedder, *, settings=None, official_version=None):
        if settings is None:
            from src.config import get_settings
            settings = get_settings()
        self.settings = settings
        self.embedder = embedder
        self.remediation_lock = RLock()
        self._official_version = None
        if official_version is not None:
            self.set_official_version(official_version)

    @property
    def official_version(self):
        with self.remediation_lock:
            if self._official_version is None:
                raise ValueError("Official version must be explicitly set")
            return self._official_version

    def _snapshot(self, version):
        if not isinstance(version, str) or not re.fullmatch(r"v[1-9][0-9]*", version):
            raise ValueError("Invalid corpus version")
        directory = Path(self.settings.data_dir) / "corpus" / version
        raw = (directory / "manifest.json").read_bytes()
        documents = load_documents(directory)
        manifest = json.loads(raw)
        if manifest["corpus_version"] != version or (directory / "manifest.json").read_bytes() != raw:
            raise ValueError("Invalid or changing corpus manifest")
        return directory, documents, manifest

    def set_official_version(self, corpus_version: str) -> None:
        with self.remediation_lock:
            self._snapshot(corpus_version)
            self._official_version = corpus_version

    def get_official_snapshot(self):
        """Return complete current official documents and their verified manifest."""
        with self.remediation_lock:
            _, documents, manifest = self._snapshot(self.official_version)
            return [{**d, "corpus_version": self.official_version} for d in documents], manifest

    def get_active_index(self) -> dict:
        """Return the pointer of the currently deployed immutable index."""
        with self.remediation_lock:
            path = Path(self.settings.storage_dir) / "indexes" / "CURRENT.json"
            pointer = json.loads(path.read_text(encoding="utf-8"))
            if (pointer.get("schema_version") != 1
                    or not isinstance(pointer.get("index_version"), str)
                    or not re.fullmatch(r"idx-[A-Za-z0-9_-]+", pointer["index_version"])
                    or not isinstance(pointer.get("corpus_version"), str)
                    or not re.fullmatch(r"v[1-9][0-9]*", pointer["corpus_version"])):
                raise ValueError("Invalid CURRENT pointer")
            return pointer

    def build_candidate(self, corpus_version: str) -> dict:
        """Build against the official snapshot without changing CURRENT.json."""
        with self.remediation_lock:
            if corpus_version != self.official_version:
                raise ValueError("Candidate must target the current official snapshot")
            directory, _, snapshot = self._snapshot(corpus_version)
            candidate = build_index(
                directory, Path(self.settings.storage_dir) / "indexes", self.embedder,
                top_k=self.settings.top_k, chunk_size=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap)
            if candidate["documents_sha256"] != snapshot["documents_sha256"]:
                raise ValueError("Official source changed during candidate build")
            return candidate

    def inspect_candidate(self, index_version):
        """Verified manifest, chunks and original full-document source snapshot."""
        _, chunks, manifest = load_index(index_version, storage_dir=self.settings.storage_dir)
        _, docs, corpus_manifest = self._snapshot(manifest["corpus_version"])
        # Reuse the existing source-integrity check, not an alternate definition.
        from scripts.diagnose_corpus_drift import verify_index_source
        verify_index_source(manifest, chunks, docs, corpus_manifest)
        if (manifest["embedding_model"] != self.settings.embedding_model
                or manifest["embedding_revision"] != self.settings.embedding_revision
                or manifest["chunk_size"] != self.settings.chunk_size
                or manifest["overlap"] != self.settings.chunk_overlap):
            raise ValueError("Index model/chunking incompatible with runtime")
        return manifest, [{**d, "corpus_version": manifest["corpus_version"]} for d in docs]

    def activate_candidate(self, index_version: str, *, expected_old_index_version=None,
                           expected_manifest=None) -> None:
        """Atomic publication primitive for a fully gate-validated candidate."""
        with self.remediation_lock:
            manifest, _ = self.inspect_candidate(index_version)
            if manifest["corpus_version"] != self.official_version:
                raise ValueError("Cannot activate or rollback to an obsolete corpus version")
            if expected_manifest is not None and manifest != expected_manifest:
                raise ValueError("Candidate manifest changed after evaluation")
            if (expected_old_index_version is not None
                    and self.get_active_index()["index_version"] != expected_old_index_version):
                raise ValueError("Active index changed since remediation plan")
            activate_index(index_version, storage_dir=self.settings.storage_dir)
