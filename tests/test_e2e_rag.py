"""E2E local : API, index, garde, remédiation et SQLite sur données temporaires."""
import hashlib
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.chatbot import router as chat_router
from api.routes.corpus import router as corpus_router
from api.services import get_rag, get_remediation_service
from src.rag import indexer
from src.rag.index_manager import IndexManager
from src.rag.pipeline import RAGPipeline
from src.rag.persisted import PersistedRAG
from src.rag.retriever import Retriever
from src.monitoring.remediation_service import RemediationService
from src.storage.database import create_database
from src.storage.repositories import Repository


class FixtureEmbedder:
    dimension = 384
    model_name = "fixture"
    revision = "a" * 40

    def tokenizer(self, text, **kwargs):
        offsets = [m.span() for m in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    def encode_passages(self, texts):
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors

    def encode_queries(self, texts):
        return self.encode_passages(texts)


class ArrayIndex:
    """FAISS substitute for the offline test; native test uses FAISS itself."""
    metric_type = 0

    def __init__(self, d):
        self.d = d
        self.vectors = np.empty((0, d), dtype=np.float32)

    @property
    def ntotal(self):
        return len(self.vectors)

    def add(self, vectors):
        self.vectors = np.concatenate([self.vectors, vectors])

    def search(self, query, k):
        scores = query @ self.vectors.T
        ids = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids


def write_array(index, path):
    with open(path, "wb") as handle:
        np.save(handle, index.vectors, allow_pickle=False)


def read_array(path):
    with open(path, "rb") as handle:
        vectors = np.load(handle, allow_pickle=False)
    result = ArrayIndex(vectors.shape[1])
    result.add(vectors)
    return result


def write_corpus(root, version, doc_version, price):
    directory = root / "corpus" / version
    directory.mkdir(parents=True)
    doc = dict(document_id="DOC-002", version=doc_version, title="Fiber",
               category="SUBSCRIPTION", language="en", content=f"Fiber costs {price} MAD.",
               valid_from="2026-01-05T00:00:00Z", valid_to=None,
               status="active", source="test")
    raw = (json.dumps(doc) + "\n").encode()
    (directory / "documents.jsonl").write_bytes(raw)
    manifest = dict(schema_version=1, corpus_version=version,
                    effective_at="2026-01-05T00:00:00Z", document_count=1,
                    documents_sha256=hashlib.sha256(raw).hexdigest())
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


class RagE2E(unittest.TestCase):
    native = False

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        data, storage = root / "data", root / "storage"
        self.settings = SimpleNamespace(data_dir=data, storage_dir=storage, top_k=5,
            chunk_size=256, chunk_overlap=32, retrieval_threshold=0.8,
            llm_mode="deterministic", database_url="sqlite:///" + (root / "app.db").as_posix())
        if not self.native:
            backend = SimpleNamespace(IndexFlatIP=ArrayIndex, METRIC_INNER_PRODUCT=0,
                                      write_index=write_array, read_index=read_array)
            p = patch.object(indexer, "_faiss", return_value=backend)
            p.start()
            self.addCleanup(p.stop)
        self.embedder = FixtureEmbedder()
        corpus = write_corpus(data, "v1", 1, 299)
        write_corpus(data, "v2", 2, 349)
        manifest = indexer.build_index(corpus, storage / "indexes", self.embedder,
                                       top_k=5, chunk_size=256, overlap=32)
        indexer.activate_index(manifest["index_version"], storage_dir=storage)
        self.initial_index = manifest["index_version"]
        self.repo = Repository(create_database(self.settings.database_url))
        self.manager = IndexManager(self.embedder, settings=self.settings, official_version="v1")
        self.service = RemediationService(self.manager, self.repo)
        tracking = patch("src.tracking.experiment_tracker.ExperimentTracker.log_run", return_value=None)
        tracking.start()
        self.addCleanup(tracking.stop)
        self.rag = PersistedRAG(RAGPipeline(Retriever(self.embedder, storage_dir=storage),
                                           settings=self.settings, official_corpus_version="v1"), self.repo)
        app = FastAPI()
        app.include_router(chat_router)
        app.include_router(corpus_router)
        app.dependency_overrides[get_rag] = lambda: self.rag
        app.dependency_overrides[get_remediation_service] = lambda: self.service
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def ask(self):
        return self.client.post("/v1/chat", json={"query": "How much is Fiber?", "mode": "deterministic"})

    def test_chat_citation_and_sqlite(self):
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn("299", result["answer"])
        self.assertEqual(result["citations"][0]["version"], 1)
        self.assertNotIn("text", result["retrieved_documents"][0])
        saved = self.repo.list_interactions()
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["request_id"], result["request_id"])

    def test_stale_index_abstains(self):
        self.manager.set_official_version("v2")
        self.rag = PersistedRAG(RAGPipeline(
            Retriever(self.embedder, storage_dir=self.settings.storage_dir),
            settings=self.settings, official_corpus_version="v2"), self.repo)
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["generation_mode"], "abstention")
        self.assertEqual(response.json()["citations"], [])
        versions = self.client.get("/v1/corpus/versions").json()
        self.assertEqual(versions["official_version"], "v2")
        self.assertEqual(versions["indexed_version"], "v1")

    def test_no_alert_no_reindex(self):
        result = self.service.run_for_alerts([{"code": "QUERY_DRIFT"}])
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(self.manager.get_active_index()["index_version"], self.initial_index)

    def test_admin_and_invalid_request(self):
        with patch.dict("os.environ", {"CORPUS_ADMIN_TOKEN": "test-token"}):
            self.assertEqual(self.client.post("/v1/corpus/reindex",
                                              json={"corpus_version": "v1"}).status_code, 403)
        self.assertEqual(self.client.post("/v1/chat", json={"query": ""}).status_code, 422)

    def test_missing_validation_blocks_reindex(self):
        self.manager.set_official_version("v2")
        with patch("src.monitoring.remediation_service.os.environ", {"CORPUS_ADMIN_TOKEN": "test-token"}):
            response = self.client.post("/v1/corpus/reindex", json={"corpus_version": "v2"},
                                        headers={"X-Admin-Token": "test-token"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.manager.get_active_index()["index_version"], self.initial_index)

    def test_broken_pointer_returns_503(self):
        pointer = Path(self.settings.storage_dir) / "indexes" / "CURRENT.json"
        pointer.write_text("{}", encoding="utf-8")
        self.assertEqual(self.ask().status_code, 503)


@unittest.skipUnless(importlib.util.find_spec("faiss"), "FAISS natif absent")
class NativeFaissE2E(RagE2E):
    native = True
