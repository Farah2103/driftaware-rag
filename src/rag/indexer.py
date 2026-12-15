"""Immutable FAISS snapshots; building never changes the active index."""
import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.rag.chunking import chunk_documents
from src.rag.ingestion import load_documents


class IndexValidationError(ValueError):
    """Index or configuration does not respect the artifact contract."""


def _faiss():
    import faiss
    return faiss


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data) -> None:
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2,
                                 allow_nan=False) + '\n').encode('utf-8'))


def _safe_id(index_version: str) -> str:
    if not isinstance(index_version, str) or not re.fullmatch(r'idx-[A-Za-z0-9_-]+', index_version):
        raise IndexValidationError('Invalid index_version')
    return index_version


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _versions() -> dict:
    result = {'python': platform.python_version(), 'numpy': np.__version__}
    for package in ('faiss-cpu', 'sentence-transformers', 'torch', 'transformers'):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def build_index(corpus_dir: Path, output_dir: Path, embedder, *, top_k: int,
                chunk_size: int, overlap: int) -> dict:
    """Build a candidate in output_dir/<index_version>; return its manifest.

    output_dir is the indexes root, normally storage/indexes. The candidate
    is published as a complete directory, without modifying CURRENT.json.
    Inputs and output artifacts must be local and trusted.
    """
    if type(top_k) is not int or top_k <= 0:
        raise IndexValidationError('top_k must be a positive integer')
    if type(chunk_size) is not int or chunk_size <= 0 or type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise IndexValidationError('Invalid chunk_size or overlap')
    if embedder.dimension != 384:
        raise IndexValidationError('Expected embedding dimension 384')
    if not isinstance(embedder.revision, str) or not re.fullmatch(r'[0-9a-fA-F]{40}', embedder.revision):
        raise IndexValidationError('A pinned embedding revision is required')
    corpus_dir, output_dir = Path(corpus_dir), Path(output_dir)
    manifest_path = corpus_dir / 'manifest.json'
    raw_manifest = manifest_path.read_bytes()
    documents = load_documents(corpus_dir)
    if manifest_path.read_bytes() != raw_manifest:
        raise IndexValidationError('Corpus manifest changed during ingestion')
    corpus = json.loads(raw_manifest)
    if _sha(corpus_dir / 'documents.jsonl') != corpus['documents_sha256'].lower():
        raise IndexValidationError('Corpus changed during ingestion')
    corpus_version = corpus['corpus_version']
    enriched = [{**d, 'corpus_version': corpus_version} for d in documents]
    chunks = chunk_documents(enriched, embedder.tokenizer, chunk_size, overlap)
    vectors = embedder.encode_passages([c['text'] for c in chunks])
    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32 or vectors.shape != (len(chunks), 384):
        raise IndexValidationError('Expected float32 vectors of shape (n_chunks, 384)')
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5, rtol=0):
        raise IndexValidationError('Embeddings must be finite and L2-normalized')
    faiss = _faiss()
    index = faiss.IndexFlatIP(384)
    if chunks:
        index.add(np.ascontiguousarray(vectors))
    output_dir.mkdir(parents=True, exist_ok=True)
    index_version = f'idx-{corpus_version}-{uuid4().hex}'
    target = output_dir / index_version
    temporary = Path(tempfile.mkdtemp(prefix='.building-', dir=output_dir))
    try:
        faiss.write_index(index, str(temporary / 'index.faiss'))
        _write_json(temporary / 'chunks.json', chunks)
        manifest = {
            'schema_version': 1, 'index_version': index_version,
            'corpus_version': corpus_version, 'effective_at': corpus['effective_at'],
            'created_at': _now(), 'embedding_model': embedder.model_name,
            'embedding_revision': embedder.revision, 'dimension': 384,
            'chunk_size': chunk_size, 'overlap': overlap, 'top_k': top_k,
            'metric': 'inner_product', 'chunk_count': len(chunks),
            'document_count': len(documents), 'documents_sha256': corpus['documents_sha256'].lower(),
            'index_sha256': _sha(temporary / 'index.faiss'),
            'chunks_sha256': _sha(temporary / 'chunks.json'),
            'library_versions': _versions(), 'calibration_reference': None,
            'seed': None,  # Exact flat index: no randomized training or sampling.
        }
        _write_json(temporary / 'manifest.json', manifest)
        # Check the serialized candidate before making it visible.
        _read_candidate(temporary, index_version)
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def _read_candidate(directory: Path, expected_version: str) -> tuple:
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('schema_version') != 1 or manifest.get('index_version') != expected_version
            or manifest.get('dimension') != 384 or manifest.get('metric') != 'inner_product'):
        raise IndexValidationError('Invalid index manifest')
    for name, field in [('index.faiss', 'index_sha256'), ('chunks.json', 'chunks_sha256')]:
        if _sha(directory / name) != manifest.get(field):
            raise IndexValidationError(f'Hash mismatch: {name}')
    chunks = json.loads((directory / 'chunks.json').read_text(encoding='utf-8'))
    if not isinstance(chunks, list) or len(chunks) != manifest.get('chunk_count'):
        raise IndexValidationError('Invalid chunk count')
    ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict) or any(not isinstance(chunk.get(k), str) or not chunk[k].strip()
                for k in ('chunk_id', 'document_id', 'title', 'category', 'language', 'text', 'corpus_version')):
            raise IndexValidationError('Invalid chunk metadata')
        if (type(chunk.get('version')) is not int or chunk['version'] < 1
                or chunk['corpus_version'] != manifest['corpus_version'] or chunk['chunk_id'] in ids):
            raise IndexValidationError('Invalid chunk version or duplicate ID')
        ids.add(chunk['chunk_id'])
    # FAISS deserialization is only for trusted local artifacts. Hashes detect
    # accidental corruption, not malicious replacement of both file and manifest.
    faiss = _faiss()
    index = faiss.read_index(str(directory / 'index.faiss'))
    if (not isinstance(index, faiss.IndexFlatIP) or index.d != 384
            or index.metric_type != faiss.METRIC_INNER_PRODUCT or index.ntotal != len(chunks)):
        raise IndexValidationError('FAISS index does not match metadata')
    return index, chunks, manifest


def load_index(index_version: str, *, storage_dir: Path) -> tuple:
    """Load a trusted immutable index, chunk list and manifest together."""
    index_version = _safe_id(index_version)
    return _read_candidate(Path(storage_dir) / 'indexes' / index_version, index_version)


def activate_index(index_version: str, *, storage_dir: Path) -> None:
    """Atomically publish the pointer after structural validation.

    Business/quality gates belong to the remediation service, before calling
    this primitive. Activation does not delete any earlier index.
    """
    _, _, manifest = load_index(index_version, storage_dir=storage_dir)
    if manifest['chunk_count'] == 0:
        raise IndexValidationError('Cannot activate an empty index')
    root = Path(storage_dir) / 'indexes'
    fd, name = tempfile.mkstemp(prefix='.CURRENT-', dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump({'schema_version': 1, 'index_version': index_version,
                       'corpus_version': manifest['corpus_version'], 'activated_at': _now()}, handle, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, root / 'CURRENT.json')
    finally:
        temporary.unlink(missing_ok=True)
