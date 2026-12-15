"""Token-based chunking preserving original text and document provenance."""

import hashlib
import json


class ChunkingError(ValueError):
    """Invalid chunking input or unsupported tokenizer output."""


def _offsets(tokenizer, text: str) -> list[tuple[int, int]]:
    """Require a fast tokenizer with character offsets, no special tokens."""
    try:
        encoded = tokenizer(text, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True, verbose=False)
        offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
        if len(offsets) != len(encoded["input_ids"]):
            raise ValueError("offset count differs from token count")
        for start, end in offsets:
            if not (0 <= start <= end <= len(text)):
                raise ValueError("invalid character offsets")
    except (KeyError, TypeError, ValueError, NotImplementedError) as exc:
        raise ChunkingError("A fast tokenizer with valid offset_mapping is required") from exc
    return offsets


def chunk_documents(documents: list[dict], tokenizer, chunk_size: int,
                    overlap: int) -> list[dict]:
    """Split validated documents into source-text spans with token overlap.

    Each input document must include corpus_version from the verified snapshot
    manifest (not from the document's own version). Inputs are not mutated.
    chunk_size counts content tokens, excluding E5 prefix and special tokens.
    IDs depend on document identity, version, position and content, not snapshot.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ChunkingError("chunk_size must be a positive integer")
    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ChunkingError("overlap must satisfy 0 <= overlap < chunk_size")
    chunks = []
    seen = set()
    for doc in documents:
        for field in ("document_id", "title", "category", "language", "content", "corpus_version"):
            if not isinstance(doc.get(field), str) or not doc[field].strip():
                raise ChunkingError(f"Missing or empty field: {field}")
        if type(doc.get("version")) is not int or doc["version"] < 1:
            raise ChunkingError("version must be a positive integer")
        identity = (doc["document_id"], doc["version"], doc["corpus_version"])
        if identity in seen:
            raise ChunkingError(f"Duplicate document: {identity}")
        seen.add(identity)
        content = doc["content"]
        offsets = _offsets(tokenizer, content)
        if not offsets:
            raise ChunkingError(f"No tokens for {doc['document_id']}")
        start = 0
        while start < len(offsets):
            end = min(start + chunk_size, len(offsets))
            # A subword at a window boundary can tokenize differently in isolation.
            # Shrink when necessary, preserving the requested overlap on source tokens.
            while end > start:
                window = offsets[start:end]
                text = content[min(a for a, _ in window):max(b for _, b in window)]
                if text.strip() and 0 < len(_offsets(tokenizer, text)) <= chunk_size:
                    break
                end -= 1
            else:
                raise ChunkingError(f"Cannot create a nonempty chunk for {doc['document_id']}")
            # Content + source position keep IDs stable across snapshots, while
            # avoiding collisions between different chunking configurations.
            key = json.dumps([doc["document_id"], doc["version"], start, end, text],
                             ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            chunks.append({
                "chunk_id": f"{doc['document_id']}-v{doc['version']}-{start}-{digest}",
                "document_id": doc["document_id"],
                "version": doc["version"],
                "title": doc["title"],
                "category": doc["category"],
                "language": doc["language"],
                "text": text,
                "corpus_version": doc["corpus_version"],
            })
            if end == len(offsets):
                break
            next_start = end - overlap
            if next_start <= start:
                raise ChunkingError("Cannot preserve overlap and make progress; reduce overlap")
            start = next_start
    return chunks
