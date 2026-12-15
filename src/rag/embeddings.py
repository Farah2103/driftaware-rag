"""Shared E5 embedding service. No model or network access at import time."""
from pathlib import Path
import re

import numpy as np


class EmbeddingError(ValueError):
    """Invalid embedding input or output."""


def _load_model(model_name: str, **kwargs):
    # Import the heavyweight dependency only when initializing the service.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, **kwargs)


class EmbeddingService:
    """One pinned E5 model, shared by retrieval and semantic drift.

    Explicit initialization loads the model; local_files_only=True uses cache.
    Queries and passages use distinct E5 prefixes, applied exactly once by us.
    """
    dimension = 384

    def __init__(self, settings=None, *, batch_size: int = 32,
                 local_files_only: bool = False):
        if settings is None:
            from src.config import get_settings
            settings = get_settings()
        if type(batch_size) is not int or batch_size <= 0:
            raise EmbeddingError("batch_size must be a positive integer")
        self.model_name = settings.embedding_model
        self.revision = settings.embedding_revision
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", self.revision):
            raise EmbeddingError("Set embedding_revision to a full Hugging Face commit SHA")
        self.device = settings.device
        self.batch_size = batch_size
        self.cache_dir = Path(settings.storage_dir) / "cache" / "huggingface"
        self._model = _load_model(
            self.model_name, revision=self.revision, device=self.device,
            cache_folder=str(self.cache_dir), local_files_only=local_files_only,
            trust_remote_code=False,
        )
        if self._model.get_sentence_embedding_dimension() != self.dimension:
            raise EmbeddingError("Expected embedding dimension 384")
        self.tokenizer = self._model.tokenizer
        if not getattr(self.tokenizer, "is_fast", False):
            raise EmbeddingError("E5 requires a fast tokenizer for offset-based chunking")
        self.max_seq_length = min(512, int(self._model.max_seq_length))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """Return normalized float32 query vectors of shape (n, 384)."""
        return self._encode(texts, "query: ")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Return normalized float32 passage vectors of shape (n, 384)."""
        return self._encode(texts, "passage: ")

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if not isinstance(texts, list):
            raise EmbeddingError("texts must be a list of strings")
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError("Each text must be a nonempty string")
        # Callers supply raw text, not manually prefixed E5 inputs.
        if any(text.lstrip().startswith(("query: ", "passage: ")) for text in texts):
            raise EmbeddingError("Provide raw texts without E5 prefixes")
        inputs = [prefix + text for text in texts]
        result = []
        for start in range(0, len(inputs), self.batch_size):
            batch = inputs[start:start + self.batch_size]
            # Reject oversize texts rather than silently losing facts. Includes
            # special tokens and E5 prefix, not just content tokens.
            encoded = self.tokenizer(batch, add_special_tokens=True,
                                     truncation=False, padding=False, verbose=False)
            if any(len(ids) > self.max_seq_length for ids in encoded["input_ids"]):
                raise EmbeddingError(f"Input exceeds {self.max_seq_length} tokens including prefix and special tokens")
            vectors = np.asarray(self._model.encode(
                batch, batch_size=self.batch_size, prompt="",
                normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False,
            ), dtype=np.float32)
            if vectors.shape != (len(batch), self.dimension) or not np.isfinite(vectors).all():
                raise EmbeddingError("Invalid embedding shape or nonfinite values")
            norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
            if np.any(norms <= 0):
                raise EmbeddingError("Zero-norm embedding")
            result.append((vectors / norms).astype(np.float32))
        return np.ascontiguousarray(np.concatenate(result, axis=0), dtype=np.float32)
