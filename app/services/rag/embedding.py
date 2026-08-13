"""
Embedding generation.

Wraps a sentence-transformers model to embed text chunks into dense vectors,
with disk-backed caching (keyed by content hash) so identical chunk text is
never re-embedded, and batched inference for throughput.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("embedding")


class EmbeddingCache:
    """A simple disk-backed cache mapping text hash -> embedding vector."""

    def __init__(self, cache_dir: Path, model_name: str) -> None:
        safe_model_name = model_name.replace("/", "__")
        self.cache_path = cache_dir / f"embedding_cache_{safe_model_name}.npz"
        self._store: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        if self.cache_path.exists():
            try:
                data = np.load(self.cache_path, allow_pickle=False)
                self._store = {key: data[key] for key in data.files}
                logger.info(f"Loaded embedding cache with {len(self._store)} entries from {self.cache_path}")
            except Exception as exc:  # pragma: no cover - corrupted cache is rare
                logger.warning(f"Failed to load embedding cache, starting fresh: {exc}")
                self._store = {}

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.cache_path, **self._store)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_many(self, texts: list[str]) -> tuple[dict[int, np.ndarray], list[int]]:
        """Return {index: cached_vector} and a list of indices that missed."""
        hits: dict[int, np.ndarray] = {}
        misses: list[int] = []
        for idx, text in enumerate(texts):
            key = self._key(text)
            if key in self._store:
                hits[idx] = self._store[key]
            else:
                misses.append(idx)
        return hits, misses

    def put_many(self, texts: list[str], vectors: np.ndarray) -> None:
        for text, vector in zip(texts, vectors):
            self._store[self._key(text)] = vector.astype(np.float32)


class EmbeddingService:
    """
    Generates embeddings for text using a sentence-transformers model.

    The model name is fully configurable via `EMBEDDING_MODEL_NAME`, so this
    service can be pointed at a larger model with no code changes.
    """

    def __init__(self, model_name: str | None = None, use_cache: bool = True) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model_name
        self.batch_size = settings.embedding_batch_size
        logger.info(f"Loading embedding model '{self.model_name}' ...")
        self._model = SentenceTransformer(self.model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded. dimension={self.dimension}")

        self.use_cache = use_cache
        self._cache = EmbeddingCache(settings.cache_dir, self.model_name) if use_cache else None

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """
        Embed a list of texts, using the cache where possible and batching
        model inference for the remaining (cache-miss) texts.

        Returns:
            np.ndarray of shape (len(texts), dimension), dtype float32.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        if not self.use_cache or self._cache is None:
            vectors = self._model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return vectors.astype(np.float32)

        hits, miss_indices = self._cache.get_many(texts)
        result = np.empty((len(texts), self.dimension), dtype=np.float32)

        for idx, vector in hits.items():
            result[idx] = vector

        if miss_indices:
            miss_texts = [texts[i] for i in miss_indices]
            logger.debug(f"Embedding cache: {len(hits)} hits, {len(miss_indices)} misses")
            new_vectors = self._model.encode(
                miss_texts,
                batch_size=self.batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            for offset, idx in enumerate(miss_indices):
                result[idx] = new_vectors[offset]
            self._cache.put_many(miss_texts, new_vectors)
            self._cache.save()
        else:
            logger.debug(f"Embedding cache: all {len(hits)} texts served from cache")

        return result

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string, returning a 1D vector."""
        vector = self._model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vector[0].astype(np.float32)
