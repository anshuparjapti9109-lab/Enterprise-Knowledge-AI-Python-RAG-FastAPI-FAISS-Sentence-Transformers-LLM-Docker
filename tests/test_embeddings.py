"""Unit tests for app.services.rag.embedding."""
from __future__ import annotations

import numpy as np
import pytest

from app.services.rag.embedding import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    # Loaded once per test module since model loading is relatively expensive.
    return EmbeddingService(use_cache=False)


def test_embed_texts_returns_correct_shape(embedding_service):
    texts = ["hello world", "another sentence", "third one here"]
    vectors = embedding_service.embed_texts(texts)
    assert vectors.shape == (3, embedding_service.dimension)
    assert vectors.dtype == np.float32


def test_embed_texts_empty_list_returns_empty_array(embedding_service):
    vectors = embedding_service.embed_texts([])
    assert vectors.shape == (0, embedding_service.dimension)


def test_embed_query_returns_1d_vector(embedding_service):
    vector = embedding_service.embed_query("what is the leave policy?")
    assert vector.shape == (embedding_service.dimension,)


def test_similar_texts_have_higher_cosine_similarity(embedding_service):
    texts = [
        "Employees accrue paid time off every year.",
        "Workers earn vacation days annually.",
        "The quarterly revenue report shows strong growth.",
    ]
    vectors = embedding_service.embed_texts(texts)
    sim_related = float(np.dot(vectors[0], vectors[1]))
    sim_unrelated = float(np.dot(vectors[0], vectors[2]))
    assert sim_related > sim_unrelated


def test_embedding_cache_roundtrip_without_model(tmp_path):
    """
    Verify EmbeddingCache persistence and retrieval in isolation, without
    needing to load the actual sentence-transformers model.
    """
    from app.services.rag.embedding import EmbeddingCache

    cache = EmbeddingCache(tmp_path, "test-model")
    texts = ["a repeated sentence for caching", "a second sentence"]
    vectors = np.random.rand(2, 8).astype(np.float32)

    hits, misses = cache.get_many(texts)
    assert hits == {}
    assert misses == [0, 1]

    cache.put_many(texts, vectors)
    cache.save()

    # Simulate a fresh process by constructing a new cache instance pointed
    # at the same directory; it should load the persisted vectors from disk.
    reloaded_cache = EmbeddingCache(tmp_path, "test-model")
    hits, misses = reloaded_cache.get_many(texts)
    assert misses == []
    np.testing.assert_allclose(hits[0], vectors[0], atol=1e-5)
    np.testing.assert_allclose(hits[1], vectors[1], atol=1e-5)
