"""Unit tests for app.services.rag.retriever and vector_store."""
from __future__ import annotations

import numpy as np
import pytest

from app.services.rag.embedding import EmbeddingService
from app.services.rag.retriever import Retriever
from app.services.rag.vector_store import ChunkMetadata, VectorStore


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    return EmbeddingService(use_cache=False)


@pytest.fixture()
def populated_store(tmp_path, embedding_service) -> VectorStore:
    store = VectorStore(dimension=embedding_service.dimension, index_dir=tmp_path / "index")
    texts = [
        "Employees may work remotely up to three days per week.",
        "Full-time staff accrue fifteen days of paid leave annually.",
        "The office coffee machine is located on the third floor.",
    ]
    vectors = embedding_service.embed_texts(texts)
    metadata = [
        ChunkMetadata(
            chunk_id=f"chunk-{i}",
            document_id="doc-1",
            document_name="handbook.pdf",
            page_number=i + 1,
            text=text,
            token_count=len(text.split()),
        )
        for i, text in enumerate(texts)
    ]
    store.add_chunks(vectors, metadata)
    return store


def test_vector_store_search_returns_ranked_results(populated_store, embedding_service):
    query_vector = embedding_service.embed_query("How many remote work days are allowed?")
    results = populated_store.search(query_vector, top_k=3)
    assert len(results) == 3
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0][0].chunk_id == "chunk-0"


def test_vector_store_delete_document_removes_chunks(populated_store):
    removed = populated_store.delete_document("doc-1")
    assert removed == 3
    assert populated_store.total_chunks == 0


def test_retriever_filters_low_similarity_results(populated_store, embedding_service):
    retriever = Retriever(embedding_service, populated_store)
    result = retriever.retrieve("completely unrelated query about astrophysics", top_k=3, min_score_override=0.9)
    # With an artificially high threshold, nothing should pass.
    assert all(c.similarity_score >= 0.9 for c in result.chunks)


def test_retriever_respects_top_k(populated_store, embedding_service):
    retriever = Retriever(embedding_service, populated_store)
    result = retriever.retrieve("remote work policy", top_k=1, min_score_override=0.0)
    assert len(result.chunks) <= 1
