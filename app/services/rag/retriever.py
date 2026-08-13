"""
Retriever.

Coordinates the embedding service and vector store to retrieve, rank, and
filter the most relevant chunks for a given query.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from app.services.rag.embedding import EmbeddingService
from app.services.rag.vector_store import ChunkMetadata, VectorStore
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("retriever")


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with its similarity score."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    similarity_score: float


@dataclass
class RetrievalResult:
    """The full result of a retrieval call, including timing."""

    chunks: list[RetrievedChunk]
    query: str
    retrieval_time_ms: float


class Retriever:
    """Retrieves top-K relevant chunks for a query, with score filtering."""

    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        settings = get_settings()
        self.default_top_k = settings.default_top_k
        self.max_top_k = settings.max_top_k
        self.min_similarity_score = settings.min_similarity_score

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        document_id_filter: str | None = None,
        min_score_override: float | None = None,
    ) -> RetrievalResult:
        """
        Retrieve the top-K most relevant chunks for `query`.

        Chunks below the minimum similarity score are filtered out, since a
        low cosine similarity indicates the chunk is unlikely to actually be
        relevant and would otherwise pollute the LLM context and encourage
        hallucination.
        """
        start = time.perf_counter()

        k = min(top_k or self.default_top_k, self.max_top_k)
        min_score = self.min_similarity_score if min_score_override is None else min_score_override

        query_vector = self.embedding_service.embed_query(query)
        raw_results = self.vector_store.search(query_vector, top_k=k, document_id_filter=document_id_filter)

        chunks = [
            RetrievedChunk(
                chunk_id=meta.chunk_id,
                document_id=meta.document_id,
                document_name=meta.document_name,
                page_number=meta.page_number,
                text=meta.text,
                similarity_score=score,
            )
            for meta, score in raw_results
            if score >= min_score
        ]

        # Results from FAISS IndexFlatIP are already sorted by descending
        # similarity, but we re-sort defensively in case of future changes
        # to the underlying index type (e.g. IVF indexes are not always
        # perfectly ordered).
        chunks.sort(key=lambda c: c.similarity_score, reverse=True)

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"Retrieved {len(chunks)}/{len(raw_results)} chunks above threshold={min_score} "
            f"for query='{query[:60]}...' in {elapsed_ms:.2f}ms"
        )

        return RetrievalResult(chunks=chunks, query=query, retrieval_time_ms=elapsed_ms)
