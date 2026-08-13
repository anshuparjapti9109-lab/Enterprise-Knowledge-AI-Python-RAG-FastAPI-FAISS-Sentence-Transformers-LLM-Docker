"""
RAG pipeline orchestrator.

Wires together PDF loading, chunking, embedding, vector storage, retrieval,
confidence scoring, and LLM generation into a single cohesive service used
by the API layer. This is the one place that owns the full lifecycle of a
document (ingest -> index) and a query (retrieve -> confidence-gate ->
generate -> attribute sources).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from app.services.rag.chunking import Chunk, SemanticChunker
from app.services.rag.confidence import INSUFFICIENT_EVIDENCE_MESSAGE, ConfidenceAssessment, ConfidenceScorer
from app.services.rag.embedding import EmbeddingService
from app.services.rag.llm import LLMClient
from app.services.rag.pdf_loader import DocumentRecord, DuplicateDocumentError, PDFLoader
from app.services.rag.retriever import RetrievedChunk, Retriever
from app.services.rag.vector_store import ChunkMetadata, VectorStore
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("pipeline")


@dataclass
class IngestionResult:
    """Outcome of ingesting and indexing a single document."""

    document: DocumentRecord
    num_chunks: int
    ingestion_time_ms: float


@dataclass
class SourceAttribution:
    """A single source citation attached to a generated answer."""

    document_name: str
    page_number: int
    chunk_id: str
    similarity_score: float


@dataclass
class QueryResult:
    """The full result of answering a user query."""

    question: str
    answer: str
    sources: list[SourceAttribution]
    confidence: ConfidenceAssessment
    retrieval_time_ms: float
    llm_time_ms: float
    total_time_ms: float
    llm_provider: str
    rejected: bool = field(default=False)


class RAGPipeline:
    """
    Central orchestrator for the Retrieval-Augmented Generation platform.

    A single instance is created at application startup and shared across
    requests (see `app.main`), so the embedding model and FAISS index are
    loaded once rather than per-request.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings

        self.pdf_loader = PDFLoader()
        self.chunker = SemanticChunker()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore(dimension=self.embedding_service.dimension)
        self.retriever = Retriever(self.embedding_service, self.vector_store)
        self.confidence_scorer = ConfidenceScorer()
        self.llm_client = LLMClient(settings)

        # Rehydrate the PDF loader's duplicate-detection hash map from
        # persisted document metadata so restarts still catch duplicates.
        for doc in self.vector_store.list_documents():
            content_hash = doc.get("content_hash")
            if content_hash:
                self.pdf_loader.register_hash(content_hash, doc["document_id"])

        logger.info("RAG pipeline initialized and ready.")

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingest_document(self, file_path: str | Path, document_name: str | None = None) -> IngestionResult:
        """
        Ingest a single PDF: load -> clean -> chunk -> embed -> index -> persist.

        Raises:
            DuplicateDocumentError: if an identical document was already ingested.
            ValueError: if the PDF cannot be parsed.
        """
        start = time.perf_counter()

        document, pages = self.pdf_loader.load(file_path, document_name=document_name)
        chunks: list[Chunk] = self.chunker.chunk_document(pages)

        if chunks:
            texts = [c.text for c in chunks]
            vectors = self.embedding_service.embed_texts(texts)
            metadata_list = [
                ChunkMetadata(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_name=c.document_name,
                    page_number=c.page_number,
                    text=c.text,
                    token_count=c.token_count,
                )
                for c in chunks
            ]
            self.vector_store.add_chunks(vectors, metadata_list)

        self.vector_store.add_document(
            document.document_id,
            {
                "document_id": document.document_id,
                "document_name": document.document_name,
                "file_path": document.file_path,
                "content_hash": document.content_hash,
                "num_pages": document.num_pages,
                "total_chars": document.total_chars,
                "num_chunks": len(chunks),
            },
        )
        self.vector_store.save()

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            f"Ingested '{document.document_name}' id={document.document_id} "
            f"chunks={len(chunks)} in {elapsed_ms:.2f}ms"
        )
        return IngestionResult(document=document, num_chunks=len(chunks), ingestion_time_ms=elapsed_ms)

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and all of its chunks. Returns True if it existed."""
        if not self.vector_store.document_exists(document_id):
            return False
        self.vector_store.delete_document(document_id)
        self.vector_store.save()
        return True

    def list_documents(self) -> list[dict]:
        return self.vector_store.list_documents()

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #
    def answer_query(
        self,
        question: str,
        top_k: int | None = None,
        document_id_filter: str | None = None,
    ) -> QueryResult:
        """
        Answer a user question end to end: retrieve -> confidence-gate ->
        generate -> attribute sources.
        """
        total_start = time.perf_counter()

        retrieval_result = self.retriever.retrieve(
            question, top_k=top_k, document_id_filter=document_id_filter
        )
        confidence = self.confidence_scorer.score(retrieval_result)

        if not confidence.is_confident:
            total_ms = (time.perf_counter() - total_start) * 1000
            logger.warning(f"Query rejected for insufficient confidence: '{question[:60]}...'")
            return QueryResult(
                question=question,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                sources=[],
                confidence=confidence,
                retrieval_time_ms=retrieval_result.retrieval_time_ms,
                llm_time_ms=0.0,
                total_time_ms=total_ms,
                llm_provider=self.llm_client.provider.name,
                rejected=True,
            )

        llm_response = self.llm_client.generate_answer(question, retrieval_result.chunks)

        sources = [
            SourceAttribution(
                document_name=c.document_name,
                page_number=c.page_number,
                chunk_id=c.chunk_id,
                similarity_score=c.similarity_score,
            )
            for c in retrieval_result.chunks
        ]

        total_ms = (time.perf_counter() - total_start) * 1000

        return QueryResult(
            question=question,
            answer=llm_response.answer,
            sources=sources,
            confidence=confidence,
            retrieval_time_ms=retrieval_result.retrieval_time_ms,
            llm_time_ms=llm_response.latency_ms,
            total_time_ms=total_ms,
            llm_provider=llm_response.provider,
            rejected=False,
        )
