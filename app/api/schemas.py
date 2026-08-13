"""
Pydantic request/response schemas for the FastAPI layer.

Keeping these separate from the internal dataclasses used by the RAG
pipeline lets the API contract evolve independently of internal
implementation details.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    document_name: str
    num_pages: int
    message: str


class IndexRequest(BaseModel):
    document_id: str = Field(..., description="ID of a previously uploaded document to (re)index.")


class IndexResponse(BaseModel):
    document_id: str
    document_name: str
    num_chunks: int
    ingestion_time_ms: float
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question to ask the knowledge base.")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve.")
    document_id: str | None = Field(default=None, description="Optionally restrict retrieval to one document.")


class SourceSchema(BaseModel):
    document_name: str
    page_number: int
    chunk_id: str
    similarity_score: float


class ConfidenceSchema(BaseModel):
    confidence_score: float
    is_confident: bool
    top_similarity: float
    average_similarity: float
    num_supporting_chunks: int
    reason: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceSchema]
    confidence: ConfidenceSchema
    retrieval_time_ms: float
    llm_time_ms: float
    total_time_ms: float
    llm_provider: str
    rejected: bool


class DocumentSchema(BaseModel):
    document_id: str
    document_name: str
    num_pages: int
    num_chunks: int
    total_chars: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentSchema]
    total: int


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    embedding_model: str
    llm_provider: str
    total_documents: int
    total_chunks: int


class MetricsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    total_queries: int
    total_rejected_queries: int
    average_retrieval_time_ms: float
    average_llm_time_ms: float
    average_total_time_ms: float


class ErrorResponse(BaseModel):
    detail: str
