"""
API routes.

Implements the full public REST surface of the Enterprise Knowledge AI
platform: upload, index, query, document listing/deletion, health, and
metrics.
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.api.schemas import (
    ConfidenceSchema,
    DeleteResponse,
    DocumentListResponse,
    DocumentSchema,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
    SourceSchema,
    UploadResponse,
)
from app.services.rag.pdf_loader import DuplicateDocumentError
from app.services.rag.pipeline import RAGPipeline
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("api")
router = APIRouter()


def get_pipeline(request: Request) -> RAGPipeline:
    """Dependency that returns the shared RAGPipeline instance from app state."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not yet initialized.")
    return pipeline


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    summary="Upload a PDF document",
)
async def upload_document(
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> UploadResponse:
    """Upload a PDF, save it to disk, and immediately index it into the vector store."""
    settings = get_settings()

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.max_upload_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum upload size of {settings.max_upload_mb} MB.",
        )

    safe_filename = f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    destination = settings.upload_dir / safe_filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "wb") as f:
        f.write(contents)

    logger.info(f"Received upload: {file.filename} ({size_mb:.2f} MB) -> {destination}")

    try:
        ingestion_result = pipeline.ingest_document(destination, document_name=file.filename)
    except DuplicateDocumentError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return UploadResponse(
        document_id=ingestion_result.document.document_id,
        document_name=ingestion_result.document.document_name,
        num_pages=ingestion_result.document.num_pages,
        message=f"Document uploaded and indexed with {ingestion_result.num_chunks} chunks.",
    )


@router.post(
    "/index",
    response_model=IndexResponse,
    tags=["Documents"],
    summary="Re-index an already-uploaded document",
)
async def index_document(
    request: IndexRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IndexResponse:
    """
    Re-index a document that was previously uploaded (e.g. after tuning
    chunking parameters). Looks up the original file path from the stored
    document registry.
    """
    doc_info = pipeline.vector_store.get_document(request.document_id)
    if not doc_info:
        raise HTTPException(status_code=404, detail=f"Document '{request.document_id}' not found.")

    file_path = Path(doc_info["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=410, detail="Original file no longer exists on disk.")

    # Remove existing chunks for this document before re-indexing to avoid duplication.
    pipeline.vector_store.delete_document(request.document_id)
    ingestion_result = pipeline.ingest_document(file_path, document_name=doc_info["document_name"])

    return IndexResponse(
        document_id=ingestion_result.document.document_id,
        document_name=ingestion_result.document.document_name,
        num_chunks=ingestion_result.num_chunks,
        ingestion_time_ms=ingestion_result.ingestion_time_ms,
        message="Document re-indexed successfully.",
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["Query"],
    summary="Ask a question against the indexed knowledge base",
)
async def query(
    request: Request,
    body: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Answer a natural-language question using retrieval-augmented generation."""
    if pipeline.vector_store.total_chunks == 0:
        raise HTTPException(status_code=400, detail="No documents have been indexed yet.")

    result = pipeline.answer_query(
        question=body.question,
        top_k=body.top_k,
        document_id_filter=body.document_id,
    )

    metrics = getattr(request.app.state, "metrics", None)
    if metrics is not None:
        metrics.record_query(result)

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        sources=[
            SourceSchema(
                document_name=s.document_name,
                page_number=s.page_number,
                chunk_id=s.chunk_id,
                similarity_score=s.similarity_score,
            )
            for s in result.sources
        ],
        confidence=ConfidenceSchema(
            confidence_score=result.confidence.confidence_score,
            is_confident=result.confidence.is_confident,
            top_similarity=result.confidence.top_similarity,
            average_similarity=result.confidence.average_similarity,
            num_supporting_chunks=result.confidence.num_supporting_chunks,
            reason=result.confidence.reason,
        ),
        retrieval_time_ms=result.retrieval_time_ms,
        llm_time_ms=result.llm_time_ms,
        total_time_ms=result.total_time_ms,
        llm_provider=result.llm_provider,
        rejected=result.rejected,
    )


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
    summary="List all indexed documents",
)
async def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> DocumentListResponse:
    docs = pipeline.list_documents()
    return DocumentListResponse(
        documents=[
            DocumentSchema(
                document_id=d["document_id"],
                document_name=d["document_name"],
                num_pages=d["num_pages"],
                num_chunks=d["num_chunks"],
                total_chars=d["total_chars"],
            )
            for d in docs
        ],
        total=len(docs),
    )


@router.delete(
    "/document/{document_id}",
    response_model=DeleteResponse,
    tags=["Documents"],
    summary="Delete a document and its chunks",
)
async def delete_document(document_id: str, pipeline: RAGPipeline = Depends(get_pipeline)) -> DeleteResponse:
    deleted = pipeline.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    return DeleteResponse(document_id=document_id, deleted=True, message="Document deleted successfully.")


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        embedding_model=settings.embedding_model_name,
        llm_provider=settings.llm_provider,
        total_documents=len(pipeline.list_documents()),
        total_chunks=pipeline.vector_store.total_chunks,
    )


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["System"],
    summary="Runtime metrics",
)
async def metrics(request: Request, pipeline: RAGPipeline = Depends(get_pipeline)) -> MetricsResponse:
    metrics_tracker = getattr(request.app.state, "metrics", None)
    summary = metrics_tracker.summary() if metrics_tracker else {
        "total_queries": 0,
        "total_rejected_queries": 0,
        "average_retrieval_time_ms": 0.0,
        "average_llm_time_ms": 0.0,
        "average_total_time_ms": 0.0,
    }
    return MetricsResponse(
        total_documents=len(pipeline.list_documents()),
        total_chunks=pipeline.vector_store.total_chunks,
        **summary,
    )
