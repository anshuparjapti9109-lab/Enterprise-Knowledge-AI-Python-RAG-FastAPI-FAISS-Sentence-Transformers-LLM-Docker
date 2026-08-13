"""
Application entrypoint.

Creates the FastAPI app, wires up the shared RAGPipeline and metrics tracker
on application startup, mounts the API router, and configures CORS and
global exception handling.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.services.metrics_tracker import MetricsTracker
from app.services.rag.pipeline import RAGPipeline
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the RAG pipeline (embedding model + FAISS index) once at startup."""
    settings = get_settings()
    logger.info(f"Starting {settings.app_name} v{settings.app_version} ({settings.environment})")
    app.state.pipeline = RAGPipeline()
    app.state.metrics = MetricsTracker()
    logger.info("Startup complete. Application is ready to serve requests.")
    yield
    logger.info("Shutting down. Persisting vector store...")
    app.state.pipeline.vector_store.save()
    logger.info("Shutdown complete.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "A production-style Retrieval-Augmented Generation platform for answering "
            "questions from enterprise PDF documents, with source attribution, "
            "confidence-based hallucination rejection, and pluggable LLM providers."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_allow_origins.split(",")],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix="/api/v1")

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(f"Unhandled exception on {request.method} {request.url.path}: {exc}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    @app.get("/", tags=["System"], summary="Root")
    async def root() -> dict:
        return {
            "app": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()
