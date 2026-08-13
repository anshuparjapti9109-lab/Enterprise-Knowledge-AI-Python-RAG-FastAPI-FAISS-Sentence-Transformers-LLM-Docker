# syntax=docker/dockerfile:1
FROM python:3.14.5-slim AS base

# Prevents Python from writing .pyc files and buffers stdout, which keeps
# container logs flowing to `docker logs` immediately.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies required by PyMuPDF, faiss-cpu, and matplotlib.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (separate layer) so code changes don't
# invalidate the (slow) dependency install layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model at build time so the first container
# start isn't slowed down by a model download.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy application code.
COPY app ./app
COPY evaluation ./evaluation
COPY tests ./tests
COPY sample_data ./sample_data
COPY .env.example ./.env.example

# Runtime data directories (mounted as a volume in docker-compose).
RUN mkdir -p /app/data/uploads /app/data/index /app/data/cache /app/data/logs /app/data/eval_reports

# Run as a non-root user for defense in depth.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
