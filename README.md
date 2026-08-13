<div align="center">

# 🧠 Enterprise Knowledge AI

**A production-style Retrieval-Augmented Generation (RAG) platform for answering questions from enterprise PDF documents.**

Source attribution · Confidence-based hallucination rejection · Pluggable LLM providers · Full evaluation suite

![Python](https://img.shields.io/badge/python-3.14%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/vector%20search-FAISS-4b8bbe)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Key Features](#key-features)
4. [Folder Structure](#folder-structure)
5. [Requirements](#requirements)
6. [Quickstart — Docker](#quickstart--docker-recommended)
7. [Quickstart — Local Python](#quickstart--local-python)
8. [API Usage](#api-usage)
9. [Evaluation Suite](#running-the-evaluation-suite)
10. [Tests](#running-tests)
11. [Configuration Reference](#configuration-reference)
12. [Roadmap](#roadmap)
13. [License](#license)

---

## Overview

Enterprise Knowledge AI lets you upload internal PDFs (handbooks, policies, specs, reports) and ask natural-language questions against them. Every answer comes back with the exact **document, page, and chunk** it was grounded in, and a **confidence layer rejects the query before calling the LLM** if there isn't enough supporting evidence — so the system says *"I don't know"* instead of guessing.

Built with **FastAPI**, **FAISS**, and **Sentence Transformers**, fully containerized with **Docker Compose**, and shipped with a CLI evaluation suite for retrieval quality, latency, and faithfulness.

---

## Architecture

```
                    ┌─────────────────────────────────────────────────────────┐
                    │                        Client                           │
                    │        (curl / Swagger UI / frontend app)                │
                    └───────────────────────────┬───────────────────────────┘
                                                  │ REST (FastAPI)
                    ┌───────────────────────────▼───────────────────────────┐
                    │                     API Layer                          │
                    │   /upload  /index  /query  /documents  /health         │
                    │            /document/{id}  /metrics                    │
                    └───────────────────────────┬───────────────────────────┘
                                                  │
                    ┌───────────────────────────▼───────────────────────────┐
                    │                    RAG Pipeline                        │
                    │                                                         │
                    │  PDF Loader ──▶ Text Cleaning ──▶ Semantic Chunker      │
                    │       │                                  │             │
                    │       ▼                                  ▼             │
                    │  Duplicate Detection               Embedding Service   │
                    │                                          │             │
                    │                                          ▼             │
                    │                                   FAISS Vector Store   │
                    │                                          │             │
                    │   Query ──▶ Retriever ──▶ Confidence Scorer            │
                    │                                  │                     │
                    │                     ┌────────────┴───────────┐         │
                    │              Reject (low conf.)        Proceed         │
                    │           "not enough evidence"              │         │
                    │                                               ▼         │
                    │                                        LLM Provider    │
                    │                              (OpenAI / Anthropic /     │
                    │                               Groq / HF / Mock)        │
                    │                                               │         │
                    │                                               ▼         │
                    │                              Grounded Answer + Sources │
                    └─────────────────────────────────────────────────────────┘
                                                  │
                    ┌───────────────────────────▼───────────────────────────┐
                    │                  Evaluation Suite                      │
                    │   Retrieval Precision/Recall/MRR • Latency (p50/p95)   │
                    │   Faithfulness • Groundedness  →  CSV + PNG reports    │
                    └─────────────────────────────────────────────────────────┘
```

---

## Key Features

| | |
|---|---|
| 📄 **PDF ingestion** | PyMuPDF-based per-page extraction, header/footer stripping, whitespace normalization, SHA-256 duplicate detection |
| ✂️ **Semantic chunking** | Paragraph-aware, 500-token chunks with 100-token overlap; sentence-level fallback for long paragraphs |
| 🔎 **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` by default, swappable via one env variable, with disk-backed caching and batched inference |
| 🗂️ **FAISS vector store** | Exact cosine similarity (`IndexFlatIP` over normalized vectors), persisted to disk, with per-vector metadata |
| 🛡️ **Confidence layer** | Rejects low-evidence queries *before* calling the LLM instead of risking a hallucinated answer |
| 🔌 **Pluggable LLM providers** | OpenAI, Anthropic Claude, Groq, HuggingFace Inference, or an offline deterministic `mock` provider — zero API keys needed for demos/CI |
| 📎 **Source attribution** | Every answer returns the document name, page number, chunk ID, and similarity score behind it |
| 📊 **Evaluation suite** | Precision@K / Recall@K / MRR, latency percentiles (p50/p95/p99), faithfulness/groundedness — CSV + chart output |
| 📝 **Structured logging** | Loguru, console + rotating JSON file sink |
| 🐳 **Dockerized** | One `docker compose up` and the whole stack is running, with a healthcheck and persistent named volume |

---

## Folder Structure

```
enterprise-knowledge-ai/
├── app/
│   ├── api/
│   │   ├── routes.py          # All REST endpoints
│   │   └── schemas.py         # Pydantic request/response models
│   ├── services/
│   │   ├── metrics_tracker.py # In-memory query metrics for /metrics
│   │   └── rag/
│   │       ├── pdf_loader.py    # PDF ingestion + cleaning + dedup
│   │       ├── chunking.py      # Semantic chunking
│   │       ├── embedding.py     # Sentence-Transformers embeddings + cache
│   │       ├── vector_store.py  # FAISS index + metadata + persistence
│   │       ├── retriever.py     # Top-K retrieval + score filtering
│   │       ├── confidence.py    # Confidence scoring / rejection
│   │       ├── llm.py           # Multi-provider LLM abstraction
│   │       └── pipeline.py      # End-to-end orchestrator
│   ├── utils/
│   │   ├── config.py           # Pydantic Settings (env-driven config)
│   │   └── logger.py           # Loguru structured logging setup
│   └── main.py                 # FastAPI app + startup/shutdown lifecycle
├── evaluation/
│   ├── retrieval_metrics.py    # Precision@K, Recall@K, MRR
│   ├── latency.py              # p50/p95/p99 latency measurement
│   ├── faithfulness.py         # Faithfulness / groundedness scoring
│   ├── evaluate.py             # CLI runner producing CSV + PNG reports
│   └── eval_dataset.json       # Example evaluation questions
├── tests/                      # pytest suite (chunking, retriever, API, eval)
├── sample_data/                # Place sample PDFs here for manual testing
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── LICENSE
```

---

## Requirements

- **Python 3.14+** (developed and tested against **3.14.5**)
- **Docker + Docker Compose** (recommended — no local Python setup needed at all)
- ~2 GB free disk for the embedding model and dependency cache on first run

> All dependency versions in `requirements.txt` are pinned to releases that officially support Python 3.14.

---

## Quickstart — Docker (recommended)

Docker sidesteps Python-version and dependency setup entirely — the container already runs Python 3.14.5.

```bash
git clone <this-repo-url>
cd enterprise-knowledge-ai

cp .env.example .env
# Edit .env and set LLM_PROVIDER + the matching API key if you want real
# LLM answers instead of the offline mock provider.

docker compose up --build
```

The API is now live at **http://localhost:8000** — open **http://localhost:8000/docs** for the interactive Swagger UI.

Uploaded PDFs, the FAISS index, embedding cache, and logs all persist in the `knowledge-data` named volume across restarts.

```bash
docker compose down            # stop, keep data volume
docker compose down -v         # stop, remove data volume too
```

---

## Quickstart — Local Python

Requires **Python 3.14+** on your PATH (`python --version` to check).

```bash
git clone <this-repo-url>
cd enterprise-knowledge-ai

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000/docs**.

---

## API Usage

All endpoints are under the `/api/v1` prefix and documented interactively at `/docs`.

### Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@sample_data/employee_handbook.pdf"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many remote work days are employees allowed?", "top_k": 5}'
```

Example response:

```json
{
  "question": "How many remote work days are employees allowed?",
  "answer": "Employees may work remotely up to three days per week with manager approval...",
  "sources": [
    {
      "document_name": "Employee_Handbook.pdf",
      "page_number": 14,
      "chunk_id": "83f1c2...",
      "similarity_score": 0.91
    }
  ],
  "confidence": {
    "confidence_score": 0.82,
    "is_confident": true,
    "top_similarity": 0.91,
    "average_similarity": 0.84,
    "num_supporting_chunks": 3,
    "reason": "Sufficient grounding evidence found."
  },
  "retrieval_time_ms": 12.4,
  "llm_time_ms": 340.1,
  "total_time_ms": 353.9,
  "llm_provider": "mock",
  "rejected": false
}
```

### Other endpoints

| Method | Path                     | Description                              |
|--------|--------------------------|-------------------------------------------|
| POST   | `/api/v1/upload`         | Upload and index a PDF                    |
| POST   | `/api/v1/index`          | Re-index an already-uploaded document     |
| POST   | `/api/v1/query`          | Ask a question                            |
| GET    | `/api/v1/documents`      | List all indexed documents                |
| DELETE | `/api/v1/document/{id}`  | Delete a document and its chunks          |
| GET    | `/api/v1/health`         | Health check                              |
| GET    | `/api/v1/metrics`        | Runtime query metrics                     |

---

## Running the Evaluation Suite

With the container (or local server) running and at least one document indexed:

```bash
# Inside the running container:
docker compose exec enterprise-knowledge-ai python -m evaluation.evaluate

# Or locally:
python -m evaluation.evaluate --top-k 5
```

This writes to `data/eval_reports/`:

- `latency_report.csv` / `latency_chart.png` — per-query latency by stage
- `faithfulness_report.csv` / `faithfulness_chart.png` — per-query faithfulness & groundedness
- `retrieval_summary.csv` — Precision@K / Recall@K / MRR (only if `eval_dataset.json` includes labeled `relevant_chunk_ids`)
- `summary.json` — combined machine-readable summary

Edit `evaluation/eval_dataset.json` to point at questions relevant to your own documents for meaningful results.

---

## Running Tests

```bash
pytest -v
```

The test suite covers chunking, embeddings, the retriever/vector store, the confidence layer, PDF ingestion, the evaluation metrics, and a full API integration test — all running fully offline via the `mock` LLM provider.

---

## Configuration Reference

All configuration is environment-driven (see `.env.example`). Notable settings:

| Variable                      | Default                                        | Description                                   |
|--------------------------------|-------------------------------------------------|------------------------------------------------|
| `LLM_PROVIDER`                | `mock`                                          | `openai` \| `anthropic` \| `groq` \| `huggingface` \| `mock` |
| `EMBEDDING_MODEL_NAME`        | `sentence-transformers/all-MiniLM-L6-v2`        | Any Sentence-Transformers model                |
| `CHUNK_SIZE_TOKENS`           | `500`                                           | Target chunk size                              |
| `CHUNK_OVERLAP_TOKENS`        | `100`                                           | Overlap between consecutive chunks             |
| `DEFAULT_TOP_K`               | `5`                                              | Chunks retrieved per query                     |
| `MIN_SIMILARITY_SCORE`        | `0.25`                                           | Chunks below this score are discarded          |
| `CONFIDENCE_REJECT_THRESHOLD` | `0.35`                                           | Below this, queries are rejected               |

---

## Roadmap

- Lightweight web frontend (chat UI) on top of the existing REST API
- Hybrid retrieval (BM25 + dense) for better recall on exact-match queries (IDs, dates, names)
- Streaming responses (SSE/WebSocket) for LLM generation
- Prometheus + Grafana dashboards in place of the in-memory metrics tracker
- Incremental/async ingestion for very large document sets via a task queue (Celery/RQ)
- Authentication/authorization (API keys or OAuth2) for multi-tenant deployments
- IVF/HNSW index once corpus size grows beyond ~1M chunks
- LLM-as-judge evaluation mode as a higher-fidelity complement to the lexical faithfulness heuristics

---

## License

MIT — see [LICENSE](LICENSE).
