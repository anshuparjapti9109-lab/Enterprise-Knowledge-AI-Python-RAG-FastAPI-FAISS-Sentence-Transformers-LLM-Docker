"""
Vector storage.

Wraps a FAISS index (inner-product search over normalized vectors, which is
equivalent to cosine similarity) together with a parallel metadata store, and
handles persistence to / loading from disk so the index survives restarts.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, asdict
from pathlib import Path

import faiss
import numpy as np

from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("vector_store")


@dataclass
class ChunkMetadata:
    """Metadata stored alongside each vector in the FAISS index."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    token_count: int


class VectorStore:
    """
    A FAISS-backed vector store with metadata and disk persistence.

    Internally uses `IndexFlatIP` (exact inner-product search) over
    L2-normalized embeddings, which is mathematically equivalent to cosine
    similarity search and is simple, exact, and fast enough for the corpus
    sizes typical of a single-tenant internal knowledge base.
    """

    def __init__(self, dimension: int, index_dir: Path | None = None) -> None:
        settings = get_settings()
        self.dimension = dimension
        self.index_dir = index_dir or settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._index_path = self.index_dir / "faiss.index"
        self._metadata_path = self.index_dir / "metadata.jsonl"
        self._documents_path = self.index_dir / "documents.json"

        self._lock = threading.RLock()
        self._index: faiss.Index = faiss.IndexFlatIP(dimension)
        self._metadata: list[ChunkMetadata] = []
        self._documents: dict[str, dict] = {}  # document_id -> document info

        self._load_if_exists()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _load_if_exists(self) -> None:
        if self._index_path.exists() and self._metadata_path.exists():
            try:
                self._index = faiss.read_index(str(self._index_path))
                with open(self._metadata_path, "r", encoding="utf-8") as f:
                    self._metadata = [ChunkMetadata(**json.loads(line)) for line in f if line.strip()]
                if self._documents_path.exists():
                    with open(self._documents_path, "r", encoding="utf-8") as f:
                        self._documents = json.load(f)
                logger.info(
                    f"Loaded FAISS index with {self._index.ntotal} vectors and "
                    f"{len(self._documents)} documents from {self.index_dir}"
                )
            except Exception as exc:  # pragma: no cover
                logger.error(f"Failed to load persisted index, starting empty: {exc}")
                self._index = faiss.IndexFlatIP(self.dimension)
                self._metadata = []
                self._documents = {}

    def save(self) -> None:
        """Persist the FAISS index, chunk metadata, and document registry to disk."""
        with self._lock:
            faiss.write_index(self._index, str(self._index_path))
            with open(self._metadata_path, "w", encoding="utf-8") as f:
                for meta in self._metadata:
                    f.write(json.dumps(asdict(meta)) + "\n")
            with open(self._documents_path, "w", encoding="utf-8") as f:
                json.dump(self._documents, f, indent=2)
        logger.info(f"Persisted index ({self._index.ntotal} vectors) to {self.index_dir}")

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def add_document(self, document_id: str, document_info: dict) -> None:
        with self._lock:
            self._documents[document_id] = document_info

    def add_chunks(self, vectors: np.ndarray, metadata_list: list[ChunkMetadata]) -> None:
        """Add a batch of vectors and their corresponding metadata."""
        if vectors.shape[0] != len(metadata_list):
            raise ValueError("Number of vectors must match number of metadata entries")
        if vectors.shape[0] == 0:
            return
        with self._lock:
            self._index.add(vectors.astype(np.float32))
            self._metadata.extend(metadata_list)
        logger.info(f"Added {len(metadata_list)} chunks to vector store (total={self._index.ntotal})")

    def delete_document(self, document_id: str) -> int:
        """
        Remove all chunks belonging to a document by rebuilding the index
        without them. FAISS's flat index does not support O(1) deletion, so
        a full rebuild is the correct, simple approach at this scale.

        Returns the number of chunks removed.
        """
        with self._lock:
            keep_indices = [i for i, m in enumerate(self._metadata) if m.document_id != document_id]
            removed = len(self._metadata) - len(keep_indices)
            if removed == 0:
                return 0

            if keep_indices:
                remaining_vectors = np.vstack(
                    [self._index.reconstruct(i) for i in keep_indices]
                ).astype(np.float32)
            else:
                remaining_vectors = np.empty((0, self.dimension), dtype=np.float32)

            new_index = faiss.IndexFlatIP(self.dimension)
            if remaining_vectors.shape[0] > 0:
                new_index.add(remaining_vectors)

            self._index = new_index
            self._metadata = [self._metadata[i] for i in keep_indices]
            self._documents.pop(document_id, None)

        logger.info(f"Deleted document {document_id}: removed {removed} chunks")
        return removed

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        document_id_filter: str | None = None,
    ) -> list[tuple[ChunkMetadata, float]]:
        """
        Search for the `top_k` most similar chunks to `query_vector`.

        If `document_id_filter` is set, restricts results to chunks from that
        document by over-fetching and filtering (simple and correct at this
        corpus scale).

        Returns a list of (ChunkMetadata, similarity_score) tuples, ordered
        by descending similarity.
        """
        with self._lock:
            total = self._index.ntotal
            if total == 0:
                return []

            fetch_k = min(total, top_k * 5) if document_id_filter else min(total, top_k)
            query = query_vector.reshape(1, -1).astype(np.float32)
            scores, indices = self._index.search(query, fetch_k)

            results: list[tuple[ChunkMetadata, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue
                meta = self._metadata[idx]
                if document_id_filter and meta.document_id != document_id_filter:
                    continue
                results.append((meta, float(score)))
                if len(results) >= top_k:
                    break

            return results

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def total_chunks(self) -> int:
        return self._index.ntotal

    def list_documents(self) -> list[dict]:
        with self._lock:
            return list(self._documents.values())

    def get_document(self, document_id: str) -> dict | None:
        return self._documents.get(document_id)

    def document_exists(self, document_id: str) -> bool:
        return document_id in self._documents
