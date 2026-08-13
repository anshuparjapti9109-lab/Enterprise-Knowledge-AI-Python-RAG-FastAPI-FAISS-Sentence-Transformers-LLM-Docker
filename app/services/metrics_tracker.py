"""
In-process metrics tracking.

Accumulates lightweight runtime statistics (query counts, average latencies)
for exposure via the `/metrics` endpoint. Deliberately simple and
in-memory: for a production deployment this would be replaced or augmented
with a real metrics backend (Prometheus, StatsD, etc.), but the interface
here is what the rest of the app depends on so that swap is contained.
"""
from __future__ import annotations

import threading

from app.services.rag.pipeline import QueryResult


class MetricsTracker:
    """Thread-safe accumulator of query metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_queries = 0
        self._total_rejected = 0
        self._sum_retrieval_ms = 0.0
        self._sum_llm_ms = 0.0
        self._sum_total_ms = 0.0

    def record_query(self, result: QueryResult) -> None:
        with self._lock:
            self._total_queries += 1
            if result.rejected:
                self._total_rejected += 1
            self._sum_retrieval_ms += result.retrieval_time_ms
            self._sum_llm_ms += result.llm_time_ms
            self._sum_total_ms += result.total_time_ms

    def summary(self) -> dict:
        with self._lock:
            n = max(self._total_queries, 1)
            return {
                "total_queries": self._total_queries,
                "total_rejected_queries": self._total_rejected,
                "average_retrieval_time_ms": round(self._sum_retrieval_ms / n, 3),
                "average_llm_time_ms": round(self._sum_llm_ms / n, 3),
                "average_total_time_ms": round(self._sum_total_ms / n, 3),
            }
