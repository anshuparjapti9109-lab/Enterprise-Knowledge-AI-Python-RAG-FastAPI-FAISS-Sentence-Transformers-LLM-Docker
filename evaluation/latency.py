"""
Latency evaluation.

Measures end-to-end and per-stage (retrieval vs. LLM) response latency across
a batch of queries against a live `RAGPipeline`, and summarizes with
percentile statistics (p50 / p95 / p99), which are far more informative for
production SLAs than a simple average.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from app.services.rag.pipeline import RAGPipeline


@dataclass
class LatencySample:
    query: str
    retrieval_time_ms: float
    llm_time_ms: float
    total_time_ms: float


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(round(pct / 100 * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[index]


def measure_latency(pipeline: RAGPipeline, queries: list[str]) -> dict:
    """Run each query through the pipeline once and collect latency samples."""
    samples: list[LatencySample] = []
    for q in queries:
        result = pipeline.answer_query(q)
        samples.append(
            LatencySample(
                query=q,
                retrieval_time_ms=result.retrieval_time_ms,
                llm_time_ms=result.llm_time_ms,
                total_time_ms=result.total_time_ms,
            )
        )

    total_times = [s.total_time_ms for s in samples]
    retrieval_times = [s.retrieval_time_ms for s in samples]
    llm_times = [s.llm_time_ms for s in samples]

    def summarize(values: list[float]) -> dict:
        if not values:
            return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
        return {
            "mean": statistics.mean(values),
            "p50": _percentile(values, 50),
            "p95": _percentile(values, 95),
            "p99": _percentile(values, 99),
            "min": min(values),
            "max": max(values),
        }

    return {
        "num_queries": len(samples),
        "total_time_ms": summarize(total_times),
        "retrieval_time_ms": summarize(retrieval_times),
        "llm_time_ms": summarize(llm_times),
        "samples": [s.__dict__ for s in samples],
    }
