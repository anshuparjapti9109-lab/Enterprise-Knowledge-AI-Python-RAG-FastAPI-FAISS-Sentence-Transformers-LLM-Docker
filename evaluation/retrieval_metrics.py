"""
Retrieval quality metrics.

Standard information-retrieval metrics computed against a labeled evaluation
set of (query, relevant_chunk_ids) pairs: Precision@K, Recall@K, and
Mean Reciprocal Rank (MRR).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievalEvalCase:
    """A single labeled evaluation example."""

    query: str
    relevant_chunk_ids: set[str]
    retrieved_chunk_ids: list[str]  # ordered, best-first


def precision_at_k(case: RetrievalEvalCase, k: int) -> float:
    """Fraction of the top-K retrieved chunks that are actually relevant."""
    top_k = case.retrieved_chunk_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if cid in case.relevant_chunk_ids)
    return hits / len(top_k)


def recall_at_k(case: RetrievalEvalCase, k: int) -> float:
    """Fraction of all relevant chunks that were captured in the top-K."""
    if not case.relevant_chunk_ids:
        return 0.0
    top_k = set(case.retrieved_chunk_ids[:k])
    hits = len(top_k & case.relevant_chunk_ids)
    return hits / len(case.relevant_chunk_ids)


def reciprocal_rank(case: RetrievalEvalCase) -> float:
    """1 / rank of the first relevant chunk, or 0 if none is retrieved."""
    for rank, cid in enumerate(case.retrieved_chunk_ids, start=1):
        if cid in case.relevant_chunk_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(cases: list[RetrievalEvalCase]) -> float:
    if not cases:
        return 0.0
    return sum(reciprocal_rank(c) for c in cases) / len(cases)


def evaluate_retrieval(cases: list[RetrievalEvalCase], k: int = 5) -> dict[str, float]:
    """Aggregate Precision@K, Recall@K, and MRR across a list of eval cases."""
    if not cases:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "num_cases": 0}

    precisions = [precision_at_k(c, k) for c in cases]
    recalls = [recall_at_k(c, k) for c in cases]

    return {
        "precision_at_k": sum(precisions) / len(precisions),
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr": mean_reciprocal_rank(cases),
        "num_cases": len(cases),
        "k": k,
    }
