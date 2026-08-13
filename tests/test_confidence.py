"""Unit tests for app.services.rag.confidence."""
from __future__ import annotations

from app.services.rag.confidence import ConfidenceScorer
from app.services.rag.retriever import RetrievalResult, RetrievedChunk


def make_result(scores: list[float]) -> RetrievalResult:
    chunks = [
        RetrievedChunk(
            chunk_id=f"c{i}",
            document_id="doc-1",
            document_name="doc.pdf",
            page_number=1,
            text="some supporting text",
            similarity_score=s,
        )
        for i, s in enumerate(scores)
    ]
    return RetrievalResult(chunks=chunks, query="test query", retrieval_time_ms=1.0)


def test_empty_retrieval_has_zero_confidence():
    scorer = ConfidenceScorer()
    assessment = scorer.score(make_result([]))
    assert assessment.confidence_score == 0.0
    assert not assessment.is_confident


def test_strong_consistent_matches_are_confident():
    scorer = ConfidenceScorer(reject_threshold=0.35)
    assessment = scorer.score(make_result([0.9, 0.88, 0.85]))
    assert assessment.is_confident
    assert assessment.confidence_score > 0.35


def test_weak_matches_are_rejected():
    scorer = ConfidenceScorer(reject_threshold=0.35)
    assessment = scorer.score(make_result([0.28, 0.26]))
    assert not assessment.is_confident


def test_single_strong_hit_among_weak_ones_reduces_confidence_vs_consistent():
    scorer = ConfidenceScorer(reject_threshold=0.0)
    consistent = scorer.score(make_result([0.8, 0.79, 0.78]))
    inconsistent = scorer.score(make_result([0.8, 0.2, 0.15]))
    assert consistent.confidence_score > inconsistent.confidence_score


def test_min_supporting_chunks_enforced():
    scorer = ConfidenceScorer(reject_threshold=0.1, min_supporting_chunks=3)
    assessment = scorer.score(make_result([0.9, 0.9]))
    assert not assessment.is_confident
