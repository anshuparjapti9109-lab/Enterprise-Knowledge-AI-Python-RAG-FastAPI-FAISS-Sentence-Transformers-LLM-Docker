"""Unit tests for the evaluation package."""
from __future__ import annotations

import pytest

from evaluation.faithfulness import FaithfulnessCase, evaluate_faithfulness, faithfulness_score, groundedness_ratio
from evaluation.retrieval_metrics import RetrievalEvalCase, evaluate_retrieval, mean_reciprocal_rank


def test_precision_and_recall_perfect_match():
    case = RetrievalEvalCase(
        query="q",
        relevant_chunk_ids={"a", "b"},
        retrieved_chunk_ids=["a", "b", "c"],
    )
    summary = evaluate_retrieval([case], k=3)
    assert summary["recall_at_k"] == 1.0
    assert 0 < summary["precision_at_k"] <= 1.0


def test_mrr_first_relevant_at_rank_two():
    case = RetrievalEvalCase(
        query="q",
        relevant_chunk_ids={"b"},
        retrieved_chunk_ids=["a", "b", "c"],
    )
    assert mean_reciprocal_rank([case]) == pytest.approx(0.5)


def test_evaluate_retrieval_handles_empty_cases():
    summary = evaluate_retrieval([], k=5)
    assert summary["num_cases"] == 0


def test_faithfulness_score_high_for_matching_text():
    case = FaithfulnessCase(
        question="What is the leave policy?",
        answer="Employees accrue fifteen days of paid leave annually.",
        context="Full-time staff accrue fifteen days of paid leave annually per company policy.",
    )
    score = faithfulness_score(case)
    assert score > 0.3


def test_faithfulness_score_zero_for_empty_answer():
    case = FaithfulnessCase(question="q", answer="", context="some context")
    assert faithfulness_score(case) == 0.0


def test_groundedness_ratio_detects_unsupported_claims():
    case = FaithfulnessCase(
        question="q",
        answer="The company was founded in 1875 by aliens.",
        context="The company offers fifteen days of paid leave.",
    )
    ratio = groundedness_ratio(case)
    assert ratio < 0.5


def test_evaluate_faithfulness_aggregates_cases():
    cases = [
        FaithfulnessCase(question="q1", answer="paid leave is fifteen days", context="fifteen days of paid leave"),
        FaithfulnessCase(question="q2", answer="unrelated answer text", context="completely different context"),
    ]
    summary = evaluate_faithfulness(cases)
    assert summary["num_cases"] == 2
    assert "average_faithfulness" in summary
