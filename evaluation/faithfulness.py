"""
Faithfulness / groundedness evaluation.

Estimates how well a generated answer is supported by its retrieved context,
without requiring an additional paid LLM-as-judge call. Uses TF-IDF cosine
similarity between the answer and its context as a fast, dependency-light
proxy for faithfulness, plus a simple token-overlap "groundedness" ratio.

Note: these are heuristic proxies, not a substitute for human evaluation or
a dedicated LLM-as-judge pipeline, but they are cheap, deterministic, and
useful for regression-testing changes to chunking, retrieval, or prompting.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_WORD_PATTERN = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {w.lower() for w in _WORD_PATTERN.findall(text)}


@dataclass
class FaithfulnessCase:
    """A single (question, answer, context) triple to score."""

    question: str
    answer: str
    context: str  # concatenated retrieved chunk text used to generate the answer


def faithfulness_score(case: FaithfulnessCase) -> float:
    """
    TF-IDF cosine similarity between the answer and its supporting context.

    A high score means the answer's vocabulary and phrasing are closely
    aligned with the retrieved context (i.e. it is unlikely to be
    fabricated); a low score suggests the model may have drifted away from
    the provided evidence.
    """
    if not case.answer.strip() or not case.context.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([case.answer, case.context])
    except ValueError:
        # Happens if vocabulary is empty after stop-word removal.
        return 0.0
    similarity = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return float(similarity)


def groundedness_ratio(case: FaithfulnessCase) -> float:
    """
    Fraction of distinct content words in the answer that also appear
    somewhere in the retrieved context. A low ratio is a warning sign that
    the model introduced claims not present in the source material.
    """
    answer_tokens = _tokenize(case.answer)
    context_tokens = _tokenize(case.context)
    if not answer_tokens:
        return 0.0
    grounded = answer_tokens & context_tokens
    return len(grounded) / len(answer_tokens)


def context_recall(case: FaithfulnessCase, relevant_keywords: set[str]) -> float:
    """
    Fraction of a known set of "must mention" keywords (derived from a
    ground-truth reference answer) that appear in the retrieved context.
    Requires labeled keywords, so this is typically used only when curated
    evaluation data is available.
    """
    if not relevant_keywords:
        return 0.0
    context_tokens = _tokenize(case.context)
    lowered_keywords = {k.lower() for k in relevant_keywords}
    hits = lowered_keywords & context_tokens
    return len(hits) / len(lowered_keywords)


def evaluate_faithfulness(cases: list[FaithfulnessCase]) -> dict:
    """Aggregate faithfulness and groundedness scores across evaluation cases."""
    if not cases:
        return {"average_faithfulness": 0.0, "average_groundedness": 0.0, "num_cases": 0}

    faithfulness_scores = [faithfulness_score(c) for c in cases]
    groundedness_scores = [groundedness_ratio(c) for c in cases]

    return {
        "average_faithfulness": sum(faithfulness_scores) / len(faithfulness_scores),
        "average_groundedness": sum(groundedness_scores) / len(groundedness_scores),
        "num_cases": len(cases),
        "per_case": [
            {
                "question": c.question,
                "faithfulness": f,
                "groundedness": g,
            }
            for c, f, g in zip(cases, faithfulness_scores, groundedness_scores)
        ],
    }
