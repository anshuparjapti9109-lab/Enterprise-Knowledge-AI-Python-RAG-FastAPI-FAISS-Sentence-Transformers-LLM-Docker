"""
Confidence layer.

Scores a retrieval result's trustworthiness before it is ever sent to the
LLM. Low-confidence retrievals are rejected up front with a canned "not
enough evidence" response rather than letting a weakly-grounded generation
happen and risk hallucination.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.services.rag.retriever import RetrievalResult
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("confidence")

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I don't have enough evidence in the uploaded documents to answer this confidently."
)


@dataclass
class ConfidenceAssessment:
    """The outcome of scoring a retrieval result's confidence."""

    confidence_score: float
    is_confident: bool
    top_similarity: float
    average_similarity: float
    num_supporting_chunks: int
    reason: str


class ConfidenceScorer:
    """
    Computes a confidence score in [0, 1] for a retrieval result.

    The score is a weighted combination of:
        - top_similarity: how well the single best chunk matches the query.
        - support: how many chunks cleared the relevance bar (more
          independent supporting evidence -> higher confidence).
        - consistency: how close the average score is to the top score
          (a single strong hit surrounded by weak ones is less trustworthy
          than several consistently strong hits).

    Design note: the support and consistency components are deliberately
    scaled by `top_similarity` before being added in. Without this scaling,
    a retrieval with many weak-but-consistent chunks (e.g. several chunks
    all scoring ~0.1) could accumulate enough "support" and "consistency"
    bonus to clear the confidence threshold even though none of the
    evidence is actually a good match for the query -- exactly the
    hallucination risk this layer exists to catch. Scaling by
    `top_similarity` ensures support/consistency can only amplify already
    -reasonable evidence, never manufacture confidence out of weak matches.
    An explicit `min_top_similarity` floor is also enforced as a hard gate.
    """

    def __init__(
        self,
        similarity_weight: float | None = None,
        support_weight: float | None = None,
        consistency_weight: float | None = None,
        reject_threshold: float | None = None,
        min_supporting_chunks: int | None = None,
        min_top_similarity: float | None = None,
    ) -> None:
        settings = get_settings()
        self.similarity_weight = similarity_weight or settings.confidence_similarity_weight
        self.support_weight = support_weight or settings.confidence_support_weight
        self.consistency_weight = consistency_weight or settings.confidence_consistency_weight
        self.reject_threshold = reject_threshold or settings.confidence_reject_threshold
        self.min_supporting_chunks = (
            min_supporting_chunks if min_supporting_chunks is not None else settings.min_supporting_chunks
        )
        self.min_top_similarity = (
            min_top_similarity if min_top_similarity is not None else settings.confidence_min_top_similarity
        )

    def score(self, retrieval_result: RetrievalResult) -> ConfidenceAssessment:
        chunks = retrieval_result.chunks

        if not chunks:
            return ConfidenceAssessment(
                confidence_score=0.0,
                is_confident=False,
                top_similarity=0.0,
                average_similarity=0.0,
                num_supporting_chunks=0,
                reason="No chunks passed the minimum similarity threshold.",
            )

        scores = [c.similarity_score for c in chunks]
        top_similarity = max(scores)
        average_similarity = sum(scores) / len(scores)
        num_supporting = len(chunks)

        # Support ratio saturates at 3 supporting chunks: beyond that, more
        # chunks don't meaningfully increase our trust in the answer.
        support_component = min(num_supporting / 3.0, 1.0)

        # Consistency: how close the average is to the top score (1.0 means
        # every chunk is as good as the best one).
        consistency_component = average_similarity / top_similarity if top_similarity > 0 else 0.0

        # Support and consistency are scaled by top_similarity so they can
        # only amplify already-reasonable evidence, not manufacture
        # confidence out of a pile of weak matches.
        confidence_score = self.similarity_weight * top_similarity + top_similarity * (
            self.support_weight * support_component + self.consistency_weight * consistency_component
        )
        confidence_score = max(0.0, min(1.0, confidence_score))

        is_confident = (
            confidence_score >= self.reject_threshold
            and num_supporting >= self.min_supporting_chunks
            and top_similarity >= self.min_top_similarity
        )

        reason = (
            "Sufficient grounding evidence found."
            if is_confident
            else (
                f"Confidence {confidence_score:.2f} below threshold {self.reject_threshold:.2f}, "
                f"top similarity {top_similarity:.2f} below floor {self.min_top_similarity:.2f}, "
                f"or insufficient supporting chunks ({num_supporting} < {self.min_supporting_chunks})."
            )
        )

        logger.info(
            f"Confidence assessment: score={confidence_score:.3f} confident={is_confident} "
            f"top_sim={top_similarity:.3f} avg_sim={average_similarity:.3f} support={num_supporting}"
        )

        return ConfidenceAssessment(
            confidence_score=confidence_score,
            is_confident=is_confident,
            top_similarity=top_similarity,
            average_similarity=average_similarity,
            num_supporting_chunks=num_supporting,
            reason=reason,
        )
