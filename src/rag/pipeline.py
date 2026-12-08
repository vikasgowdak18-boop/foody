"""Unified end-to-end ReviewIntel RAG pipeline (Guardrails -> Resolve -> Retrieve -> Generate)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from src.rag.generator import GroqAnswerGenerator
from src.rag.guardrails import check_input_guardrails, validate_generated_answer
from src.rag.resolver import RestaurantResolver
from src.rag.retriever import RetrievedReview, ReviewRetriever

PipelineStatus = Literal[
    "OK",
    "GUARDRAIL_BLOCKED",
    "NOT_FOUND",
    "AMBIGUOUS",
    "NO_REVIEWS",
    "NO_VECTOR_RESULTS",
    "LLM_ERROR",
]

_COMPLAINT_RE = re.compile(
    r"\b(?:complain|complaining|complaint|complaints|problem|problems|issue|issues|bad|worst|negative|low\s+rating|rude|slow|dirty|hygiene|disappoint)\b",
    re.I,
)
_POSITIVE_RE = re.compile(
    r"\b(?:like\s+most|positive|best|strength|strengths|good|great|love|loved|appreciate|praise)\b",
    re.I,
)


def infer_rating_bounds(question: str) -> tuple[float | None, float | None]:
    """Infer optional (min_rating, max_rating) metadata filter from question intent."""
    has_complaint = bool(_COMPLAINT_RE.search(question))
    has_positive = bool(_POSITIVE_RE.search(question))
    if has_complaint and not has_positive:
        return None, 2.5
    if has_positive and not has_complaint:
        return 4.0, None
    return None, None


@dataclass(frozen=True)
class PipelineResponse:
    """Complete structured output returned to the UI or test suite."""

    status: PipelineStatus
    question: str
    restaurant: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    evidence_reviews: list[RetrievedReview] = field(default_factory=list)
    message: str = ""


class ReviewIntelPipeline:
    """Orchestrates Guardrails -> Restaurant Resolution -> Retrieval -> Groq Generation."""

    def __init__(
        self,
        resolver: RestaurantResolver,
        retriever: ReviewRetriever,
        generator: GroqAnswerGenerator,
    ) -> None:
        self.resolver = resolver
        self.retriever = retriever
        self.generator = generator

    def run(
        self,
        question: str,
        restaurant_name: str | None = None,
        location: str | None = None,
        restaurant_id: str | None = None,
        n_results: int = 5,
        client_override: Any | None = None,
    ) -> PipelineResponse:
        """Execute the full RAG pipeline for a user query."""
        has_restaurant_context = bool(restaurant_id or (restaurant_name and restaurant_name.strip()))
        guard = check_input_guardrails(question, has_selected_restaurant=has_restaurant_context)
        if not guard.allowed:
            return PipelineResponse(
                status="GUARDRAIL_BLOCKED",
                question=question,
                answer=guard.message,
                message=guard.message,
            )

        target_query = restaurant_name if (restaurant_name and restaurant_name.strip()) else guard.sanitized_query
        resolution = self.resolver.resolve(
            restaurant_query=target_query,
            location=location,
            restaurant_id=restaurant_id,
        )

        if resolution.status == "NOT_FOUND":
            return PipelineResponse(
                status="NOT_FOUND",
                question=guard.sanitized_query,
                answer=resolution.message,
                message=resolution.message,
            )

        if resolution.status == "AMBIGUOUS":
            return PipelineResponse(
                status="AMBIGUOUS",
                question=guard.sanitized_query,
                candidates=resolution.candidates,
                answer=resolution.message,
                message=resolution.message,
            )

        if resolution.status == "NO_REVIEWS":
            return PipelineResponse(
                status="NO_REVIEWS",
                question=guard.sanitized_query,
                restaurant=resolution.restaurant,
                answer="No reviews available.",
                message="No reviews available.",
            )

        restaurant = resolution.restaurant or {}
        min_r, max_r = infer_rating_bounds(guard.sanitized_query)
        retrieval = self.retriever.retrieve_with_status(
            query=guard.sanitized_query,
            restaurant_id=str(restaurant["restaurant_id"]),
            n_results=n_results,
            min_rating=min_r,
            max_rating=max_r,
        )

        if retrieval.status == "NO_RESULTS" or not retrieval.reviews:
            msg = (
                "No reviews available in the current vector index for this restaurant yet. "
                "Please run the Phase 3 indexing script to index all restaurants."
            )
            return PipelineResponse(
                status="NO_VECTOR_RESULTS",
                question=guard.sanitized_query,
                restaurant=restaurant,
                answer=msg,
                message=msg,
            )

        gen = self.generator.generate(
            question=guard.sanitized_query,
            restaurant=restaurant,
            reviews=retrieval.reviews,
            low_relevance=(retrieval.status == "LOW_RELEVANCE"),
            client_override=client_override,
        )

        if not gen.success:
            return PipelineResponse(
                status="LLM_ERROR",
                question=guard.sanitized_query,
                restaurant=restaurant,
                answer=gen.error_message,
                evidence_reviews=retrieval.reviews,
                message=gen.error_message,
            )

        validation = validate_generated_answer(
            answer=gen.answer,
            restaurant=restaurant,
            retrieved_reviews=retrieval.reviews,
        )

        return PipelineResponse(
            status="OK",
            question=guard.sanitized_query,
            restaurant=restaurant,
            answer=validation.answer,
            evidence_reviews=retrieval.reviews,
            message=validation.reason,
        )
