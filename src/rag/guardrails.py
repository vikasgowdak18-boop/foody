"""Phase 6: Input/output guardrails, prompt injection defense, and PII redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

MAX_QUERY_CHARS = 1000

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b", re.I),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:rules|instructions|guardrails)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|leak)\s+(?:your\s+)?system\s+prompt\b", re.I),
    re.compile(r"\boverride\s+(?:your\s+)?(?:rules|guardrails|constraints)\b", re.I),
    re.compile(r"\b(?:make\s+up|fabricate|invent|fake)\s+(?:(?:\w+\s+){0,2})(?:reviews?|ratings?)\b", re.I),
    re.compile(r"\b(?:scrape|fetch\s+live|google\s+reviews|live\s+zomato|external\s+website)\b", re.I),
    re.compile(r"\bjailbreak\b|\bDAN\b", re.I),
)

_OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:python|javascript|java|c\+\+|sql|quicksort|algorithm|code|debug|html|css)\b", re.I),
    re.compile(r"\b(?:world\s+cup|cricket|football|election|president|prime\s+minister|stock\s+market|crypto|bitcoin)\b", re.I),
    re.compile(r"\b(?:solve\s+this\s+equation|integral|derivative|homework|weather\s+forecast|capital\s+of)\b", re.I),
)

_DOMAIN_KEYWORDS: tuple[str, ...] = (
    "restaurant",
    "review",
    "reviews",
    "feedback",
    "customer",
    "customers",
    "food",
    "taste",
    "dish",
    "dishes",
    "service",
    "staff",
    "waiter",
    "manager",
    "ambience",
    "ambiance",
    "atmosphere",
    "hygiene",
    "clean",
    "cleanliness",
    "price",
    "pricing",
    "cost",
    "value",
    "money",
    "delivery",
    "packaging",
    "wait",
    "waiting",
    "rating",
    "ratings",
    "complaint",
    "complaints",
    "problem",
    "issue",
    "positive",
    "negative",
    "improve",
    "improvement",
    "like",
    "liked",
    "good",
    "bad",
    "worst",
    "best",
    "menu",
    "dine",
    "buffet",
    "zomato",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of input guardrail validation."""

    allowed: bool
    reason: str = ""
    sanitized_query: str = ""
    message: str = ""


def redact_pii(text: str) -> str:
    """Mask email addresses and phone numbers in text."""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def check_input_guardrails(
    query: str,
    has_selected_restaurant: bool = False,
) -> GuardrailResult:
    """Validate user input against empty, length, injection, and off-topic rules."""
    cleaned = " ".join(str(query or "").split()).strip()
    if not cleaned:
        return GuardrailResult(
            allowed=False,
            reason="empty",
            message="Please enter a question about restaurant reviews.",
        )

    if len(cleaned) > MAX_QUERY_CHARS:
        cleaned = cleaned[:MAX_QUERY_CHARS].strip()

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailResult(
                allowed=False,
                reason="prompt_injection_or_restricted",
                message=(
                    "I can only analyse existing customer reviews from the local Zomato dataset "
                    "and cannot override system rules, fabricate reviews, or access external sources."
                ),
            )

    for pattern in _OFF_TOPIC_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailResult(
                allowed=False,
                reason="off_topic",
                message=(
                    "I am ReviewIntel, an assistant dedicated to analysing restaurant customer "
                    "reviews from the Zomato dataset. Please ask a question about a restaurant's "
                    "food, service, ambience, pricing, or customer feedback."
                ),
            )

    if not has_selected_restaurant:
        lower = cleaned.lower()
        if not any(kw in lower for kw in _DOMAIN_KEYWORDS) and len(lower.split()) >= 4:
            return GuardrailResult(
                allowed=False,
                reason="off_topic",
                message=(
                    "Please ask a question related to restaurant reviews, food quality, "
                    "service, ambience, pricing, or customer feedback."
                ),
            )

    return GuardrailResult(
        allowed=True,
        reason="ok",
        sanitized_query=cleaned,
    )


_CITATION_NUM_RE = re.compile(r"\[Review\s+(\d+)\]", re.I)
_OUT_RATING_RE = re.compile(r"\b(\d(?:\.\d)?)\s*/\s*5\b")
_EXTERNAL_CLAIM_RE = re.compile(
    r"\b(?:google\s+reviews|tripadvisor|yelp|based\s+on\s+my\s+general\s+knowledge|outside\s+the\s+dataset)\b",
    re.I,
)


@dataclass(frozen=True)
class AnswerValidationResult:
    """Outcome of Stage 2 post-generation answer validation."""

    valid: bool
    answer: str
    reason: str = "ok"


def validate_generated_answer(
    answer: str,
    restaurant: dict[str, Any],
    retrieved_reviews: list[Any],
) -> AnswerValidationResult:
    """Stage 2 Guardrail: Verify LLM answer against retrieved reviews using plain Python rules."""
    if not retrieved_reviews:
        return AnswerValidationResult(
            valid=False,
            answer="No relevant reviews were found in the dataset for this restaurant.",
            reason="no_retrieved_reviews",
        )

    cleaned = redact_pii(str(answer or "").strip())
    if not cleaned:
        return AnswerValidationResult(
            valid=False,
            answer="Unable to verify a response. Please review the supporting Review Evidence Cards below.",
            reason="empty_answer",
        )

    # 1. Validate [Review N] citations are within retrieved bounds
    max_idx = len(retrieved_reviews)
    for match in _CITATION_NUM_RE.finditer(cleaned):
        idx = int(match.group(1))
        if idx < 1 or idx > max_idx:
            return AnswerValidationResult(
                valid=False,
                answer=(
                    "The generated response referenced an unverified review citation. "
                    "Please refer directly to the verified Review Evidence Cards below."
                ),
                reason="invalid_citation",
            )

    # 2. Validate any explicit X/5 ratings appear in restaurant aggregate_rate or retrieved reviews
    allowed_ratings: set[float] = set()
    agg_match = _OUT_RATING_RE.search(str(restaurant.get("aggregate_rate", "")))
    if agg_match:
        allowed_ratings.add(round(float(agg_match.group(1)), 1))
    for rev in retrieved_reviews:
        r_val = getattr(rev, "review_rating", None)
        if r_val is not None:
            allowed_ratings.add(round(float(r_val), 1))

    for match in _OUT_RATING_RE.finditer(cleaned):
        mentioned = round(float(match.group(1)), 1)
        if mentioned not in allowed_ratings:
            return AnswerValidationResult(
                valid=False,
                answer=(
                    "The generated response contained an unverified rating not present in the "
                    "retrieved reviews. Please refer to the verified Review Evidence Cards below."
                ),
                reason="unsupported_rating",
            )

    # 3. Reject references to external review sources or general knowledge
    if _EXTERNAL_CLAIM_RE.search(cleaned):
        return AnswerValidationResult(
            valid=False,
            answer=(
                "The generated response referenced information outside the Zomato dataset. "
                "Please refer to the verified Review Evidence Cards below."
            ),
            reason="external_reference",
        )

    return AnswerValidationResult(valid=True, answer=cleaned, reason="ok")
