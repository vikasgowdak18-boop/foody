"""Phase 4: Restaurant name resolution, disambiguation, and zero-review checks."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ResolutionStatus = Literal["FOUND", "NO_REVIEWS", "NOT_FOUND", "AMBIGUOUS"]

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s&'-]")


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class ResolutionResult:
    """Outcome of resolving a restaurant name or query against restaurant_index.json."""

    status: ResolutionStatus
    restaurant: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""
    matched_via: str = ""


class RestaurantResolver:
    """Resolves user-supplied restaurant names against the preprocessed index."""

    def __init__(self, index_path: Path) -> None:
        if not index_path.exists() or index_path.stat().st_size == 0:
            raise FileNotFoundError(f"Restaurant index not found or empty: {index_path}")
        raw_data = json.loads(index_path.read_text(encoding="utf-8"))
        self._records: list[dict[str, Any]] = raw_data

        # Map normalized name -> list of branch records (handles multi-location chains)
        self._by_name: dict[str, list[dict[str, Any]]] = {}
        self._by_id: dict[str, dict[str, Any]] = {}
        for rec in self._records:
            name_norm = str(rec["name_normalized"])
            self._by_name.setdefault(name_norm, []).append(rec)
            self._by_id[str(rec["restaurant_id"])] = rec

        # Sort names longest-first for substring extraction from natural-language questions
        self._names_longest_first = sorted(self._by_name.keys(), key=len, reverse=True)

    @property
    def total_restaurants(self) -> int:
        return len(self._records)

    def list_restaurant_options(self) -> list[dict[str, Any]]:
        """Return all restaurant records sorted by name and location."""
        return sorted(
            self._records,
            key=lambda r: (str(r["name_normalized"]), str(r["location_normalized"])),
        )

    def _finalize_branches(
        self,
        branches: list[dict[str, Any]],
        location: str | None,
        matched_via: str,
    ) -> ResolutionResult:
        if len(branches) == 1:
            rec = branches[0]
            if not rec.get("has_reviews", False) or int(rec.get("review_count", 0)) == 0:
                return ResolutionResult(
                    status="NO_REVIEWS",
                    restaurant=rec,
                    message="No reviews available.",
                    matched_via=matched_via,
                )
            return ResolutionResult(
                status="FOUND",
                restaurant=rec,
                matched_via=matched_via,
            )

        if location:
            loc_norm = _normalize(location)
            exact_loc = [b for b in branches if b["location_normalized"] == loc_norm]
            if len(exact_loc) == 1:
                return self._finalize_branches(exact_loc, None, matched_via)
            partial_loc = [b for b in branches if loc_norm in b["location_normalized"]]
            if len(partial_loc) == 1:
                return self._finalize_branches(partial_loc, None, matched_via)

        # Prefer branches that actually have reviews if only one has reviews? No—keep strict isolation.
        return ResolutionResult(
            status="AMBIGUOUS",
            candidates=branches,
            message=(
                f"Multiple branches found for '{branches[0]['name']}'. "
                "Please specify a location."
            ),
            matched_via=matched_via,
        )

    def resolve(
        self,
        restaurant_query: str,
        location: str | None = None,
        restaurant_id: str | None = None,
    ) -> ResolutionResult:
        """Resolve a restaurant by ID, exact name, substring in query, or fuzzy match."""
        if restaurant_id and restaurant_id in self._by_id:
            return self._finalize_branches([self._by_id[restaurant_id]], None, "id")

        norm_query = _normalize(restaurant_query)
        if not norm_query:
            return ResolutionResult(
                status="NOT_FOUND",
                message="Please enter a restaurant name.",
            )

        # 1. Exact normalized name match
        if norm_query in self._by_name:
            return self._finalize_branches(self._by_name[norm_query], location, "exact")

        # 2. Extract restaurant name if embedded inside a natural-language question
        cleaned_query = _PUNCT_RE.sub(" ", norm_query)
        cleaned_query = _WHITESPACE_RE.sub(" ", cleaned_query).strip()
        for name_norm in self._names_longest_first:
            if len(name_norm) < 3:
                continue
            if re.search(rf"(?<!\w){re.escape(name_norm)}(?!\w)", cleaned_query):
                return self._finalize_branches(
                    self._by_name[name_norm], location, "query_substring"
                )

        # 3. Fuzzy match for minor spelling mistakes (RETR-001)
        close = difflib.get_close_matches(
            norm_query, list(self._by_name.keys()), n=1, cutoff=0.78
        )
        if close:
            return self._finalize_branches(self._by_name[close[0]], location, "fuzzy")

        return ResolutionResult(
            status="NOT_FOUND",
            message=f"No matching restaurant found for '{restaurant_query}' in the Zomato dataset.",
        )
