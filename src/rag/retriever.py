"""Phase 4: Metadata-filtered ChromaDB retrieval with similarity scores and isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import chromadb

from src.ingestion.build_index import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_NAME,
    FastEmbedChromaFunction,
)

RetrievalStatus = Literal["OK", "LOW_RELEVANCE", "NO_RESULTS"]


@dataclass(frozen=True)
class RetrievedReview:
    """A single review chunk retrieved from ChromaDB for a specific restaurant."""

    review_id: str
    restaurant_id: str
    restaurant_name: str
    location: str
    review_rating: float | None
    review_rating_str: str
    aggregate_rate: str
    cuisines: str
    review_text: str
    distance: float | None = None
    similarity_score: float | None = None


@dataclass(frozen=True)
class RetrievalResponse:
    """Structured retrieval outcome including status, reviews, and fallback note."""

    status: RetrievalStatus
    reviews: list[RetrievedReview] = field(default_factory=list)
    message: str = ""


class ReviewRetriever:
    """Retrieves top-K customer reviews strictly filtered by restaurant_id."""

    def __init__(
        self,
        chroma_dir: Path,
        model_name: str = DEFAULT_MODEL_NAME,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        min_similarity_threshold: float = 0.35,
    ) -> None:
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB directory not found at {chroma_dir}. Run Phase 3 build_index first."
            )
        self.min_similarity_threshold = min_similarity_threshold
        self._embedder = FastEmbedChromaFunction(model_name=model_name)
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_collection(
            name=collection_name,
            embedding_function=self._embedder,
        )

    @property
    def indexed_count(self) -> int:
        return self._collection.count()

    @property
    def is_embedder_loaded(self) -> bool:
        return self._embedder.is_loaded

    @staticmethod
    def _build_where(
        restaurant_id: str,
        min_rating: float | None = None,
        max_rating: float | None = None,
    ) -> dict[str, Any]:
        clauses: list[dict[str, Any]] = [{"restaurant_id": restaurant_id}]
        if min_rating is not None:
            clauses.append({"review_rating": {"$gte": float(min_rating)}})
        if max_rating is not None:
            clauses.append({"review_rating": {"$lte": float(max_rating)}})
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _to_retrieved(
        self,
        docs: list[str],
        metas: list[dict[str, Any]],
        dists: list[float] | None = None,
    ) -> list[RetrievedReview]:
        items: list[RetrievedReview] = []
        seen_review_ids: set[str] = set()
        for idx, (doc, meta) in enumerate(zip(docs, metas)):
            review_id = str(meta.get("review_id", ""))
            if review_id and review_id in seen_review_ids:
                continue
            if review_id:
                seen_review_ids.add(review_id)

            raw_rating = meta.get("review_rating", -1.0)
            rating_val = None if raw_rating is None or float(raw_rating) < 0 else float(raw_rating)
            if dists is not None:
                dist_val = round(float(dists[idx]), 4)
                sim_val = round(max(0.0, 1.0 - float(dists[idx])), 4)
            else:
                dist_val = None
                sim_val = None

            items.append(
                RetrievedReview(
                    review_id=review_id,
                    restaurant_id=str(meta.get("restaurant_id", "")),
                    restaurant_name=str(meta.get("restaurant_name", "")),
                    location=str(meta.get("location", "Unknown")),
                    review_rating=rating_val,
                    review_rating_str=str(meta.get("review_rating_str", "Unrated")),
                    aggregate_rate=str(meta.get("aggregate_rate", "Unrated")),
                    cuisines=str(meta.get("cuisines", "Unknown")),
                    review_text=str(doc),
                    distance=dist_val,
                    similarity_score=sim_val,
                )
            )
        return items

    def retrieve_with_status(
        self,
        query: str,
        restaurant_id: str,
        n_results: int = 5,
        min_rating: float | None = None,
        max_rating: float | None = None,
    ) -> RetrievalResponse:
        """Retrieve top-K reviews for restaurant_id with similarity scores and status."""
        query_vec = [vec.tolist() for vec in self._embedder.get_model().embed([query])][0]
        fetch_k = max(n_results * 2, n_results)

        where_filter = self._build_where(restaurant_id, min_rating=min_rating, max_rating=max_rating)
        results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=fetch_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        # If rating-filtered query returned nothing, retry with restaurant_id only
        if not docs and (min_rating is not None or max_rating is not None):
            base_where = self._build_where(restaurant_id)
            results = self._collection.query(
                query_embeddings=[query_vec],
                n_results=fetch_k,
                where=base_where,
                include=["documents", "metadatas", "distances"],
            )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

        if docs:
            items = self._to_retrieved(docs, metas, dists)[:n_results]
            top_sim = max((r.similarity_score or 0.0) for r in items)
            if top_sim < self.min_similarity_threshold:
                return RetrievalResponse(
                    status="LOW_RELEVANCE",
                    reviews=items,
                    message="Retrieved reviews have low semantic similarity to the question.",
                )
            return RetrievalResponse(status="OK", reviews=items)

        # Fallback: check if any reviews exist in Chroma for this restaurant_id
        fallback = self._collection.get(
            where={"restaurant_id": restaurant_id},
            limit=n_results,
            include=["documents", "metadatas"],
        )
        fb_docs = fallback.get("documents", [])
        fb_metas = fallback.get("metadatas", [])
        if fb_docs:
            items = self._to_retrieved(fb_docs, fb_metas, None)[:n_results]
            return RetrievalResponse(
                status="LOW_RELEVANCE",
                reviews=items,
                message="No exact semantic match; returning available reviews for this restaurant.",
            )

        return RetrievalResponse(
            status="NO_RESULTS",
            reviews=[],
            message="No reviews available in the vector index for this restaurant.",
        )

    def retrieve(
        self,
        query: str,
        restaurant_id: str,
        n_results: int = 5,
        min_rating: float | None = None,
        max_rating: float | None = None,
    ) -> list[RetrievedReview]:
        """Convenience wrapper returning the list of RetrievedReview items."""
        return self.retrieve_with_status(
            query=query,
            restaurant_id=restaurant_id,
            n_results=n_results,
            min_rating=min_rating,
            max_rating=max_rating,
        ).reviews
