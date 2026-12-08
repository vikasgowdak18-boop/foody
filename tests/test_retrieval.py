"""Phase 4 unit tests for restaurant resolution and isolated ChromaDB retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.build_index import build_chroma_index
from src.rag.resolver import RestaurantResolver
from src.rag.retriever import ReviewRetriever


def _create_sample_index(tmp_path: Path) -> Path:
    index_path = tmp_path / "restaurant_index.json"
    records = [
        {
            "restaurant_id": "mane-thindi-1",
            "name": "Mane Thindi",
            "name_normalized": "mane thindi",
            "location": "Banashankari",
            "location_normalized": "banashankari",
            "cuisines": "South Indian",
            "aggregate_rate": "3.7/5",
            "review_count": 2,
            "has_reviews": True,
        },
        {
            "restaurant_id": "jalsa-ban",
            "name": "Jalsa",
            "name_normalized": "jalsa",
            "location": "Banashankari",
            "location_normalized": "banashankari",
            "cuisines": "North Indian",
            "aggregate_rate": "4.1/5",
            "review_count": 1,
            "has_reviews": True,
        },
        {
            "restaurant_id": "jalsa-mar",
            "name": "Jalsa",
            "name_normalized": "jalsa",
            "location": "Marathahalli",
            "location_normalized": "marathahalli",
            "cuisines": "North Indian",
            "aggregate_rate": "4.2/5",
            "review_count": 1,
            "has_reviews": True,
        },
        {
            "restaurant_id": "empty-cafe-1",
            "name": "Empty Cafe",
            "name_normalized": "empty cafe",
            "location": "BTM",
            "location_normalized": "btm",
            "cuisines": "Cafe",
            "aggregate_rate": "NEW",
            "review_count": 0,
            "has_reviews": False,
        },
    ]
    index_path.write_text(json.dumps(records), encoding="utf-8")
    return index_path


def test_resolver_exact_fuzzy_and_query_extraction(tmp_path: Path) -> None:
    resolver = RestaurantResolver(_create_sample_index(tmp_path))

    exact = resolver.resolve("  Mane   Thindi ")
    assert exact.status == "FOUND"
    assert exact.restaurant is not None
    assert exact.restaurant["restaurant_id"] == "mane-thindi-1"

    fuzzy = resolver.resolve("Mane Thndi")
    assert fuzzy.status == "FOUND"
    assert fuzzy.matched_via == "fuzzy"

    embedded = resolver.resolve("What are customers complaining about at Mane Thindi?")
    assert embedded.status == "FOUND"
    assert embedded.matched_via == "query_substring"


def test_resolver_ambiguous_missing_and_no_reviews(tmp_path: Path) -> None:
    resolver = RestaurantResolver(_create_sample_index(tmp_path))

    amb = resolver.resolve("Jalsa")
    assert amb.status == "AMBIGUOUS"
    assert len(amb.candidates) == 2

    disamb = resolver.resolve("Jalsa", location="Marathahalli")
    assert disamb.status == "FOUND"
    assert disamb.restaurant is not None
    assert disamb.restaurant["restaurant_id"] == "jalsa-mar"

    missing = resolver.resolve("Nonexistent Bistro")
    assert missing.status == "NOT_FOUND"

    no_rev = resolver.resolve("Empty Cafe")
    assert no_rev.status == "NO_REVIEWS"
    assert no_rev.message == "No reviews available."


def test_retriever_strict_restaurant_isolation(tmp_path: Path) -> None:
    chunks_jsonl = tmp_path / "chunks.jsonl"
    chroma_dir = tmp_path / "Chroma"
    chunks = [
        {
            "chunk_id": "mane-thindi-1__rev_0__chunk_0",
            "review_id": "mane-thindi-1__rev_0",
            "chunk_index": 0,
            "total_chunks": 1,
            "restaurant_id": "mane-thindi-1",
            "restaurant_name": "Mane Thindi",
            "restaurant_name_normalized": "mane thindi",
            "location": "Banashankari",
            "review_rating": 2.0,
            "review_rating_str": "2.0/5",
            "aggregate_rate": "3.7/5",
            "cuisines": "South Indian",
            "chunk_text": "Service was slow and hygiene could be improved.",
        },
        {
            "chunk_id": "jalsa-ban__rev_0__chunk_0",
            "review_id": "jalsa-ban__rev_0",
            "chunk_index": 0,
            "total_chunks": 1,
            "restaurant_id": "jalsa-ban",
            "restaurant_name": "Jalsa",
            "restaurant_name_normalized": "jalsa",
            "location": "Banashankari",
            "review_rating": 5.0,
            "review_rating_str": "5.0/5",
            "aggregate_rate": "4.1/5",
            "cuisines": "North Indian",
            "chunk_text": "Service was slow on Sunday, though buffet was great.",
        },
    ]
    chunks_jsonl.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")
    build_chroma_index(chunks_jsonl, chroma_dir, batch_size=2)

    retriever = ReviewRetriever(chroma_dir)
    results = retriever.retrieve("slow service", restaurant_id="mane-thindi-1", n_results=5)
    assert len(results) == 1
    assert results[0].restaurant_id == "mane-thindi-1"
    assert results[0].restaurant_name == "Mane Thindi"
    assert results[0].similarity_score is not None and 0.0 <= results[0].similarity_score <= 1.0


def test_retriever_rating_filter_and_empty_results(tmp_path: Path) -> None:
    chunks_jsonl = tmp_path / "chunks.jsonl"
    chroma_dir = tmp_path / "Chroma"
    chunks = [
        {
            "chunk_id": "cafe-x__rev_0__chunk_0",
            "review_id": "cafe-x__rev_0",
            "chunk_index": 0,
            "total_chunks": 2,
            "restaurant_id": "cafe-x",
            "restaurant_name": "Cafe X",
            "restaurant_name_normalized": "cafe x",
            "location": "BTM",
            "review_rating": 5.0,
            "review_rating_str": "5.0/5",
            "aggregate_rate": "4.0/5",
            "cuisines": "Cafe",
            "chunk_text": "Amazing filter coffee and warm staff.",
        },
        {
            "chunk_id": "cafe-x__rev_0__chunk_1",
            "review_id": "cafe-x__rev_0",
            "chunk_index": 1,
            "total_chunks": 2,
            "restaurant_id": "cafe-x",
            "restaurant_name": "Cafe X",
            "restaurant_name_normalized": "cafe x",
            "location": "BTM",
            "review_rating": 5.0,
            "review_rating_str": "5.0/5",
            "aggregate_rate": "4.0/5",
            "cuisines": "Cafe",
            "chunk_text": "Also loved the coffee aroma and quick service.",
        },
        {
            "chunk_id": "cafe-x__rev_1__chunk_0",
            "review_id": "cafe-x__rev_1",
            "chunk_index": 0,
            "total_chunks": 1,
            "restaurant_id": "cafe-x",
            "restaurant_name": "Cafe X",
            "restaurant_name_normalized": "cafe x",
            "location": "BTM",
            "review_rating": 1.5,
            "review_rating_str": "1.5/5",
            "aggregate_rate": "4.0/5",
            "cuisines": "Cafe",
            "chunk_text": "Dirty tables and rude waiter.",
        },
    ]
    chunks_jsonl.write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")
    build_chroma_index(chunks_jsonl, chroma_dir, batch_size=3)

    retriever = ReviewRetriever(chroma_dir)

    # Deduplicates same review_id across chunks
    praise = retriever.retrieve_with_status(
        "coffee", restaurant_id="cafe-x", n_results=5, min_rating=4.0
    )
    assert len(praise.reviews) == 1
    assert praise.reviews[0].review_rating == 5.0

    # Low rating filter
    complaints = retriever.retrieve_with_status(
        "hygiene", restaurant_id="cafe-x", n_results=5, max_rating=2.5
    )
    assert len(complaints.reviews) == 1
    assert complaints.reviews[0].review_rating == 1.5

    # Missing restaurant in Chroma -> NO_RESULTS
    empty = retriever.retrieve_with_status("food", restaurant_id="unknown-id", n_results=5)
    assert empty.status == "NO_RESULTS"
    assert empty.reviews == []
