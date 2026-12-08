"""Phase 2 unit tests for ReviewIntel review chunking."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.chunker import build_review_chunks, split_review_text


def test_split_review_text_keeps_short_review_atomic() -> None:
    text = "Great dosas and fast service. Would visit again."
    chunks = split_review_text(text, max_chars=1200, overlap=150)
    assert chunks == [text]


def test_split_review_text_splits_long_review_with_overlap() -> None:
    sentence = "The food was tasty and the ambience was pleasant. "
    long_text = sentence * 40  # ~2000 chars
    chunks = split_review_text(long_text, max_chars=1200, overlap=150)
    assert len(chunks) >= 2
    assert all(len(c) <= 1200 for c in chunks)
    # Verify overlap exists between consecutive chunks
    assert chunks[0][-50:] in chunks[1]


def test_split_review_text_handles_unbroken_string() -> None:
    unbroken = "A" * 2500
    chunks = split_review_text(unbroken, max_chars=1200, overlap=150)
    assert len(chunks) >= 3
    assert all(len(c) <= 1200 for c in chunks)


def test_split_review_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap must be smaller"):
        split_review_text("A" * 1500, max_chars=100, overlap=100)


def test_build_review_chunks_preserves_metadata(tmp_path: Path) -> None:
    reviews_csv = tmp_path / "reviews.csv"
    output_jsonl = tmp_path / "review_chunks.jsonl"
    stats_json = tmp_path / "chunking_stats.json"

    df = pd.DataFrame(
        [
            {
                "review_id": "mane-thindi-1__rev_0",
                "restaurant_id": "mane-thindi-1",
                "restaurant_name": "Mane Thindi",
                "restaurant_name_normalized": "mane thindi",
                "location": "Banashankari",
                "review_rating": 4.0,
                "review_rating_str": "4.0/5",
                "review_text": "Crispy masala dosa and filter coffee.",
                "aggregate_rate": "3.7/5",
                "cuisines": "South Indian",
            },
            {
                "review_id": "jalsa-1__rev_0",
                "restaurant_id": "jalsa-1",
                "restaurant_name": "Jalsa",
                "restaurant_name_normalized": "jalsa",
                "location": "Banashankari",
                "review_rating": None,
                "review_rating_str": "Unrated",
                "review_text": "Nice ambience. " * 120,
                "aggregate_rate": "4.1/5",
                "cuisines": "North Indian",
            },
        ]
    )
    df.to_csv(reviews_csv, index=False)

    stats = build_review_chunks(reviews_csv, output_jsonl, stats_json, max_chars=1200, overlap=150)
    assert stats["total_input_reviews"] == 2
    assert stats["atomic_reviews_count"] == 1
    assert stats["split_outlier_reviews_count"] == 1
    assert stats["total_chunks_created"] >= 3

    records = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines()]
    assert records[0]["restaurant_name"] == "Mane Thindi"
    assert records[0]["restaurant_id"] == "mane-thindi-1"
    assert records[0]["review_rating"] == 4.0
    assert records[1]["review_rating"] is None
    assert records[1]["total_chunks"] >= 2
