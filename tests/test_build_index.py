"""Phase 3 unit tests for FastEmbed + ChromaDB indexing and retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingestion.build_index import build_chroma_index, query_chroma


def test_build_and_query_chroma_index(tmp_path: Path) -> None:
    chunks_jsonl = tmp_path / "review_chunks.jsonl"
    chroma_dir = tmp_path / "Chroma"
    stats_json = tmp_path / "index_stats.json"

    sample_chunks = [
        {
            "chunk_id": "rest-a__rev_0__chunk_0",
            "review_id": "rest-a__rev_0",
            "chunk_index": 0,
            "total_chunks": 1,
            "restaurant_id": "rest-a",
            "restaurant_name": "Family Garden",
            "restaurant_name_normalized": "family garden",
            "location": "Jayanagar",
            "review_rating": 5.0,
            "review_rating_str": "5.0/5",
            "aggregate_rate": "4.5/5",
            "cuisines": "North Indian",
            "chunk_text": "Warm family-friendly ambience with spacious seating and polite staff.",
        },
        {
            "chunk_id": "rest-b__rev_0__chunk_0",
            "review_id": "rest-b__rev_0",
            "chunk_index": 0,
            "total_chunks": 1,
            "restaurant_id": "rest-b",
            "restaurant_name": "Mane Thindi",
            "restaurant_name_normalized": "mane thindi",
            "location": "Banashankari",
            "review_rating": 2.0,
            "review_rating_str": "2.0/5",
            "aggregate_rate": "3.7/5",
            "cuisines": "South Indian",
            "chunk_text": "Dosas are tasty but waiting time is very slow during weekends.",
        },
    ]
    chunks_jsonl.write_text(
        "\n".join(json.dumps(c) for c in sample_chunks) + "\n",
        encoding="utf-8",
    )

    stats = build_chroma_index(
        chunks_jsonl=chunks_jsonl,
        chroma_dir=chroma_dir,
        stats_json=stats_json,
        batch_size=2,
    )
    assert stats["collection_count"] == 2
    assert stats_json.exists()

    # Global semantic query
    matches = query_chroma(
        "Find restaurants with good family-friendly ambience.",
        chroma_dir=chroma_dir,
        n_results=2,
    )
    assert matches[0]["restaurant_name"] == "Family Garden"

    # Restaurant-isolated metadata-filtered query
    isolated = query_chroma(
        "Any complaints?",
        chroma_dir=chroma_dir,
        n_results=2,
        where={"restaurant_name_normalized": "mane thindi"},
    )
    assert len(isolated) == 1
    assert isolated[0]["restaurant_name"] == "Mane Thindi"
    assert isolated[0]["review_rating_str"] == "2.0/5"
