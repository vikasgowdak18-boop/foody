"""Phase 2: Create retrieval-ready review chunks from processed Zomato reviews."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 1200
DEFAULT_OVERLAP = 150


def split_review_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Split a single review into chunks, keeping reviews <= max_chars intact.

    Prefers sentence/word boundaries when splitting outlier reviews and falls
    back to hard character slicing if a token exceeds max_chars.
    """
    cleaned = str(text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            window = cleaned[start:end]
            split_pos = max(
                window.rfind(". "),
                window.rfind("! "),
                window.rfind("? "),
                window.rfind(" "),
            )
            if split_pos > max_chars // 3:
                end = start + split_pos + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


def build_review_chunks(
    reviews_csv: Path,
    output_jsonl: Path,
    stats_json: Path | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> dict[str, Any]:
    """Read processed reviews.csv and write review_chunks.jsonl."""
    if not reviews_csv.exists() or reviews_csv.stat().st_size == 0:
        raise FileNotFoundError(f"Processed reviews file not found or empty: {reviews_csv}")

    logger.info("Loading processed reviews from %s ...", reviews_csv)
    df = pd.read_csv(reviews_csv)

    required = {
        "review_id",
        "restaurant_id",
        "restaurant_name",
        "restaurant_name_normalized",
        "location",
        "review_rating",
        "review_rating_str",
        "review_text",
        "aggregate_rate",
        "cuisines",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"reviews.csv is missing required columns: {sorted(missing)}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total_reviews = int(len(df))
    atomic_reviews = 0
    split_reviews = 0
    skipped_empty = 0
    total_chunks = 0

    with output_jsonl.open("w", encoding="utf-8") as fout:
        for row in df.itertuples(index=False):
            raw_text = "" if pd.isna(row.review_text) else str(row.review_text)
            pieces = split_review_text(raw_text, max_chars=max_chars, overlap=overlap)
            if not pieces:
                skipped_empty += 1
                continue

            if len(pieces) == 1:
                atomic_reviews += 1
            else:
                split_reviews += 1

            rating_val = None if pd.isna(row.review_rating) else float(row.review_rating)
            piece_count = len(pieces)

            for idx, piece in enumerate(pieces):
                record = {
                    "chunk_id": f"{row.review_id}__chunk_{idx}",
                    "review_id": str(row.review_id),
                    "chunk_index": idx,
                    "total_chunks": piece_count,
                    "restaurant_id": str(row.restaurant_id),
                    "restaurant_name": str(row.restaurant_name),
                    "restaurant_name_normalized": str(row.restaurant_name_normalized),
                    "location": str(row.location),
                    "review_rating": rating_val,
                    "review_rating_str": str(row.review_rating_str),
                    "aggregate_rate": str(row.aggregate_rate),
                    "cuisines": str(row.cuisines),
                    "chunk_text": piece,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

    stats = {
        "total_input_reviews": total_reviews,
        "atomic_reviews_count": atomic_reviews,
        "split_outlier_reviews_count": split_reviews,
        "skipped_empty_reviews": skipped_empty,
        "total_chunks_created": total_chunks,
        "max_chars": max_chars,
        "overlap": overlap,
    }
    if stats_json is not None:
        stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Created %d chunks from %d reviews -> %s", total_chunks, total_reviews, output_jsonl)
    return stats


def main() -> None:
    """CLI entrypoint for Phase 2 chunking."""
    root = Path(__file__).resolve().parent.parent.parent
    reviews_csv = root / "data" / "processed" / "reviews.csv"
    output_jsonl = root / "data" / "processed" / "review_chunks.jsonl"
    stats_json = root / "data" / "processed" / "chunking_stats.json"
    stats = build_review_chunks(
        reviews_csv=reviews_csv,
        output_jsonl=output_jsonl,
        stats_json=stats_json,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
