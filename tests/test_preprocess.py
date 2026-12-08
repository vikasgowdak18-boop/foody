"""Phase 1 unit tests for Zomato dataset preprocessing and review extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.preprocess import (
    clean_review_text,
    make_restaurant_id,
    normalize_rate,
    parse_reviews_list,
    process_zomato_dataset,
    validate_dataset,
)


def test_normalize_rate_variants() -> None:
    assert normalize_rate("3.9 /5") == ("3.9/5", 3.9)
    assert normalize_rate("4.2/5") == ("4.2/5", 4.2)
    assert normalize_rate("NEW") == ("NEW", None)
    assert normalize_rate(None) == ("Unrated", None)
    assert normalize_rate("-") == ("Unrated", None)


def test_clean_review_text_and_pii_redaction() -> None:
    raw = "RATED\n  Great dosas! Contact me at user@example.com or 9876543210."
    cleaned = clean_review_text(raw)
    assert not cleaned.startswith("RATED")
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "user@example.com" not in cleaned
    assert "9876543210" not in cleaned


def test_parse_reviews_list_handles_malformed_and_empty() -> None:
    assert parse_reviews_list("[]") == ([], 0, 0)
    revs, errs, removed = parse_reviews_list("[not valid python")
    assert revs == [] and errs == 1 and removed == 0

    revs, errs, removed = parse_reviews_list(
        "[('Rated 4.0', 'RATED\\n  Nice food'), ('Rated 2.0', 'RATED\\n  '), ('bad',)]"
    )
    assert errs == 0
    assert removed == 2
    assert len(revs) == 1
    assert revs[0] == (4.0, "4.0/5", "Nice food")


def test_validate_dataset_missing_columns() -> None:
    df = pd.DataFrame({"name": ["Test"], "rate": ["4.0/5"]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(df)


def test_process_zomato_dataset_deduplicates_and_isolates(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    out_dir = tmp_path / "processed"
    df = pd.DataFrame(
        [
            {
                "url": "http://zomato.com/1",
                "address": "Addr 1",
                "name": "Mane Thindi",
                "online_order": "Yes",
                "book_table": "No",
                "rate": "3.7 /5",
                "votes": 100,
                "phone": "9999999999",
                "location": "Banashankari",
                "rest_type": "Quick Bites",
                "dish_liked": "Dosa",
                "cuisines": "South Indian",
                "approx_cost(for two people)": "200",
                "reviews_list": "[('Rated 4.0', 'RATED\\n  Good dosa')]",
                "menu_item": "[]",
                "listed_in(type)": "Delivery",
                "listed_in(city)": "Banashankari",
            },
            {
                "url": "http://zomato.com/1",
                "address": "Addr 1",
                "name": "Mane Thindi ",
                "online_order": "Yes",
                "book_table": "No",
                "rate": "3.7/5",
                "votes": 120,
                "phone": "9999999999",
                "location": "Banashankari",
                "rest_type": "Quick Bites",
                "dish_liked": "Dosa",
                "cuisines": "South Indian",
                "approx_cost(for two people)": "200",
                "reviews_list": "[('Rated 4.0', 'RATED\\n  Good dosa'), ('Rated 3.0', 'RATED\\n  Slow service')]",
                "menu_item": "[]",
                "listed_in(type)": "Dine-out",
                "listed_in(city)": "Banashankari",
            },
            {
                "url": "http://zomato.com/2",
                "address": "Addr 2",
                "name": "Empty Cafe",
                "online_order": "No",
                "book_table": "No",
                "rate": "NEW",
                "votes": 0,
                "phone": None,
                "location": "BTM",
                "rest_type": "Cafe",
                "dish_liked": None,
                "cuisines": "Cafe",
                "approx_cost(for two people)": "300",
                "reviews_list": "[]",
                "menu_item": "[]",
                "listed_in(type)": "Cafes",
                "listed_in(city)": "BTM",
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    stats = process_zomato_dataset(csv_path, out_dir)
    assert stats["unique_restaurants_count"] == 2
    assert stats["final_extracted_reviews_count"] == 2
    assert stats["duplicate_reviews_removed"] == 1
    assert stats["restaurants_with_zero_reviews"] == 1

    rest_df = pd.read_csv(out_dir / "restaurants.csv")
    rev_df = pd.read_csv(out_dir / "reviews.csv")
    assert "phone" not in rest_df.columns
    assert set(rev_df["restaurant_id"]) == {make_restaurant_id("mane thindi", "banashankari")}
