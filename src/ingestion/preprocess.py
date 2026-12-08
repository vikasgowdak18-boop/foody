"""Phase 1: Load, clean, deduplicate, and extract Zomato restaurant & review data."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

EXPECTED_COLUMNS: tuple[str, ...] = (
    "url",
    "address",
    "name",
    "online_order",
    "book_table",
    "rate",
    "votes",
    "phone",
    "location",
    "rest_type",
    "dish_liked",
    "cuisines",
    "approx_cost(for two people)",
    "reviews_list",
    "menu_item",
    "listed_in(type)",
    "listed_in(city)",
)

_WHITESPACE_RE = re.compile(r"\s+")
_RATED_PREFIX_RE = re.compile(r"^\s*RATED\s*", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")
_RATE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*5")
_REVIEW_RATING_RE = re.compile(r"(\d+(?:\.\d+)?)")


def normalize_text(value: Any) -> str:
    """Collapse internal whitespace and strip outer spaces."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def normalize_key(value: Any) -> str:
    """Return lowercase whitespace-normalized lookup key."""
    return normalize_text(value).lower()


def make_restaurant_id(name_norm: str, location_norm: str) -> str:
    """Generate a deterministic unique ID for a (restaurant_name, location) pair."""
    slug_part = re.sub(r"[^a-z0-9]+", "-", name_norm).strip("-")[:40] or "restaurant"
    digest = hashlib.sha1(f"{name_norm}||{location_norm}".encode("utf-8")).hexdigest()[:10]
    return f"{slug_part}-{digest}"


def normalize_rate(value: Any) -> tuple[str, float | None]:
    """Normalize aggregate rating strings such as '3.9 /5', 'NEW', or NaN."""
    text = normalize_text(value)
    if not text or text in {"-", "nan", "None"}:
        return "Unrated", None
    if text.upper() == "NEW":
        return "NEW", None
    match = _RATE_NUM_RE.search(text)
    if match:
        num = float(match.group(1))
        return f"{num:.1f}/5", num
    return text, None


def normalize_cost(value: Any) -> int | None:
    """Parse 'approx_cost(for two people)' string (e.g., '1,200') into an int."""
    text = normalize_text(value).replace(",", "")
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def redact_pii(text: str) -> str:
    """Mask email addresses and phone-like sequences for privacy compliance."""
    text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = _PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


def clean_review_text(raw_text: Any) -> str:
    """Clean a raw review string by removing the 'RATED' prefix and normalizing text."""
    if raw_text is None:
        return ""
    text = str(raw_text)
    text = _RATED_PREFIX_RE.sub("", text, count=1)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return ""
    return redact_pii(text)


def parse_review_rating(rating_str: Any) -> tuple[float | None, str]:
    """Extract numeric rating and normalized label from strings like 'Rated 3.0'."""
    text = normalize_text(rating_str)
    if not text:
        return None, "Unrated"
    match = _REVIEW_RATING_RE.search(text)
    if match:
        val = float(match.group(1))
        return val, f"{val:.1f}/5"
    return None, "Unrated"


def parse_reviews_list(raw_reviews: Any) -> tuple[list[tuple[float | None, str, str]], int, int]:
    """Safely parse reviews_list into (rating_float, rating_str, cleaned_text) tuples.

    Returns:
        (valid_reviews, parse_errors, empty_or_invalid_removed)
    """
    if raw_reviews is None or (isinstance(raw_reviews, float) and pd.isna(raw_reviews)):
        return [], 0, 0
    raw_str = str(raw_reviews).strip()
    if not raw_str or raw_str == "[]":
        return [], 0, 0

    try:
        parsed = ast.literal_eval(raw_str)
    except (ValueError, SyntaxError):
        return [], 1, 0

    if not isinstance(parsed, list):
        return [], 1, 0

    valid_reviews: list[tuple[float | None, str, str]] = []
    removed = 0
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            removed += 1
            continue
        rating_val, rating_label = parse_review_rating(item[0])
        cleaned_text = clean_review_text(item[1])
        if not cleaned_text:
            removed += 1
            continue
        valid_reviews.append((rating_val, rating_label, cleaned_text))

    return valid_reviews, 0, removed


def validate_dataset(df: pd.DataFrame) -> None:
    """Ensure the loaded DataFrame matches the expected Zomato CSV schema."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty (0 rows).")


def _join_unique(values: list[str], default: str = "Unknown") -> str:
    """Join unique non-empty values preserving order."""
    seen: dict[str, None] = {}
    for val in values:
        cleaned = normalize_text(val)
        if cleaned and cleaned != "Unknown":
            seen.setdefault(cleaned, None)
    return ", ".join(seen.keys()) if seen else default


def process_zomato_dataset(
    input_csv: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Phase 1 cleaning, restaurant consolidation, and review extraction."""
    if not input_csv.exists() or input_csv.stat().st_size == 0:
        raise FileNotFoundError(f"Input dataset not found or empty: {input_csv}")

    logger.info("Loading dataset from %s ...", input_csv)
    df = pd.read_csv(input_csv)
    validate_dataset(df)

    original_row_count = int(len(df))
    exact_duplicate_rows = int(df.duplicated().sum())
    null_counts = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}

    # Drop exact row duplicates if any exist and drop 'phone' for privacy
    if exact_duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["phone"])

    logger.info("Loaded %d rows (%d columns). Consolidating restaurants...", original_row_count, len(df.columns) + 1)

    # Group by normalized (name, location) to preserve branch identity and prevent mixing
    restaurants_map: dict[tuple[str, str], dict[str, Any]] = {}
    reviews_seen_per_rest: dict[tuple[str, str], set[tuple[str, str]]] = {}

    total_raw_review_tuples_parsed = 0
    total_parse_errors = 0
    total_empty_invalid_reviews_removed = 0
    total_duplicate_reviews_removed = 0
    rows_with_empty_reviews_list = 0

    for row in df.itertuples(index=False):
        name_display = normalize_text(row.name)
        if not name_display:
            continue
        location_display = normalize_text(row.location) or "Unknown"
        name_norm = name_display.lower()
        location_norm = location_display.lower()
        rest_key = (name_norm, location_norm)

        agg_rate_str, agg_rate_num = normalize_rate(row.rate)
        row_dict = row._asdict()
        cost_val = normalize_cost(row_dict.get("approx_cost(for two people)"))
        listed_type = normalize_text(row_dict.get("listed_in(type)"))
        listed_city = normalize_text(row_dict.get("listed_in(city)"))
        cuisines = normalize_text(row.cuisines) or "Unknown"
        rest_type = normalize_text(row.rest_type) or "Unknown"
        votes = int(row.votes) if pd.notna(row.votes) else 0
        address = normalize_text(row.address) or "Unknown"
        url = normalize_text(row.url)

        if rest_key not in restaurants_map:
            restaurants_map[rest_key] = {
                "restaurant_id": make_restaurant_id(name_norm, location_norm),
                "name": name_display,
                "name_normalized": name_norm,
                "location": location_display,
                "location_normalized": location_norm,
                "cuisines_list": [cuisines],
                "rest_type_list": [rest_type],
                "aggregate_rate": agg_rate_str,
                "rate_numeric": agg_rate_num,
                "votes": votes,
                "approx_cost_for_two": cost_val,
                "online_order": normalize_text(row.online_order) or "No",
                "book_table": normalize_text(row.book_table) or "No",
                "listed_in_types_list": [listed_type],
                "listed_in_cities_list": [listed_city],
                "address": address,
                "url": url,
                "reviews": [],
            }
            reviews_seen_per_rest[rest_key] = set()
        else:
            rec = restaurants_map[rest_key]
            rec["cuisines_list"].append(cuisines)
            rec["rest_type_list"].append(rest_type)
            rec["listed_in_types_list"].append(listed_type)
            rec["listed_in_cities_list"].append(listed_city)
            rec["votes"] = max(rec["votes"], votes)
            if rec["rate_numeric"] is None and agg_rate_num is not None:
                rec["aggregate_rate"] = agg_rate_str
                rec["rate_numeric"] = agg_rate_num
            if rec["approx_cost_for_two"] is None and cost_val is not None:
                rec["approx_cost_for_two"] = cost_val

        raw_rev = row.reviews_list
        if str(raw_rev).strip() == "[]":
            rows_with_empty_reviews_list += 1

        parsed_revs, parse_err, empty_removed = parse_reviews_list(raw_rev)
        total_parse_errors += parse_err
        total_empty_invalid_reviews_removed += empty_removed
        total_raw_review_tuples_parsed += len(parsed_revs) + empty_removed

        seen_set = reviews_seen_per_rest[rest_key]
        for rating_val, rating_label, cleaned_text in parsed_revs:
            dedup_key = (rating_label, cleaned_text)
            if dedup_key in seen_set:
                total_duplicate_reviews_removed += 1
                continue
            seen_set.add(dedup_key)
            restaurants_map[rest_key]["reviews"].append(
                (rating_val, rating_label, cleaned_text)
            )

    # Build final DataFrames
    restaurant_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    restaurant_index: list[dict[str, Any]] = []

    for rec in restaurants_map.values():
        cuisines_joined = _join_unique(rec["cuisines_list"])
        rest_type_joined = _join_unique(rec["rest_type_list"])
        listed_types_joined = _join_unique(rec["listed_in_types_list"], default="")
        listed_cities_joined = _join_unique(rec["listed_in_cities_list"], default="")
        revs = rec["reviews"]
        review_count = len(revs)
        has_reviews = review_count > 0

        restaurant_rows.append(
            {
                "restaurant_id": rec["restaurant_id"],
                "name": rec["name"],
                "name_normalized": rec["name_normalized"],
                "location": rec["location"],
                "location_normalized": rec["location_normalized"],
                "cuisines": cuisines_joined,
                "rest_type": rest_type_joined,
                "aggregate_rate": rec["aggregate_rate"],
                "rate_numeric": rec["rate_numeric"],
                "votes": rec["votes"],
                "approx_cost_for_two": rec["approx_cost_for_two"],
                "online_order": rec["online_order"],
                "book_table": rec["book_table"],
                "listed_in_types": listed_types_joined,
                "listed_in_cities": listed_cities_joined,
                "address": rec["address"],
                "url": rec["url"],
                "review_count": review_count,
                "has_reviews": has_reviews,
            }
        )

        restaurant_index.append(
            {
                "restaurant_id": rec["restaurant_id"],
                "name": rec["name"],
                "name_normalized": rec["name_normalized"],
                "location": rec["location"],
                "location_normalized": rec["location_normalized"],
                "cuisines": cuisines_joined,
                "aggregate_rate": rec["aggregate_rate"],
                "review_count": review_count,
                "has_reviews": has_reviews,
            }
        )

        for idx, (rating_val, rating_label, cleaned_text) in enumerate(revs):
            review_rows.append(
                {
                    "review_id": f"{rec['restaurant_id']}__rev_{idx}",
                    "restaurant_id": rec["restaurant_id"],
                    "restaurant_name": rec["name"],
                    "restaurant_name_normalized": rec["name_normalized"],
                    "location": rec["location"],
                    "review_rating": rating_val,
                    "review_rating_str": rating_label,
                    "review_text": cleaned_text,
                    "aggregate_rate": rec["aggregate_rate"],
                    "cuisines": cuisines_joined,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    restaurants_df = pd.DataFrame(restaurant_rows)
    reviews_df = pd.DataFrame(review_rows)

    restaurants_csv = output_dir / "restaurants.csv"
    reviews_csv = output_dir / "reviews.csv"
    index_json = output_dir / "restaurant_index.json"
    stats_json = output_dir / "preprocessing_stats.json"

    restaurants_df.to_csv(restaurants_csv, index=False, encoding="utf-8")
    reviews_df.to_csv(reviews_csv, index=False, encoding="utf-8")
    index_json.write_text(json.dumps(restaurant_index, indent=2, ensure_ascii=False), encoding="utf-8")

    restaurants_with_zero_reviews = int((restaurants_df["review_count"] == 0).sum())
    stats = {
        "original_dataset_rows": original_row_count,
        "exact_duplicate_rows_removed": exact_duplicate_rows,
        "multi_row_restaurant_listings_consolidated": original_row_count - len(restaurants_df),
        "unique_restaurants_count": int(len(restaurants_df)),
        "unique_restaurant_names_count": int(restaurants_df["name_normalized"].nunique()),
        "restaurants_with_reviews": int((restaurants_df["review_count"] > 0).sum()),
        "restaurants_with_zero_reviews": restaurants_with_zero_reviews,
        "rows_with_empty_reviews_list": rows_with_empty_reviews_list,
        "total_raw_review_tuples_seen": total_raw_review_tuples_parsed,
        "parse_errors": total_parse_errors,
        "empty_or_invalid_reviews_removed": total_empty_invalid_reviews_removed,
        "duplicate_reviews_removed": total_duplicate_reviews_removed,
        "final_extracted_reviews_count": int(len(reviews_df)),
        "original_null_counts": null_counts,
    }
    stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Saved %d restaurants to %s", len(restaurants_df), restaurants_csv)
    logger.info("Saved %d unique reviews to %s", len(reviews_df), reviews_csv)
    return stats


def main() -> None:
    """CLI entrypoint for Phase 1 preprocessing."""
    root = Path(__file__).resolve().parent.parent.parent
    input_csv = root / "data" / "zomato.csv"
    output_dir = root / "data" / "processed"
    stats = process_zomato_dataset(input_csv=input_csv, output_dir=output_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
