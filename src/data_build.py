"""Rebuild the Phase 1 subset from the raw files (items by title rules, reviews by streaming)."""
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import CATEGORY, INTERIM_DIR, RAW_DIR
from .title_rules import guitar_reason, keyboard_reason

ITEM_COLUMNS = ["parent_asin", "title", "instrument_type", "main_category",
                "average_rating", "rating_number", "price", "store"]


def read_meta(raw_dir=RAW_DIR, category=CATEGORY):
    return pd.read_json(Path(raw_dir) / f"meta_{category}.jsonl.gz", lines=True)


def select_items(meta):
    """Apply the frozen title rules. Returns the item table with `instrument_type` and numeric `price`."""
    is_music = meta["main_category"].astype(str).str.strip().str.lower().isin(
        ["musical instruments", "musical instrument"])
    music = meta[is_music].copy()
    keyboard = music["title"].map(keyboard_reason) == "ok"
    guitar = music["title"].map(guitar_reason) == "ok"
    ambiguous = keyboard & guitar                      # matches both rules: dropped from both (as in Phase 1)
    items = pd.concat([
        music[keyboard & ~ambiguous].assign(instrument_type="keyboard_family"),
        music[guitar & ~ambiguous].assign(instrument_type="electric_guitar"),
    ], ignore_index=True)
    items = items[[c for c in ITEM_COLUMNS if c in items.columns]].rename(columns={"title": "product_title"})
    items["price"] = pd.to_numeric(items["price"], errors="coerce")
    return items


def stream_reviews(raw_dir, category, target_asins, progress_every=1_000_000):
    """Read the review file line by line and keep reviews of the target products (memory-safe)."""
    records, lines_read = [], 0
    with gzip.open(Path(raw_dir) / f"{category}.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            lines_read += 1
            if progress_every and lines_read % progress_every == 0:
                print(f"  read {lines_read:,} lines | kept {len(records):,}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue                                 # skip a corrupted line
            if record.get("parent_asin") in target_asins:
                images = record.pop("images", None)      # only the number of user images is used
                record["n_images"] = len(images) if isinstance(images, list) else 0
                record["review_title"] = record.pop("title", None)   # avoid clashing with the product title
                records.append(record)
    return pd.DataFrame(records), lines_read


def load_or_build_subset(raw_dir=RAW_DIR, interim_dir=INTERIM_DIR, category=CATEGORY, use_cache=True):
    """Return (reviews_raw, items, info). Reviews are cached in data/interim keyed by the set of target products."""
    items = select_items(read_meta(raw_dir, category))
    asins = sorted(items["parent_asin"])
    key = hashlib.md5("\n".join(asins).encode("utf-8")).hexdigest()
    interim_dir = Path(interim_dir)
    cache_data, cache_info = interim_dir / "reviews_raw_subset.parquet", interim_dir / "reviews_raw_subset.json"

    reviews, lines_read, source = None, None, "raw file"
    if use_cache and cache_data.exists() and cache_info.exists():
        meta_info = json.loads(cache_info.read_text(encoding="utf-8"))
        if meta_info.get("products_hash") == key:
            reviews, lines_read, source = pd.read_parquet(cache_data), meta_info.get("lines_read"), "cache"
    if reviews is None:
        reviews, lines_read = stream_reviews(raw_dir, category, set(asins))
        if use_cache:
            interim_dir.mkdir(parents=True, exist_ok=True)
            reviews.to_parquet(cache_data, index=False)
            cache_info.write_text(json.dumps({"products_hash": key, "lines_read": lines_read}), encoding="utf-8")

    counts = items["instrument_type"].value_counts()
    info = {
        "keyboard_items": int(counts.get("keyboard_family", 0)),
        "guitar_items": int(counts.get("electric_guitar", 0)),
        "products": int(len(items)),
        "reviews_raw": int(len(reviews)),
        "lines_read": lines_read,
        "source": source,
    }
    reviews["instrument_type"] = reviews["parent_asin"].map(items.set_index("parent_asin")["instrument_type"])
    return reviews, items, info
