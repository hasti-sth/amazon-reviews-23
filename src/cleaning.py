"""Cleaning and derived columns (the reproducible version of the Phase 1 'EDA working copy').

Raw files are never modified. Each step is logged, so the number of rows after every step can be reported.
"""
import html
import re

import numpy as np
import pandas as pd

VIDEO_TOKEN_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")      # video placeholder in the review text, not user words
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]{0,30}>")          # e.g. <br />
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"\s+")


def clean_text(text):
    """Remove video placeholders and HTML tags, decode HTML entities, drop control characters, normalize spaces."""
    if not isinstance(text, str):
        return ""
    cleaned = VIDEO_TOKEN_RE.sub(" ", text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)                  # &amp; &#34; ...
    cleaned = HTML_TAG_RE.sub(" ", cleaned)           # tags that were escaped (&lt;br&gt;)
    cleaned = CONTROL_RE.sub(" ", cleaned)
    return SPACE_RE.sub(" ", cleaned).strip()


def drop_exact_duplicates(df):
    """Same user, same product, same text: keep the first (rule decided in Phase 1)."""
    return df.drop_duplicates(subset=["user_id", "parent_asin", "text"], keep="first")


def add_basic_columns(reviews, items):
    """Derived columns used by features and analysis (the raw columns are kept unchanged)."""
    out = reviews.copy()
    out["review_date"] = pd.to_datetime(out["timestamp"], unit="ms")
    out["year"] = out["review_date"].dt.year
    out["text_clean"] = out["text"].map(clean_text)
    out["review_title_clean"] = out["review_title"].map(clean_text)
    out["text_model"] = (out["review_title_clean"] + " " + out["text_clean"]).str.strip()   # title + body
    out["word_count"] = out["text_clean"].str.split().str.len()
    out["title_word_count"] = out["review_title_clean"].str.split().str.len()
    out["char_count"] = out["text_clean"].str.len()
    out["verified_purchase"] = out["verified_purchase"].fillna(False).astype(bool)
    out["has_text"] = out["word_count"] > 0
    out["has_image"] = out["n_images"] > 0
    item_info = items.set_index("parent_asin")
    out["price"] = out["parent_asin"].map(item_info["price"])
    out["has_price"] = out["price"].notna()
    out["product_title"] = out["parent_asin"].map(item_info["product_title"])
    return out


def clean_reviews(reviews_raw, items):
    """Raw subset -> cleaned reviews + items of the remaining products + step log."""
    log = [("raw subset", len(reviews_raw))]
    reviews = reviews_raw.dropna(subset=["rating", "user_id", "parent_asin"])
    log.append(("exclude missing rating / user / product", len(reviews)))
    reviews = reviews[reviews["rating"].between(1, 5)]
    log.append(("exclude rating outside 1-5", len(reviews)))
    reviews = drop_exact_duplicates(reviews).reset_index(drop=True)
    log.append(("exclude exact duplicates", len(reviews)))
    assert not reviews.duplicated(subset=["user_id", "parent_asin", "text"]).any()
    reviews = add_basic_columns(reviews, items)
    reviews.insert(0, "review_id", np.arange(len(reviews)))      # stable row id used to store cluster assignments
    items_clean = items[items["parent_asin"].isin(reviews["parent_asin"])].reset_index(drop=True)
    log.append(("products with at least one review", len(items_clean)))
    return reviews, items_clean, pd.DataFrame(log, columns=["step", "remaining"])
