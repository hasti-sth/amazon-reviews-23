"""Leakage-safe split: all reviews of a product stay in the same split (Phase 1 decision)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import N_SPLIT_FOLDS, SEED, TEST_FOLD, VAL_FOLD


def make_product_splits(reviews, n_folds=N_SPLIT_FOLDS, seed=SEED):
    """Product -> 'train' / 'val' / 'test', stratified on the star rating (StratifiedGroupKFold, fixed seed)."""
    folds = np.full(len(reviews), -1)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, index) in enumerate(splitter.split(reviews, reviews["rating"].astype(int), groups=reviews["parent_asin"])):
        folds[index] = fold
    names = {TEST_FOLD: "test", VAL_FOLD: "val"}
    split = pd.Series(folds, index=reviews.index).map(lambda fold: names.get(fold, "train"))
    product_split = pd.DataFrame({"parent_asin": reviews["parent_asin"].to_numpy(), "split": split.to_numpy()})
    product_split = product_split.drop_duplicates().reset_index(drop=True)
    assert product_split["parent_asin"].is_unique, "a product ended up in two splits"
    return product_split


def attach_split(reviews, product_split):
    return reviews.merge(product_split, on="parent_asin", how="left", validate="many_to_one")


def split_summary(reviews):
    """Products, reviews, shares and rating distribution per split."""
    rows = []
    for name in ["train", "val", "test"]:
        part = reviews[reviews["split"] == name]
        rows.append({
            "split": name,
            "products": part["parent_asin"].nunique(),
            "reviews": len(part),
            "reviews_share_pct": round(100 * len(part) / len(reviews), 1),
            "mean_rating": round(part["rating"].mean(), 3),
            "five_star_pct": round(100 * (part["rating"] == 5).mean(), 1),
            "one_star_pct": round(100 * (part["rating"] == 1).mean(), 1),
            "electric_guitar_pct": round(100 * (part["instrument_type"] == "electric_guitar").mean(), 1),
            "largest_product_share_pct": round(100 * part["parent_asin"].value_counts(normalize=True).iloc[0], 2),
        })
    return pd.DataFrame(rows)
