"""Domain features. All of them are defined from the cleaned review text and product fields only (no fitting), so they
can be computed before looking at the test set. Learned steps (imputation, scaling, TF-IDF) live in pipeline.py.
"""
import re

import numpy as np
import pandas as pd

from .config import REFERENCE_DATE

# ---- domain lexicons (instrument-review vocabulary; counts are normalized per 100 words) ----
ASPECT_LEXICONS = {
    "sound": ["sound", "sounds", "tone", "tones", "speaker", "speakers", "volume", "loud", "noise", "noisy",
              "audio", "timbre", "pickup", "pickups"],
    "playability": ["key", "keys", "touch", "action", "weighted", "unweighted", "velocity", "keybed", "neck",
                    "fret", "frets", "fretboard", "intonation", "playability", "feel", "feels"],
    "build_quality": ["build", "built", "sturdy", "solid", "plastic", "flimsy", "quality", "finish", "wood",
                      "paint", "scratch", "scratches", "crack", "cracked", "loose", "rattle", "buzz", "buzzing"],
    "value": ["price", "value", "worth", "money", "bargain", "expensive", "affordable", "deal", "budget",
              "overpriced"],
    "delivery": ["shipping", "shipped", "arrived", "delivery", "delivered", "packaging", "packed", "box", "late"],
    "support": ["return", "returned", "refund", "warranty", "replacement", "replaced", "customer service",
                "seller", "support", "contacted"],
}
CUE_LEXICONS = {
    "neg_cue": ["broke", "broken", "defective", "defect", "terrible", "awful", "horrible", "waste", "junk", "poor",
                "disappointed", "disappointing", "disappointment", "stopped working", "doesn't work", "doesnt work",
                "useless", "garbage", "worst", "refund"],
    "pos_cue": ["love", "loved", "great", "excellent", "amazing", "perfect", "awesome", "best", "fantastic",
                "highly recommend", "happy", "beautiful", "wonderful", "impressed", "fun", "easy"],
}
STAR_MENTION_RE = re.compile(r"\b(?:[1-5]|one|two|three|four|five)\s*(?:/\s*5\s*)?stars?\b")


def _lexicon_regex(words):
    alternatives = "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})\b", flags=re.IGNORECASE)


LEXICON_REGEX = {name: _lexicon_regex(words) for name, words in {**ASPECT_LEXICONS, **CUE_LEXICONS}.items()}

NUMERIC_FEATURES = [
    "log_word_count", "title_word_count", "exclaim_rate", "question_rate", "caps_ratio",
    "sound_rate", "playability_rate", "build_quality_rate", "value_rate", "delivery_rate", "support_rate",
    "neg_cue_rate", "pos_cue_rate", "review_age_years", "log_price",
]
BINARY_FEATURES = ["verified", "has_image", "has_price"]
CATEGORICAL_FEATURES = ["instrument_type"]
TEXT_COLUMN = "text_model"                      # review title + cleaned body -> TF-IDF
# Never used as features (Phase 1 leakage decisions):
EXCLUDED_FOR_LEAKAGE = ["helpful_vote", "average_rating", "rating_number", "mentions_star_count"]


def add_domain_features(df):
    """Add the stateless domain features (no information is learned from the data here)."""
    out = df.copy()
    text = out[TEXT_COLUMN].fillna("")
    lowered = text.str.lower()
    n_words = out["word_count"].fillna(0) + out["title_word_count"].fillna(0) + 1       # +1 avoids division by zero

    out["log_word_count"] = np.log1p(out["word_count"].fillna(0))
    out["exclaim_rate"] = text.str.count("!") / n_words
    out["question_rate"] = text.str.count(r"\?") / n_words
    letters = text.str.count(r"[A-Za-z]")
    out["caps_ratio"] = text.str.count(r"[A-Z]") / (letters + 1)
    for name, pattern in LEXICON_REGEX.items():
        out[f"{name}_rate"] = 100 * lowered.str.count(pattern) / n_words                # mentions per 100 words
    reference = pd.Timestamp(REFERENCE_DATE)
    out["review_age_years"] = (reference - out["review_date"]).dt.days / 365.25
    out["log_price"] = np.log1p(out["price"])                                          # NaN when the price is unknown
    out["verified"] = out["verified_purchase"].astype(int)
    out["has_image"] = out["has_image"].astype(int)
    out["has_price"] = out["has_price"].astype(int)
    out["mentions_star_count"] = lowered.str.contains(STAR_MENTION_RE, regex=True).astype(int)   # sensitivity analysis only
    return out


def feature_catalog():
    """Feature list with the logic behind every feature (and the fields that are deliberately excluded)."""
    rows = [
        ("log_word_count", "text length", "log(1 + words of the cleaned review body)",
         "Length separates one-word praise from detailed complaints; Phase 1 found longer reviews give lower ratings (rho = -0.17)."),
        ("title_word_count", "text length", "words in the review headline",
         "The headline is often a short verdict; it is also part of the TF-IDF text."),
        ("exclaim_rate", "style", "'!' per word", "Emphatic style is typical of very positive (and very angry) reviews."),
        ("question_rate", "style", "'?' per word", "Questions often appear in problem reports or doubts."),
        ("caps_ratio", "style", "uppercase letters / letters", "SHOUTING is associated with strong emotion."),
        ("sound_rate", "aspect", "mentions of sound words per 100 words", "Sound quality is the main criterion for keyboards and guitar amps/pickups."),
        ("playability_rate", "aspect", "mentions of keys/touch/action/neck/fret per 100 words", "Key feel and playability are what a pianist judges first."),
        ("build_quality_rate", "aspect", "mentions of build/plastic/finish/crack per 100 words", "Build problems are a frequent reason for low ratings."),
        ("value_rate", "aspect", "mentions of price/value/worth per 100 words", "Value for money links price to satisfaction."),
        ("delivery_rate", "aspect", "mentions of shipping/packaging per 100 words", "Delivery damage is not about the instrument itself and can explain text-rating mismatches."),
        ("support_rate", "aspect", "mentions of return/refund/warranty per 100 words", "Returns and refunds signal a failed purchase."),
        ("neg_cue_rate", "cue words", "negative cue words per 100 words", "Cheap, interpretable sentiment signal built before modeling (broke, defective, refund...)."),
        ("pos_cue_rate", "cue words", "positive cue words per 100 words", "Counterpart of the negative cues (love, perfect, amazing...)."),
        ("review_age_years", "time", "years between the review and 2023-09-08", "Rating habits and product generations change with time (Phase 1: mean rating 4.3 -> 4.0)."),
        ("log_price", "product", "log(1 + price) of the product; missing -> median of the training split", "Price level relates to expectations; imputed with a train-only median plus a flag."),
        ("has_price", "product", "1 if the product has a price", "Missing price is informative (popular products are more likely to have a price)."),
        ("verified", "review", "1 if verified purchase", "Verified buyers rated 4.22 vs 4.10 for unverified in Phase 1."),
        ("has_image", "review", "1 if the review has user images", "Only 7.6% have images; used as a flag, not as an image modality."),
        ("instrument_type", "product", "keyboard_family / electric_guitar (one-hot)", "Keyboards and guitars differ in length and rating distribution."),
        ("TF-IDF (text_model)", "text representation", "unigrams + bigrams of title + cleaned body, fitted on train only",
         "Classic sparse text representation used for clustering and later models."),
    ]
    catalog = pd.DataFrame(rows, columns=["feature", "group", "definition", "why_it_adds_information"])
    catalog["defined_before_test_set"] = "yes (stateless, or fitted on train only)"
    excluded = pd.DataFrame([
        ("helpful_vote", "excluded", "accumulates after posting (future information)"),
        ("average_rating", "excluded", "product-page snapshot that includes the target review"),
        ("rating_number", "excluded", "product-page snapshot that includes the target review"),
        ("mentions_star_count", "sensitivity only", "text that states the star count leaks the label; kept only to mask it in a sensitivity analysis"),
    ], columns=["feature", "group", "definition"])
    excluded["why_it_adds_information"] = "not used as a model feature"
    excluded["defined_before_test_set"] = "n/a"
    return pd.concat([catalog, excluded], ignore_index=True)
