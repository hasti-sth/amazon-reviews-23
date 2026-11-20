"""Re-runnable preprocessing pipeline: everything learned from data (vocabulary, medians, scaling) is fitted on the
training split only and then applied to validation and test.
"""
import re

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TEXT_COLUMN

# Negations carry sentiment ("not good"), so they are kept in the vocabulary.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - {"not", "no", "nor", "never", "cannot", "without", "against"})


def build_text_vectorizer(max_features=50_000, min_df=5):
    return TfidfVectorizer(lowercase=True, stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=min_df, max_df=0.5,
                           max_features=max_features, sublinear_tf=True, dtype=np.float32)


def build_feature_pipeline(max_features=50_000, min_df=5):
    """TF-IDF + scaled numeric features + flags + one-hot instrument type (a single fit/transform object)."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),       # only log_price has missing values (train median)
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("text", build_text_vectorizer(max_features, min_df), TEXT_COLUMN),
        ("numeric", numeric, NUMERIC_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ], sparse_threshold=1.0)


def tokens_of(text):
    return re.findall(r"(?u)\b\w\w+\b", str(text).lower())


def vocabulary_leak_check(vectorizer, train_texts, other_texts):
    """Words that appear only in validation/test must NOT be in the fitted vocabulary. Returns the number of leaked terms."""
    train_tokens = set(token for text in train_texts for token in tokens_of(text))
    other_tokens = set(token for text in other_texts for token in tokens_of(text))
    only_other = other_tokens - train_tokens
    vocabulary = set(vectorizer.vocabulary_)
    return len(only_other & vocabulary), len(only_other)
