"""Phase 3 helpers: feature views, model builders, leakage-safe CV, metrics and product-level bootstrap.

Design rules (see PROJECT_CARD.md):
* every learned step (TF-IDF vocabulary, imputer, scaler, text stacking feature) is fitted on the training part of a fold only;
* all folds and all bootstrap resamples are made over PRODUCTS (parent_asin), never over single reviews;
* the test split is touched only by the final evaluation cells of the notebook.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import (average_precision_score, mean_absolute_error, mean_squared_error, precision_recall_fscore_support,
                             r2_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.class_weight import compute_sample_weight

from src import config as cfg
from src.pipeline import build_feature_pipeline

CLASS_NAMES = ["negative (1-2)", "neutral (3)", "positive (4-5)"]
SEED = cfg.SEED


# --------------------------------------------------------------------------------------------- targets
def to_class(rating):
    """3-class target: 0 = negative (1-2 stars), 1 = neutral (3), 2 = positive (4-5)."""
    rating = np.asarray(rating, dtype=float)
    return np.where(rating <= 2, 0, np.where(rating == 3, 1, 2)).astype(int)


def to_dense(X):
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


# --------------------------------------------------------------------------------------------- feature views
def make_view(view):
    """Re-use the Phase 2 ColumnTransformer and keep only one modality.

    view = 'text'        -> TF-IDF of the review text only
    view = 'structured'  -> numeric + binary + instrument type only (no text)
    view = 'fusion'      -> both (early fusion: one wide sparse matrix)
    """
    pipe = clone(build_feature_pipeline())
    spec = list(pipe.transformers)
    if view == "text":
        keep = [t for t in spec if t[0] == "text"]
    elif view == "structured":
        keep = [t for t in spec if t[0] != "text"]
    elif view == "fusion":
        keep = spec
    else:
        raise ValueError(view)
    return pipe.set_params(transformers=keep)


# --------------------------------------------------------------------------------------------- model builders
def _hgb(task, params):
    common = dict(learning_rate=params.get("learning_rate", 0.1), max_leaf_nodes=params.get("max_leaf_nodes", 31),
                  l2_regularization=params.get("l2_regularization", 1.0), max_iter=params.get("max_iter", 400),
                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=SEED)
    if task == "reg":
        return HistGradientBoostingRegressor(loss=params.get("loss", "absolute_error"), **common)
    return HistGradientBoostingClassifier(**common)


def build_model(task, family, view, params=None, memory=None):
    """task: 'reg' | 'clf'; family: 'linear' (Ridge / logistic regression) | 'hgb' (gradient boosted trees)."""
    params = dict(params or {})
    steps = [("prep", make_view(view))]
    if family == "linear":
        if task == "reg":
            est = Ridge(alpha=params.get("alpha", 1.0))
        else:
            # logistic regression fitted by SGD: lbfgs does not converge in reasonable time on 50k TF-IDF + structured columns
            est = SGDClassifier(loss="log_loss", penalty="l2", alpha=params.get("alpha", 3e-5), class_weight="balanced",
                                max_iter=params.get("max_iter", 50), tol=1e-3, n_iter_no_change=3, random_state=SEED)
    elif family == "hgb":
        if view == "text" or view == "fusion":
            raise ValueError("HGB is used on structured features (and on the stacked text score), not on 50k sparse columns")
        steps.append(("dense", FunctionTransformer(to_dense, accept_sparse=True)))
        est = _hgb(task, params)
    else:
        raise ValueError(family)
    steps.append(("model", est))
    return Pipeline(steps, memory=memory)


def fit_model(model, X, y, task, family):
    if task == "clf" and family == "hgb":
        model.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(X, y)
    return model


def predict_model(model, X, task):
    """Regression: stars clipped to [1, 5]. Classification: class probabilities (n, 3)."""
    if task == "reg":
        return np.clip(model.predict(X), 1.0, 5.0)
    return model.predict_proba(X)


class StackedHGB:
    """Late fusion: gradient boosting on structured features + out-of-fold score(s) of a text-only linear model."""

    def __init__(self, task, params=None):
        self.task, self.params = task, dict(params or {})
        self.text_model = None          # text-only model fitted on all fitting rows (set by the notebook for later use)

    def fit(self, df, y, extra):
        self.prep = make_view("structured")
        X = np.hstack([to_dense(self.prep.fit_transform(df)), extra])
        self.est = _hgb(self.task, self.params)
        if self.task == "clf":
            self.est.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            self.est.fit(X, y)
        return self

    def predict(self, df, extra):
        X = np.hstack([to_dense(self.prep.transform(df)), extra])
        return np.clip(self.est.predict(X), 1.0, 5.0) if self.task == "reg" else self.est.predict_proba(X)

    def predict_from_text(self, df):
        """End-to-end prediction for new reviews (uses the stored text-only model to create the stacked column)."""
        extra = predict_model(self.text_model, df, self.task).reshape(len(df), -1)
        return self.predict(df, extra)


# --------------------------------------------------------------------------------------------- folds and search
def make_folds(y, groups, n_splits, task):
    """Product-level, rating-stratified folds. Returns an array with the fold number of every row."""
    strat = np.asarray(y).astype(int) if task == "reg" else np.asarray(y)
    folds = np.full(len(strat), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(splitter.split(np.zeros(len(strat)), strat, groups)):
        folds[va] = k
    return folds


def primary_score(task, y, pred):
    """MAE (lower is better) for regression, macro-F1 (higher is better) for classification."""
    if task == "reg":
        return mean_absolute_error(y, pred)
    return precision_recall_fscore_support(y, pred.argmax(1), labels=[0, 1, 2], zero_division=0)[2].mean()


def cv_oof(fit_predict, folds, task, y):
    """fit_predict(train_idx, val_idx) -> predictions for val_idx. Returns OOF predictions and per-fold primary scores."""
    n_folds = folds.max() + 1
    oof = None
    scores = []
    for k in range(n_folds):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        pred = fit_predict(tr, va)
        if oof is None:
            oof = np.zeros((len(folds),) + pred.shape[1:])
        oof[va] = pred
        scores.append(primary_score(task, y[va], pred))
    return oof, np.array(scores)


def cv_search(make_fp, grid, folds, task, y):
    """Grid search with product-level CV on the training split. make_fp(params) -> fit_predict closure."""
    rows, oofs = [], {}
    for i, params in enumerate(grid):
        oof, scores = cv_oof(make_fp(params), folds, task, y)
        rows.append({"config": i, "params": params, "cv_mean": scores.mean(), "cv_std": scores.std(ddof=1) if len(scores) > 1 else 0.0,
                     "fold_scores": np.round(scores, 4).tolist()})
        oofs[i] = oof
    table = pd.DataFrame(rows)
    best = table["cv_mean"].idxmin() if task == "reg" else table["cv_mean"].idxmax()
    return table, int(best), oofs[int(best)]


def text_stack_features(task, df_fit, y_fit, groups_fit, others, params, n_splits, memory=None, return_model=False):
    """Out-of-fold text score for the fitting rows + scores of a text model refitted on all fitting rows for `others`.

    Regression -> 1 column (predicted stars), classification -> 3 columns (class probabilities).
    """
    folds = make_folds(y_fit, groups_fit, n_splits, task)
    oof = None
    for k in range(folds.max() + 1):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        m = fit_model(build_model(task, "linear", "text", params, memory), df_fit.iloc[tr], y_fit[tr], task, "linear")
        p = predict_model(m, df_fit.iloc[va], task)
        p = p.reshape(len(va), -1)
        if oof is None:
            oof = np.zeros((len(df_fit), p.shape[1]))
        oof[va] = p
    full = fit_model(build_model(task, "linear", "text", params, memory), df_fit, y_fit, task, "linear")
    outs = [predict_model(full, d, task).reshape(len(d), -1) for d in others]
    return (oof, outs, full) if return_model else (oof, outs)


def calibrate_text_score(task, oof_score, y, eval_score):
    """Control for the loss function: the late-fusion trees WITHOUT structured features.

    A tree model with the same loss as late fusion (absolute error for ratings, balanced weights for classes) is fitted on the
    out-of-fold text score alone. If it matches late fusion, the gain of late fusion comes from the loss / calibration, not from
    the structured features.
    """
    if task == "reg":
        model = HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=15, learning_rate=0.1, monotonic_cst=[1],
                                              early_stopping=True, random_state=SEED).fit(oof_score, y)
        return np.clip(model.predict(eval_score), 1.0, 5.0)
    model = HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=0.1, early_stopping=True, random_state=SEED)
    model.fit(oof_score, y, sample_weight=compute_sample_weight("balanced", y))
    return model.predict_proba(eval_score)


# --------------------------------------------------------------------------------------------- metrics
def reg_metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": r2_score(y, pred)}


def cls_metrics(y, proba, per_class=True):
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    out = {"accuracy": float((pred == y).mean()), "macro_F1": f.mean(), "macro_precision": p.mean(), "macro_recall": r.mean()}
    try:
        out["ROC_AUC_macro_ovr"] = roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        out["ROC_AUC_macro_ovr"] = np.nan
    try:
        out["PR_AUC_negative"] = average_precision_score(y == 0, proba[:, 0])
    except ValueError:
        out["PR_AUC_negative"] = np.nan
    if per_class:
        for i, name in enumerate(["neg", "neu", "pos"]):
            out[f"P_{name}"], out[f"R_{name}"], out[f"F1_{name}"] = p[i], r[i], f[i]
    return out


# --------------------------------------------------------------------------------------------- product-level bootstrap
def bootstrap_products(groups, fn, n_boot=500, seed=SEED, mask=None):
    """Resample whole products (not reviews). fn(row_index_array) -> dict of numbers. Returns a DataFrame (one row per resample)."""
    groups = np.asarray(groups)
    base = np.arange(len(groups)) if mask is None else np.flatnonzero(mask)
    codes, uniq = pd.factorize(groups[base])
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    rows = [base[order[bounds[g]:bounds[g + 1]]] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(fn(np.concatenate([rows[g] for g in pick])))
    return pd.DataFrame(out)


def ci_table(point: dict, boot: pd.DataFrame, level=0.95):
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return pd.DataFrame({"point": pd.Series(point), "ci_low": boot.quantile(lo / 100), "ci_high": boot.quantile(hi / 100)})


def reg_boot_fn(y, preds):
    """preds: dict name -> prediction array. Returns fn(idx) with MAE / RMSE of every model on the resample."""
    def fn(idx):
        out = {}
        for name, p in preds.items():
            e = y[idx] - p[idx]
            out[f"{name}|MAE"] = np.abs(e).mean()
            out[f"{name}|RMSE"] = np.sqrt((e ** 2).mean())
        return out
    return fn


def clf_boot_fn(y, probas):
    def fn(idx):
        out = {}
        for name, pr in probas.items():
            m = cls_metrics(y[idx], pr[idx], per_class=False)
            for key in ("macro_F1", "ROC_AUC_macro_ovr", "PR_AUC_negative"):
                out[f"{name}|{key}"] = m[key]
        return out
    return fn


def delta_ci(boot, a, b, metric, level=0.95):
    """Paired difference a - b of a metric across resamples: (mean, low, high, share of resamples with a better than b)."""
    d = boot[f"{a}|{metric}"] - boot[f"{b}|{metric}"]
    lo, hi = (1 - level) / 2, (1 + level) / 2
    better = (d < 0).mean() if metric in ("MAE", "RMSE") else (d > 0).mean()
    return d.mean(), d.quantile(lo), d.quantile(hi), better


# --------------------------------------------------------------------------------------------- lexicon baseline
def vader_compound(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    return np.array([sia.polarity_scores(str(t))["compound"] for t in texts])


STAR_MENTION_RE = r"(?i)\b(?:[1-5]|one|two|three|four|five)\s*[- ]?\s*stars?\b|\b[1-5]\s*/\s*5\b"


def mask_star_mentions(texts):
    return pd.Series(texts).str.replace(STAR_MENTION_RE, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
