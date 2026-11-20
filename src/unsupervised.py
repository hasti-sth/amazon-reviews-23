"""Dimensionality reduction and clustering helpers (all fitting is done on the training split)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import Normalizer, StandardScaler

from .config import SEED


def fit_svd(X_tfidf, n_components=100, seed=SEED):
    """LSA: TruncatedSVD on the TF-IDF matrix. Returns (svd, raw components, L2-normalized components)."""
    n_components = int(min(n_components, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    raw = svd.fit_transform(X_tfidf)
    return svd, raw, Normalizer(copy=True).fit_transform(raw)


def transform_svd(svd, X_tfidf):
    raw = svd.transform(X_tfidf)
    return raw, Normalizer(copy=True).fit_transform(raw)


def _kmeans(Z, k, seed, n_init):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)


def seed_stability(Z, k, seeds):
    """Mean and minimum pairwise adjusted Rand index between k-means runs with different seeds."""
    labels = [_kmeans(Z, k, seed, n_init=1).labels_ for seed in seeds]
    scores = [adjusted_rand_score(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    return float(np.mean(scores)), float(np.min(scores))


def kmeans_grid(Z, k_values, seeds=(0, 1, 2, 3, 4), sample_size=10_000, seed=SEED):
    """For every k: silhouette (on a sample), inertia, seed stability and the size of the smallest cluster."""
    rows = []
    for k in k_values:
        model = _kmeans(Z, k, seed, n_init=3)
        sample = min(sample_size, len(Z) - 1)
        ari_mean, ari_min = seed_stability(Z, k, seeds)
        rows.append({
            "k": k,
            "silhouette": silhouette_score(Z, model.labels_, sample_size=sample, random_state=seed),
            "inertia": model.inertia_,
            "seed_ari_mean": ari_mean,
            "seed_ari_min": ari_min,
            "min_cluster_share": np.bincount(model.labels_, minlength=k).min() / len(Z),
        })
    return pd.DataFrame(rows)


def select_k(grid, min_share=0.03, min_ari=0.6, k_min=3):
    """Pre-registered rule: among k >= 3 whose smallest cluster has >= 3% of the data and whose seed stability
    (mean ARI) is >= 0.6, take the k with the highest silhouette; if none qualifies, take the most stable k."""
    candidates = grid[(grid["k"] >= k_min) & (grid["min_cluster_share"] >= min_share) & (grid["seed_ari_mean"] >= min_ari)]
    if len(candidates):
        best = candidates.sort_values("silhouette", ascending=False).iloc[0]
        return int(best["k"]), "highest silhouette among stable k with no tiny cluster"
    pool = grid[grid["k"] >= k_min]
    best = pool.sort_values("seed_ari_mean", ascending=False).iloc[0]
    return int(best["k"]), "no k met the stability rule; most stable k chosen"


def subsample_stability(Z, k, reference_labels, fraction=0.7, repeats=5, seed=SEED):
    """Fit k-means on a random subsample, assign ALL points, compare with the full-data clustering (ARI)."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        index = rng.choice(len(Z), size=int(fraction * len(Z)), replace=False)
        model = _kmeans(Z[index], k, int(rng.integers(0, 10_000)), n_init=3)
        scores.append(adjusted_rand_score(reference_labels, model.predict(Z)))
    return float(np.mean(scores)), float(np.min(scores))


def scaling_stability(Z_raw, k, reference_labels, seed=SEED):
    """Re-cluster after a different global scaling (standardized SVD components, no L2 normalization)."""
    Z_alt = StandardScaler().fit_transform(Z_raw)
    labels = _kmeans(Z_alt, k, seed, n_init=3).labels_
    return float(adjusted_rand_score(reference_labels, labels))


def top_terms(X_text, labels, vocabulary, top_n=12):
    """Terms whose mean TF-IDF in the cluster exceeds the global mean the most."""
    X_text = X_text.tocsr()
    overall = np.asarray(X_text.mean(axis=0)).ravel()
    rows = []
    for cluster in sorted(set(labels)):
        members = np.where(labels == cluster)[0]
        mean_c = np.asarray(X_text[members].mean(axis=0)).ravel()
        best = np.argsort(mean_c - overall)[::-1][:top_n]
        rows.append({"cluster": cluster, "size": len(members), "top_terms": ", ".join(vocabulary[best])})
    return pd.DataFrame(rows)


def cluster_profile(df, labels):
    """Cluster sizes and relation with rating, instrument type, price, length, images and cue words."""
    frame = df.assign(cluster=labels)
    grouped = frame.groupby("cluster")
    profile = pd.DataFrame({
        "size": grouped.size(),
        "share_pct": (100 * grouped.size() / len(frame)).round(1),
        "mean_rating": grouped["rating"].mean().round(2),
        "one_two_star_pct": (100 * grouped["rating"].apply(lambda s: (s <= 2).mean())).round(1),
        "five_star_pct": (100 * grouped["rating"].apply(lambda s: (s == 5).mean())).round(1),
        "electric_guitar_pct": (100 * grouped["instrument_type"].apply(lambda s: (s == "electric_guitar").mean())).round(1),
        "median_price": grouped["price"].median().round(0),
        "median_words": grouped["word_count"].median(),
        "has_image_pct": (100 * grouped["has_image"].mean()).round(1),
        "neg_cue_rate": grouped["neg_cue_rate"].mean().round(2),
        "pos_cue_rate": grouped["pos_cue_rate"].mean().round(2),
    })
    return profile.reset_index()


def tsne_sample(Z, labels=None, sample_size=8_000, seed=SEED):
    """2-D t-SNE of a random sample (visualization only)."""
    rng = np.random.default_rng(seed)
    index = np.sort(rng.choice(len(Z), size=min(sample_size, len(Z)), replace=False))
    coords = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30, random_state=seed).fit_transform(Z[index])
    return index, coords
