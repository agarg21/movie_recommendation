"""
Cluster the user's watch history vectors into taste sub-profiles.

Each cluster represents a genre/mood the user enjoys.
We generate recommendations per cluster → naturally genre-grouped results.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def find_optimal_clusters(embeddings: np.ndarray, max_k: int = 10) -> int:
    """
    Find the best number of clusters using silhouette score.
    Falls back to 3 if not enough data.
    """
    n = len(embeddings)
    if n < 6:
        return 1
    if n < 10:
        return 2

    # Ensure at least 4 clusters for large histories (100+ movies)
    min_k = 4 if n >= 100 else 2
    best_k = min_k
    best_score = -1.0
    max_k = min(max_k, n - 1)

    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        labels = km.fit_predict(embeddings)
        try:
            score = silhouette_score(embeddings, labels)
            if score > best_score:
                best_score = score
                best_k = k
        except Exception:
            continue

    return best_k


def cluster_watch_history(
    embeddings: np.ndarray,
    n_clusters: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Cluster watch history embeddings.

    Returns:
        labels: array of cluster assignments (shape: n_movies)
        centroids: list of centroid vectors, one per cluster
    """
    if n_clusters is None:
        n_clusters = find_optimal_clusters(embeddings)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings)
    centroids = [km.cluster_centers_[i] for i in range(n_clusters)]

    # L2-normalize centroids for cosine similarity search
    normalized = []
    for c in centroids:
        norm = np.linalg.norm(c)
        normalized.append((c / norm).astype(np.float32) if norm > 0 else c.astype(np.float32))

    return labels, normalized


def label_cluster(movies_in_cluster: list[dict], used_labels: set[str] | None = None) -> str:
    """
    Derive a human-readable genre label for a cluster by majority-voting on genres.
    used_labels: already-assigned labels — tries to produce a distinct label.
    """
    from collections import Counter

    if used_labels is None:
        used_labels = set()

    genre_counts: Counter = Counter()
    for m in movies_in_cluster:
        for g in m.get("genres", []):
            genre_counts[g] += 1

    if not genre_counts:
        return "Mixed"

    # Try combinations of top genres until we find one not yet used
    top_genres = [g for g, _ in genre_counts.most_common(5)]

    # Try single genre
    for g in top_genres:
        if g not in used_labels:
            return g

    # Try pairs
    for i, g1 in enumerate(top_genres):
        for g2 in top_genres[i + 1:]:
            label = f"{g1} / {g2}"
            if label not in used_labels:
                return label

    # Fallback with count suffix
    base = top_genres[0]
    i = 2
    while f"{base} ({i})" in used_labels:
        i += 1
    return f"{base} ({i})"
