"""KMeans on verse vectors. Used with TF-IDF, Word2Vec and BERT embeddings."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from src.clustering.base import ClusteringResult, choose_n_clusters, relabel_by_first_appearance
from src.clustering.distance import cosine_distance_matrix


def kmeans_clustering(
    vectors: np.ndarray, n_clusters: int | str = "auto", bounds: tuple[int, int] = (4, 20), n_init: int = 10, seed: int = 42
) -> ClusteringResult:
    """Vectors are unit length, so Euclidean KMeans orders pairs as cosine does."""
    distances = cosine_distance_matrix(vectors)

    def run(k: int) -> np.ndarray:
        return KMeans(k, n_init=n_init, random_state=seed).fit_predict(vectors)

    k, labels = choose_n_clusters(run, distances, n_clusters, bounds)
    return ClusteringResult(relabel_by_first_appearance(labels), distances, {"n_clusters": k, "n_init": n_init})
