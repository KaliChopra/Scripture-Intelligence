"""HDBSCAN on cosine distance. Finds its own cluster count and leaves outliers as noise (-1)."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN

from src.clustering.base import ClusteringResult, relabel_by_first_appearance
from src.clustering.distance import cosine_distance_matrix


def hdbscan_clustering(
    vectors: np.ndarray, min_cluster_size: int = 3, min_samples: int | None = 2, cluster_selection_method: str = "eom"
) -> ClusteringResult:
    distances = cosine_distance_matrix(vectors)
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="precomputed",
        cluster_selection_method=cluster_selection_method,
        copy=True,
    )
    params = {"min_cluster_size": min_cluster_size, "min_samples": min_samples, "cluster_selection_method": cluster_selection_method}
    return ClusteringResult(relabel_by_first_appearance(model.fit_predict(distances)), distances, params)
