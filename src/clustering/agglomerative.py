"""Agglomerative clustering on any precomputed distance matrix."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from src.clustering.base import ClusteringResult, choose_n_clusters, relabel_by_first_appearance
from src.clustering.distance import cosine_distance_matrix, validate_distance_matrix

LINKAGES = ("average", "complete", "single")


def check_linkage(linkage: str) -> str:
    if linkage not in LINKAGES:
        raise ValueError(f"linkage must be one of {LINKAGES} for precomputed distances, not '{linkage}'")
    return linkage


def agglomerative_from_distances(
    distances: np.ndarray, n_clusters: int | str = "auto", bounds: tuple[int, int] = (4, 20), linkage: str = "average"
) -> ClusteringResult:
    distances = validate_distance_matrix(distances)
    check_linkage(linkage)

    def run(k: int) -> np.ndarray:
        return AgglomerativeClustering(k, metric="precomputed", linkage=linkage).fit_predict(distances)

    k, labels = choose_n_clusters(run, distances, n_clusters, bounds)
    return ClusteringResult(relabel_by_first_appearance(labels), distances, {"n_clusters": k, "linkage": linkage})


def agglomerative_clustering(vectors: np.ndarray, **options) -> ClusteringResult:
    """Agglomerative clustering on cosine distance between verse vectors."""
    return agglomerative_from_distances(cosine_distance_matrix(vectors), **options)
