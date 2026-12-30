"""Agglomerative clustering on the combined chronological-semantic distance."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.clustering.agglomerative import agglomerative_from_distances
from src.clustering.base import ClusteringResult
from src.clustering.distance import (
    chronological_gaps,
    combined_distance_improved,
    combined_distance_initial,
    cosine_distance_matrix,
)


def build_combined_distance(
    vectors: np.ndarray | None,
    positions: Sequence[int],
    scriptures: Sequence[str] | None = None,
    *,
    version: str = "improved",
    alpha: float = 0.7,
    cap: float = 6,
    normalization: str = "max",
    cross_scripture: str = "max",
    embedding_distances: np.ndarray | None = None,
) -> np.ndarray:
    """Combined matrix from vectors, or from ``embedding_distances`` computed earlier."""
    if embedding_distances is None:
        if vectors is None:
            raise ValueError("Pass vectors or embedding_distances")
        embedding_distances = cosine_distance_matrix(vectors)
    gaps = chronological_gaps(positions, scriptures)
    if version == "initial":
        return combined_distance_initial(embedding_distances, gaps, alpha, cross_scripture)
    if version == "improved":
        return combined_distance_improved(embedding_distances, gaps, alpha, cap, normalization, cross_scripture)
    raise ValueError(f"version must be 'initial' or 'improved', not '{version}'")


def chronological_semantic_clustering(
    vectors: np.ndarray | None,
    positions: Sequence[int],
    scriptures: Sequence[str] | None = None,
    *,
    n_clusters: int | str = "auto",
    bounds: tuple[int, int] = (4, 20),
    linkage: str = "average",
    **metric,
) -> ClusteringResult:
    """``metric`` is passed to :func:`build_combined_distance`."""
    distances = build_combined_distance(vectors, positions, scriptures, **metric)
    result = agglomerative_from_distances(distances, n_clusters, bounds, linkage)
    result.params.update({k: v for k, v in metric.items() if k != "embedding_distances"})
    return result
