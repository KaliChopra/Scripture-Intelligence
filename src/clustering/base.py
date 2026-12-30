"""Shared pieces of the clustering algorithms."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)
NOISE = -1


@dataclass
class ClusteringResult:
    """Labels plus the distance matrix the algorithm worked with."""

    labels: np.ndarray
    distances: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def n_clusters(self) -> int:
        return len(set(self.labels.tolist()) - {NOISE})

    @property
    def n_noise(self) -> int:
        return int((self.labels == NOISE).sum())


def relabel_by_first_appearance(labels: np.ndarray) -> np.ndarray:
    """Number clusters 0, 1, 2 ... in reading order. Noise stays -1."""
    order: dict[int, int] = {}
    for label in np.asarray(labels).tolist():
        if label != NOISE:
            order.setdefault(label, len(order))
    return np.array([order.get(label, NOISE) for label in np.asarray(labels).tolist()], dtype=int)


def choose_n_clusters(
    cluster: Callable[[int], np.ndarray], distances: np.ndarray, setting: int | str, bounds: tuple[int, int]
) -> tuple[int, np.ndarray]:
    """Run ``cluster(k)`` for a fixed k, or for each k in range and keep the best silhouette.

    Selection never looks at manual labels.
    """
    n = len(distances)
    if n < 3:
        raise ValueError(f"Clustering needs at least 3 verses, got {n}")
    if setting != "auto":
        k = int(setting)
        if not 2 <= k <= n:
            raise ValueError(f"n_clusters must be between 2 and {n}, got {k}")
        return k, cluster(k)
    low, high = max(2, bounds[0]), min(bounds[1], n - 1)
    low = min(low, high)
    best: tuple[float, int, np.ndarray] | None = None
    for k in range(low, high + 1):
        labels = cluster(k)
        if not 2 <= len(set(labels.tolist())) < n:
            continue
        score = silhouette_score(distances, labels, metric="precomputed")
        if best is None or score > best[0]:
            best = (score, k, labels)
    if best is None:
        raise ValueError("No cluster count in the range gave a usable clustering")
    logger.debug("Chose %d clusters (silhouette %.3f)", best[1], best[0])
    return best[1], best[2]
