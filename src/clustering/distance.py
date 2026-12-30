"""Chronological-semantic distance.

Initial version::

    D = alpha * E + (1 - alpha) * log(1 + |i - j|)

Improved version, both parts on a 0-1 scale::

    D = alpha * E / max(E) + (1 - alpha) * min(|i - j|, cap) / cap

E is cosine distance; i and j are verse positions counted within one scripture.
Verses of different scriptures have no order between them, so their gap is never
computed from positions (see ``cross_scripture``).

Every function returns a symmetric, finite, non-negative matrix with a zero
diagonal. Cosine distance does not obey the triangle inequality, so neither does
the combination; average, complete and single linkage do not require it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def validate_distance_matrix(matrix: np.ndarray, tolerance: float = 1e-8) -> np.ndarray:
    """Return the matrix as float64, or raise ValueError saying what is wrong."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"A distance matrix must be square, got shape {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("Distance matrix has non-finite values")
    if (matrix < -tolerance).any():
        raise ValueError("Distance matrix has negative values")
    if (np.abs(np.diag(matrix)) > tolerance).any():
        raise ValueError("Distance matrix diagonal must be zero")
    if not np.allclose(matrix, matrix.T, atol=tolerance, rtol=0):
        raise ValueError("Distance matrix must be symmetric")
    return matrix


def _tidy(matrix: np.ndarray) -> np.ndarray:
    """Remove rounding noise: exact symmetry, exact zero diagonal, no tiny negatives."""
    matrix = np.maximum((matrix + matrix.T) / 2, 0)
    np.fill_diagonal(matrix, 0)
    return matrix


def cosine_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """1 - cosine similarity, in [0, 2]. An all-zero vector is at distance 1 from the rest."""
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return _tidy(1 - np.clip(unit @ unit.T, -1, 1))


def chronological_gaps(positions: Sequence[int], scriptures: Sequence[str] | None = None) -> np.ndarray:
    """|i - j| within a scripture; infinity between different scriptures."""
    positions = np.asarray(positions, dtype=np.float64)
    gaps = np.abs(positions[:, None] - positions[None, :])
    if scriptures is not None:
        names = np.asarray(scriptures, dtype=object)
        if len(names) != len(positions):
            raise ValueError("positions and scriptures must have the same length")
        gaps[names[:, None] != names[None, :]] = np.inf
    return gaps


def normalize_distances(matrix: np.ndarray, method: str = "max") -> np.ndarray:
    """Scale to 0-1.

    ``max`` divides by the largest distance and keeps ratios. ``minmax`` also
    subtracts the smallest off-diagonal distance, which stretches models whose
    similarities all sit close together but puts the closest pair at 0.
    """
    matrix = validate_distance_matrix(matrix)
    off = ~np.eye(len(matrix), dtype=bool)
    if len(matrix) < 2:
        return matrix.copy()
    low, high = (0.0 if method == "max" else matrix[off].min()), matrix[off].max()
    if method not in ("max", "minmax"):
        raise ValueError(f"normalization must be 'max' or 'minmax', not '{method}'")
    if high - low <= 0:
        return np.zeros_like(matrix)
    return _tidy(np.where(off, (matrix - low) / (high - low), 0.0))


def _check(embedding: np.ndarray, gaps: np.ndarray, alpha: float) -> np.ndarray:
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    embedding = validate_distance_matrix(embedding)
    if gaps.shape != embedding.shape:
        raise ValueError("Embedding distances and gaps must have the same shape")
    return embedding


def _blend(semantic: np.ndarray, chronological: np.ndarray, gaps: np.ndarray, alpha: float, cross: str) -> np.ndarray:
    combined = alpha * semantic + (1 - alpha) * chronological
    if cross == "semantic_only":
        combined = np.where(np.isinf(gaps), semantic, combined)
    elif cross != "max":
        raise ValueError(f"cross_scripture must be 'max' or 'semantic_only', not '{cross}'")
    return validate_distance_matrix(_tidy(combined))


def combined_distance_initial(embedding: np.ndarray, gaps: np.ndarray, alpha: float = 0.7, cross_scripture: str = "max") -> np.ndarray:
    """First version of the metric: raw distances and an uncapped logarithm."""
    embedding = _check(embedding, gaps, alpha)
    finite = gaps[np.isfinite(gaps)]
    farthest = finite.max() if finite.size else 0.0
    chronological = np.log1p(np.where(np.isinf(gaps), farthest, gaps))
    return _blend(embedding, chronological, gaps, alpha, cross_scripture)


def combined_distance_improved(
    embedding: np.ndarray,
    gaps: np.ndarray,
    alpha: float = 0.7,
    cap: float = 6,
    normalization: str = "max",
    cross_scripture: str = "max",
) -> np.ndarray:
    """Second version: both parts normalised, chronological gap capped. Range 0-1."""
    embedding = _check(embedding, gaps, alpha)
    if cap <= 0:
        raise ValueError(f"The chronological cap must be positive, got {cap}")
    return _blend(normalize_distances(embedding, normalization), np.minimum(gaps, cap) / cap, gaps, alpha, cross_scripture)
