import numpy as np
import pytest

from src.clustering.chronological_semantic import build_combined_distance, chronological_semantic_clustering
from src.clustering.distance import (
    chronological_gaps,
    combined_distance_improved,
    combined_distance_initial,
    cosine_distance_matrix,
    normalize_distances,
    validate_distance_matrix,
)

E = np.array([[0, 0.2, 0.8], [0.2, 0, 0.4], [0.8, 0.4, 0]])


def test_initial_formula():
    result = combined_distance_initial(E, chronological_gaps([1, 2, 11]), alpha=0.6)
    assert result[0, 1] == pytest.approx(0.6 * 0.2 + 0.4 * np.log(2))
    assert result[0, 2] == pytest.approx(0.6 * 0.8 + 0.4 * np.log(11))


def test_improved_formula_caps_and_scales():
    result = combined_distance_improved(E, chronological_gaps([1, 2, 11]), alpha=0.6, cap=6)
    assert result[0, 1] == pytest.approx(0.6 * 0.2 / 0.8 + 0.4 * 1 / 6)
    assert result[0, 2] == pytest.approx(1.0)  # farthest meaning, gap beyond the cap
    assert result[1, 2] == pytest.approx(0.6 * 0.5 + 0.4)


def test_alpha_extremes():
    gaps = chronological_gaps([1, 2, 11])
    np.testing.assert_allclose(combined_distance_improved(E, gaps, alpha=1), E / 0.8)
    np.testing.assert_allclose(combined_distance_improved(E, gaps, alpha=0, cap=6), np.minimum(gaps, 6) / 6)


def test_no_chronology_across_scriptures():
    gaps = chronological_gaps([1, 2, 1], ["A", "A", "B"])
    assert gaps[0, 1] == 1 and np.isinf(gaps[0, 2])
    far = combined_distance_improved(E, gaps, alpha=0.5)
    assert far[0, 2] == pytest.approx(0.5 * 1 + 0.5)  # same position number, yet the full gap
    neutral = combined_distance_improved(E, gaps, alpha=0.5, cross_scripture="semantic_only")
    assert neutral[1, 2] == pytest.approx(0.5)
    assert np.isfinite(combined_distance_initial(E, gaps)).all()


@pytest.mark.parametrize("version", ["initial", "improved"])
@pytest.mark.parametrize("normalization", ["max", "minmax"])
def test_matrix_properties(version, normalization):
    rng = np.random.default_rng(0)
    positions, texts = np.r_[1:26, 1:16], ["A"] * 25 + ["B"] * 15
    matrix = build_combined_distance(rng.normal(size=(40, 8)), positions, texts, version=version, normalization=normalization)
    validate_distance_matrix(matrix, tolerance=0)
    if version == "improved":
        assert matrix.max() <= 1 + 1e-12


def test_normalisation():
    assert normalize_distances(E).max() == 1
    stretched = normalize_distances(E, "minmax")
    assert stretched[0, 1] == 0 and stretched[1, 2] == pytest.approx(1 / 3) and stretched[0, 2] == 1
    np.testing.assert_array_equal(normalize_distances(np.zeros((3, 3))), 0)


def test_zero_vector_is_handled():
    matrix = cosine_distance_matrix(np.array([[1.0, 0], [0, 0], [-1, 0]]))
    assert matrix[0, 1] == 1 and matrix[0, 2] == 2


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 3)),
        np.array([[0, 1], [2, 0]]),
        np.array([[1, 0], [0, 1]]),
        np.array([[0, -1], [-1, 0]]),
        np.array([[0, np.nan], [np.nan, 0]]),
    ],
)
def test_invalid_matrices_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_distance_matrix(bad)


def test_invalid_parameters():
    gaps = chronological_gaps([1, 2, 3])
    for options in ({"alpha": 1.5}, {"cap": 0}, {"normalization": "x"}, {"cross_scripture": "x"}):
        with pytest.raises(ValueError):
            combined_distance_improved(E, gaps, **options)
    with pytest.raises(ValueError, match="linkage"):
        chronological_semantic_clustering(None, [1, 2, 3], embedding_distances=E, n_clusters=2, linkage="ward")


def test_order_separates_runs_that_meaning_cannot():
    same = np.ones((12, 12)) - np.eye(12)  # every verse equally unlike every other
    result = chronological_semantic_clustering(None, [*range(1, 7), *range(50, 56)], embedding_distances=same, n_clusters=2, alpha=0.5)
    assert result.labels.tolist() == [0] * 6 + [1] * 6
