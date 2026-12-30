"""Clustering metrics and ground-truth handling.

Two silhouettes are reported because they answer different questions:

* ``silhouette_semantic``: cosine distance on one shared embedding. Comparable
  between algorithms.
* ``silhouette_native``: the distance the algorithm itself used. For the
  chronological metric this rewards grouping neighbours by construction, so it
  must not be compared with the others.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics as sk

from src.clustering.base import NOISE
from src.data_processing.excel_loader import make_verse_id, parse_number, parse_verse
from src.data_processing.schema import ScriptureRegistry
from src.utils.config import Config

logger = logging.getLogger(__name__)
NOISE_POLICIES = ("as_cluster", "exclude")


def internal_metrics(distances: np.ndarray, labels: np.ndarray) -> float | None:
    """Silhouette on a distance matrix, ignoring noise. None if it is undefined."""
    labels = np.asarray(labels)
    keep = labels != NOISE
    kept = labels[keep]
    if not 2 <= len(set(kept.tolist())) < len(kept):
        return None
    return float(sk.silhouette_score(distances[np.ix_(keep, keep)], kept, metric="precomputed"))


def davies_bouldin(vectors: np.ndarray, labels: np.ndarray) -> float | None:
    """Lower is better. Needs vectors, so it uses the shared embedding."""
    labels = np.asarray(labels)
    keep = labels != NOISE
    if not 2 <= len(set(labels[keep].tolist())) < keep.sum():
        return None
    return float(sk.davies_bouldin_score(vectors[keep], labels[keep]))


def external_metrics(truth: list[str] | np.ndarray, labels: np.ndarray, noise_policy: str = "as_cluster") -> dict[str, Any]:
    """Compare with manual labels. Blank labels are skipped."""
    if noise_policy not in NOISE_POLICIES:
        raise ValueError(f"noise_policy must be one of {NOISE_POLICIES}")
    truth, labels = np.asarray(truth, dtype=object), np.asarray(labels)
    if len(truth) != len(labels):
        raise ValueError("truth and labels must have the same length")
    keep = np.array([isinstance(t, str) and bool(t.strip()) for t in truth], dtype=bool)
    if noise_policy == "exclude":
        keep &= labels != NOISE
    empty = dict.fromkeys(("v_measure", "homogeneity", "completeness", "adjusted_rand"))
    if keep.sum() < 2 or len(set(truth[keep])) < 2:
        return {**empty, "labelled_verses": int(keep.sum())}
    actual, predicted = truth[keep].astype(str), labels[keep]
    homogeneity, completeness, v_measure = sk.homogeneity_completeness_v_measure(actual, predicted)
    return {
        "v_measure": float(v_measure),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "adjusted_rand": float(sk.adjusted_rand_score(actual, predicted)),
        "labelled_verses": int(keep.sum()),
    }


def evaluate(
    labels: np.ndarray,
    native_distances: np.ndarray,
    reference_distances: np.ndarray,
    reference_vectors: np.ndarray,
    truth: list[str] | None = None,
    noise_policy: str = "as_cluster",
) -> dict[str, Any]:
    """All metrics for one clustering. Undefined values are None, never zero."""
    labels = np.asarray(labels)
    return {
        "n_clusters": len(set(labels.tolist()) - {NOISE}),
        "noise": int((labels == NOISE).sum()),
        "silhouette_semantic": internal_metrics(reference_distances, labels),
        "silhouette_native": internal_metrics(native_distances, labels),
        "davies_bouldin": davies_bouldin(reference_vectors, labels),
        **external_metrics(truth if truth is not None else [""] * len(labels), labels, noise_policy),
    }


def load_ground_truth(df: pd.DataFrame, config: Config) -> list[str]:
    """Manual theme per verse: the ground-truth CSV if it has rows, plus ``manual_theme``.

    The CSV has scripture_name, chapter_number, verse_number, theme_label and wins
    where both exist. Verses without a label get "".
    """
    truth = dict(zip(df["verse_id"], df["manual_theme"].fillna("").astype(str)))
    path: Path = config.path("ground_truth")
    if path.exists():
        table = pd.read_csv(path, dtype=str, comment="#").fillna("")
        registry, unknown = ScriptureRegistry(config.get("scriptures")), 0
        for row in table.to_dict("records"):
            chapter, verses = parse_number(row["chapter_number"]), parse_verse(row["verse_number"])
            if not row["theme_label"].strip():
                continue
            if chapter is None or verses is None:
                unknown += 1
                continue
            verse_id = make_verse_id(registry.lookup(row["scripture_name"]).code, chapter, *verses)
            if verse_id in truth:
                truth[verse_id] = row["theme_label"].strip()
            else:
                unknown += 1
        if unknown:
            logger.warning("%d ground-truth row(s) match no verse in the analysed dataset.", unknown)
    return [truth[verse_id].strip() for verse_id in df["verse_id"]]
