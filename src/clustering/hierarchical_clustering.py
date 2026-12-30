"""Themes and subthemes from two cuts of one dendrogram.

Because both cuts come from the same tree, every subtheme lies inside exactly
one theme.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

from src.clustering.agglomerative import check_linkage
from src.clustering.base import choose_n_clusters, relabel_by_first_appearance
from src.clustering.distance import validate_distance_matrix
from src.utils.runtime import write_json


@dataclass
class ThemeHierarchy:
    """``themes[i]`` and ``subthemes[i]`` are numbers for verse i; subthemes restart in each theme."""

    themes: np.ndarray
    subthemes: np.ndarray
    tree: np.ndarray
    distances: np.ndarray
    theme_height: float
    subtheme_height: float

    @property
    def n_themes(self) -> int:
        return len(set(self.themes.tolist()))

    @property
    def n_subthemes(self) -> int:
        return len(set(zip(self.themes.tolist(), self.subthemes.tolist())))


def _cut_height(tree: np.ndarray, k: int) -> float:
    """A height that leaves k clusters: halfway between the two merges around it."""
    heights = np.concatenate([[0.0], tree[:, 2]])
    n = len(heights)
    return float((heights[n - k] + heights[n - k + 1]) / 2) if k > 1 else float(heights[-1] + 1e-9)


def discover_hierarchy(
    distances: np.ndarray,
    n_themes: int | str = "auto",
    bounds: tuple[int, int] = (4, 20),
    theme_threshold: float | None = None,
    subtheme_threshold: float | None = None,
    subtheme_ratio: float = 0.8,
    method: str = "average",
) -> ThemeHierarchy:
    """Cut by count (``n_themes``) or by height (``theme_threshold``)."""
    distances = validate_distance_matrix(distances)
    tree = linkage(squareform(distances, checks=False), method=check_linkage(method))
    if theme_threshold is None:
        k, _ = choose_n_clusters(lambda c: fcluster(tree, c, criterion="maxclust"), distances, n_themes, bounds)
        theme_threshold = _cut_height(tree, k)
    if subtheme_threshold is None:
        subtheme_threshold = subtheme_ratio * theme_threshold
    if subtheme_threshold > theme_threshold:
        raise ValueError("subtheme_threshold must not be above theme_threshold")
    themes = relabel_by_first_appearance(fcluster(tree, theme_threshold, criterion="distance"))
    fine = fcluster(tree, subtheme_threshold, criterion="distance")
    subthemes = np.zeros_like(themes)
    for theme in np.unique(themes):
        members = themes == theme
        subthemes[members] = relabel_by_first_appearance(fine[members])
    return ThemeHierarchy(themes, subthemes, tree, distances, float(theme_threshold), float(subtheme_threshold))


def representative_indices(distances: np.ndarray, members: np.ndarray, count: int = 3) -> list[int]:
    """Members closest on average to the rest of their group, most central first."""
    members = np.asarray(members)
    centrality = distances[np.ix_(members, members)].mean(axis=1)
    return members[np.argsort(centrality, kind="stable")[:count]].tolist()


def assignment_table(df: pd.DataFrame, hierarchy: ThemeHierarchy) -> pd.DataFrame:
    columns = ["verse_id", "scripture_name", "chapter_number", "verse_label", "verse_position"]
    return df[columns].assign(theme_id=hierarchy.themes, subtheme_id=hierarchy.subthemes).reset_index(drop=True)


def nested_tree(
    df: pd.DataFrame, assignments: pd.DataFrame, names: dict[tuple[int, int | None], str] | None = None
) -> list[dict[str, Any]]:
    """Scripture > theme > subtheme > verses, as plain dictionaries."""
    names = names or {}
    result = []
    for scripture, part in assignments.groupby("scripture_name", sort=False):
        themes = []
        for theme, theme_rows in part.groupby("theme_id"):
            subthemes = [
                {
                    "subtheme_id": int(sub),
                    "name": names.get((int(theme), int(sub)), f"Subtheme {theme + 1}.{sub + 1}"),
                    "verses": rows["verse_id"].tolist(),
                }
                for sub, rows in theme_rows.groupby("subtheme_id")
            ]
            themes.append({"theme_id": int(theme), "name": names.get((int(theme), None), f"Theme {theme + 1}"), "subthemes": subthemes})
        result.append({"scripture": scripture, "themes": themes})
    return result


def save_hierarchy(df: pd.DataFrame, assignments: pd.DataFrame, folder: Path, names: dict | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(folder / "theme_assignments.csv", index=False, encoding="utf-8-sig")
    write_json(folder / "theme_hierarchy.json", nested_tree(df, assignments, names))


def plot_dendrogram(hierarchy: ThemeHierarchy, labels: list[str], path: Path | None = None, synthetic: bool = False):
    """Dendrogram with both cut heights. Leaf labels are dropped when they cannot fit."""
    from src.evaluation.plots import GRID, INK, MUTED, SERIES, new_figure, save

    n = len(labels)
    figure, axis = new_figure(min(16, max(9, n * 0.16)), 5.6)
    show = n <= 90
    dendrogram(
        hierarchy.tree,
        ax=axis,
        labels=labels if show else None,
        no_labels=not show,
        leaf_rotation=90,
        leaf_font_size=7,
        color_threshold=0,
        above_threshold_color=MUTED,
    )
    for height, name, color in (
        (hierarchy.theme_height, f"Theme cut: {hierarchy.n_themes} themes", SERIES[0]),
        (hierarchy.subtheme_height, f"Subtheme cut: {hierarchy.n_subthemes} subthemes", SERIES[1]),
    ):
        axis.axhline(height, color=color, linewidth=1.6, label=name)
    axis.set_ylabel("Merge distance", color=INK)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=9)
    axis.set_ylim(top=hierarchy.tree[-1, 2] * 1.18)
    title = "Verse dendrogram" + (" (synthetic sample)" if synthetic else "")
    axis.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
    return save(figure, path)
