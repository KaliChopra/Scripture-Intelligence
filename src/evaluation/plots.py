"""Static charts. One look for all: recessive axes, direct value labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230"]
EMPTY = "#f0f0f0"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#257de0", "#0d3a70"])
METRIC_NAMES = {
    "v_measure": "V-measure",
    "adjusted_rand": "Adjusted Rand index",
    "homogeneity": "Homogeneity",
    "completeness": "Completeness",
    "silhouette_semantic": "Silhouette (shared embedding)",
    "silhouette_native": "Silhouette (own distance)",
    "davies_bouldin": "Davies-Bouldin (lower is better)",
}


def new_figure(width: float, height: float, columns: int = 1, rows: int = 1, **options):
    figure, axes = plt.subplots(rows, columns, figsize=(width, height), facecolor=SURFACE, layout="constrained", **options)
    for axis in np.atleast_1d(axes).ravel():
        axis.set_facecolor(SURFACE)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
        axis.tick_params(length=0, colors=MUTED, labelsize=9)
    return figure, axes


def save(figure, path: Path | None):
    """Save and close when a path is given; otherwise hand the figure back."""
    if path is None:
        return figure
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _title(figure, text: str, synthetic: bool) -> None:
    figure.suptitle(text + (" (synthetic sample)" if synthetic else ""), x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)


def plot_comparison(table: pd.DataFrame, path: Path | None = None, synthetic: bool = False, metrics: tuple[str, ...] | None = None):
    """One panel per metric, one bar per algorithm, in the table's order."""
    metrics = metrics or ("v_measure", "adjusted_rand", "silhouette_semantic")
    metrics = tuple(m for m in metrics if table[m].notna().any())
    if not metrics:
        return None
    figure, axes = new_figure(4.2 + 3.1 * len(metrics), 1.5 + 0.46 * len(table), columns=len(metrics), sharey=True)
    rows = np.arange(len(table))
    for axis, metric in zip(np.atleast_1d(axes), metrics):
        values = pd.to_numeric(table[metric], errors="coerce").to_numpy(dtype=float)
        axis.barh(rows, np.nan_to_num(values), height=0.55, color=SERIES[0])
        low, high = min(0.0, np.nanmin(values)), max(0.0, np.nanmax(values))
        span = (high - low) or 1.0
        for row, value in zip(rows, values):
            text, at = ("n/a", 0.0) if np.isnan(value) else (f"{value:.2f}", value)
            axis.text(
                at + (0.02 if at >= 0 else -0.02) * span, row, text, va="center", ha="left" if at >= 0 else "right", fontsize=9, color=INK
            )
        axis.set_xlim(low - (0.16 * span if low < 0 else 0), high + 0.16 * span)
        axis.axvline(0, color=MUTED, linewidth=0.8)
        axis.set_xticks([])
        axis.set_title(METRIC_NAMES.get(metric, metric), loc="left", fontsize=10, color=MUTED)
    first = np.atleast_1d(axes)[0]
    first.set_yticks(rows, table["display_name"], color=INK)
    first.invert_yaxis()
    _title(figure, "Algorithm comparison", synthetic)
    return save(figure, path)


def plot_cluster_sizes(labels_by_name: dict[str, np.ndarray], path: Path | None = None, synthetic: bool = False):
    """Verses per cluster, largest first, one panel per algorithm. Noise is drawn apart in grey."""
    columns = min(3, len(labels_by_name))
    rows = int(np.ceil(len(labels_by_name) / columns))
    figure, axes = new_figure(4 * columns, 0.8 + 2.1 * rows, columns=columns, rows=rows, squeeze=False, sharey=True)
    for axis, (name, labels) in zip(axes.ravel(), labels_by_name.items()):
        labels = np.asarray(labels)
        sizes = np.sort(np.unique(labels[labels >= 0], return_counts=True)[1])[::-1]
        noise = int((labels < 0).sum())
        axis.bar(range(len(sizes)), sizes, width=0.72, color=SERIES[0])
        if noise:
            axis.bar(len(sizes) + 0.6, noise, width=0.72, color="#a8a8a8")
            axis.text(len(sizes) + 0.6, noise, "noise", ha="center", va="bottom", fontsize=8, color=MUTED)
        axis.set_title(name.replace(" + ", "\n+ ", 1), loc="left", fontsize=9, color=INK)
        axis.set_xticks([])
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    for axis in axes.ravel()[len(labels_by_name) :]:
        axis.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Verses", color=MUTED, fontsize=9)
    _title(figure, "Cluster sizes, largest first", synthetic)
    return save(figure, path)


def plot_sweep(sweep: pd.DataFrame, metric: str, path: Path | None = None, synthetic: bool = False):
    """Heat map of one metric over alpha and cap for the improved distance."""
    grid = sweep[sweep["version"] == "improved"].pivot(index="cap", columns="alpha", values=metric).astype(float)
    if grid.isna().all().all():
        return None
    figure, axis = new_figure(2.4 + 0.75 * grid.shape[1], 1.9 + 0.55 * grid.shape[0])
    axis.set_facecolor(EMPTY)  # shows through where a value is missing
    image = axis.imshow(np.ma.masked_invalid(grid.to_numpy()), cmap=SEQUENTIAL, aspect="auto")
    middle = (np.nanmin(grid) + np.nanmax(grid)) / 2
    for (row, column), value in np.ndenumerate(grid.to_numpy()):
        text = "n/a" if np.isnan(value) else f"{value:.2f}"
        axis.text(column, row, text, ha="center", va="center", fontsize=9, color="white" if value > middle else INK)
    axis.set_xticks(range(grid.shape[1]), [f"{a:g}" for a in grid.columns])
    axis.set_yticks(range(grid.shape[0]), [f"{c:g}" for c in grid.index])
    axis.set_xlabel("Alpha (0 = position only, 1 = meaning only)", color=MUTED, fontsize=9)
    axis.set_ylabel("Chronological cap", color=MUTED, fontsize=9)
    figure.colorbar(image, ax=axis, shrink=0.85).outline.set_visible(False)
    _title(figure, f"{METRIC_NAMES.get(metric, metric)} by alpha and cap", synthetic)
    return save(figure, path)
