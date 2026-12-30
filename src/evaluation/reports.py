"""Compare algorithms, sweep the metric's parameters and write reports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.clustering.base import ClusteringResult
from src.clustering.chronological_semantic import chronological_semantic_clustering
from src.clustering.distance import cosine_distance_matrix
from src.clustering.runner import ExperimentRun, chrono_options, describe_run, run_algorithm, save_run
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.evaluation import plots
from src.evaluation.historical import SOURCE, historical_table
from src.evaluation.metrics import evaluate, load_ground_truth
from src.utils.config import Config
from src.utils.runtime import log_experiment

METRICS = [
    "n_clusters",
    "noise",
    "v_measure",
    "homogeneity",
    "completeness",
    "adjusted_rand",
    "silhouette_semantic",
    "silhouette_native",
    "davies_bouldin",
    "labelled_verses",
]


def compare_algorithms(
    df: pd.DataFrame, config: Config, generator: EmbeddingGenerator, algorithms: Sequence[str] | None = None
) -> tuple[pd.DataFrame, dict[str, ExperimentRun]]:
    """Run each algorithm, score it on one shared embedding, save and log it."""
    truth = load_ground_truth(df, config)
    reference = generator.generate(df, "contextual")
    reference_distances = cosine_distance_matrix(reference.vectors)
    rows, runs = [], {}
    for name in algorithms or config.get("clustering.algorithms"):
        run = run_algorithm(name, df, config, generator)
        scores = score(run.result, reference.vectors, reference_distances, truth, config)
        save_run(run, df, config)
        log_experiment(
            config.output_dir("evaluations") / "experiment_log.jsonl",
            {
                **describe_run(run),
                "metrics": scores,
                "seed": config.seed,
                "config": config.data,
            },
        )
        rows.append(
            {
                "algorithm": name,
                "display_name": run.display_name,
                **scores,
                "embedding_used": run.embedding.backend.name,
                "is_fallback": run.embedding.is_fallback,
            }
        )
        runs[name] = run
    return pd.DataFrame(rows), runs


def score(result: ClusteringResult, vectors: np.ndarray, distances: np.ndarray, truth: list[str], config: Config) -> dict[str, Any]:
    return evaluate(result.labels, result.distances, distances, vectors, truth, config.get("evaluation.noise_policy", "as_cluster"))


def parameter_sweep(
    df: pd.DataFrame,
    config: Config,
    generator: EmbeddingGenerator,
    alphas: Sequence[float] | None = None,
    caps: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Score the chronological-semantic metric over alpha and cap.

    alpha 1 ignores verse order and alpha 0 ignores meaning: both baselines are
    needed to tell whether combining them helps.
    """
    alphas = alphas or config.get("evaluation.sweep.alphas")
    caps = caps or config.get("evaluation.sweep.caps")
    truth, embedding = load_ground_truth(df, config), generator.generate(df, "contextual")
    distances = cosine_distance_matrix(embedding.vectors)
    fixed = chrono_options(config)
    rows = []
    grid = [("initial", a, None) for a in alphas] + [("improved", a, c) for c in caps for a in alphas]
    for version, alpha, cap in grid:
        metric = {"alpha": alpha, "cross_scripture": fixed["cross_scripture"], "version": version}
        if version == "improved":
            metric.update(cap=cap, normalization=fixed["normalization"])
        result = chronological_semantic_clustering(
            None,
            df["verse_position"].to_numpy(),
            df["scripture_name"].to_numpy(),
            embedding_distances=distances,
            n_clusters=config.get("clustering.n_clusters"),
            bounds=tuple(config.get("clustering.n_clusters_range")),
            linkage=config.get("clustering.chrono_semantic.linkage"),
            **metric,
        )
        rows.append({"version": version, "alpha": alpha, "cap": cap, **score(result, embedding.vectors, distances, truth, config)})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "n/a"
        return f"{value:.3f}" if isinstance(value, float) else str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def data_notes(table: pd.DataFrame | None, synthetic: bool) -> list[str]:
    """Warnings a reader needs before looking at any score."""
    notes = []
    if synthetic:
        notes.append(
            "These scores come from the SYNTHETIC sample. They show that the code runs and say nothing about any scripture or about which algorithm is better."
        )
    if table is not None and table["is_fallback"].any():
        notes.append(
            'The configured BERT model could not be loaded, so rows marked "substitute for BERT" used LSA. They are not BERT results.'
        )
    return notes


def write_evaluation_report(
    config: Config, table: pd.DataFrame, runs: dict[str, ExperimentRun], sweep: pd.DataFrame | None, synthetic: bool
) -> dict[str, Any]:
    """Save CSV tables, charts and a Markdown report. Returns the paths."""
    folder, charts = config.output_dir("evaluations"), config.output_dir("visualizations")
    paths: dict[str, Any] = {"comparison": folder / "comparison.csv", "report": folder / "evaluation_report.md"}
    table.to_csv(paths["comparison"], index=False)
    paths["comparison_chart"] = plots.plot_comparison(table, charts / "algorithm_comparison.png", synthetic)
    sizes = {run.display_name: run.result.labels for run in runs.values()}
    paths["size_chart"] = plots.plot_cluster_sizes(sizes, charts / "cluster_sizes.png", synthetic)
    parts = ["# Evaluation report", ""]
    parts += [f"> **{note}**\n>" for note in data_notes(table, synthetic)]
    parts += ["", "## Results from this run", "", to_markdown(table[["display_name", *METRICS]]), ""]
    parts += [
        "- V-measure, homogeneity, completeness and adjusted Rand compare with manual labels; n/a means there are none.",
        "- Compare algorithms on `silhouette_semantic`. `silhouette_native` uses each algorithm's own distance.",
        "- V-measure tends to rise with the number of clusters; adjusted Rand corrects for chance.",
        "",
    ]
    if sweep is not None:
        paths["sweep"] = folder / "parameter_sweep.csv"
        sweep.to_csv(paths["sweep"], index=False)
        metric = "v_measure" if sweep["v_measure"].notna().any() else "silhouette_semantic"
        paths["sweep_chart"] = plots.plot_sweep(sweep, metric, charts / "parameter_sweep.png", synthetic)
        best = sweep.sort_values(metric, ascending=False).head(10)
        parts += [
            "## Alpha and cap sweep",
            "",
            f"Ten best by {plots.METRIC_NAMES[metric]}:",
            "",
            to_markdown(best[["version", "alpha", "cap", "n_clusters", "v_measure", "adjusted_rand", "silhouette_semantic"]]),
            "",
            "Choosing parameters and quoting the score on the same labels overstates performance. Tune on some chapters and report on others.",
            "",
        ]
    parts += ["## Historical results", "", f"{SOURCE}", "", to_markdown(historical_table()), ""]
    paths["report"].write_text("\n".join(parts), encoding="utf-8")
    return paths
