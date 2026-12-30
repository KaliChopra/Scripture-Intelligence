"""The steps shared by the command-line scripts, notebooks and dashboard."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from src.cluster_labeling.labeler import attach_labels, label_names, save_labels, suggest_labels
from src.cluster_labeling.llm_labeler import LLMLabeler
from src.clustering.chronological_semantic import build_combined_distance
from src.clustering.hierarchical_clustering import (
    ThemeHierarchy,
    assignment_table,
    discover_hierarchy,
    plot_dendrogram,
    save_hierarchy,
)
from src.clustering.runner import chrono_options
from src.data_processing.excel_loader import LoadReport, export_dataset, load_dataset, verse_level
from src.data_processing.preprocessing import preprocess_dataframe
from src.data_processing.schema import COLUMN_NAMES, is_synthetic
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.sanskrit.sandhi_vicheda import build_segmenter
from src.utils.config import Config
from src.utils.runtime import write_json

logger = logging.getLogger(__name__)


@dataclass
class ThemeResult:
    hierarchy: ThemeHierarchy
    labels: pd.DataFrame
    verses: pd.DataFrame  # the input table with theme and subtheme columns
    embedding_label: str


def prepare(
    config: Config, source: str | Path | BinaryIO | None = None, sheet: str | None = None, default_scripture: str | None = None
) -> tuple[LoadReport, pd.DataFrame]:
    """Load, validate and clean. Returns the load report and one prepared row per verse."""
    report = load_dataset(source or config.path("dataset"), config, sheet, default_scripture)
    if report.records.empty:
        raise ValueError("Every row was rejected. Check the reported issues.")
    return report, preprocess_dataframe(verse_level(report.records, config), build_segmenter(config))


def dataset_is_synthetic(df: pd.DataFrame) -> bool:
    return bool(df["scripture_name"].map(is_synthetic).any())


def save_prepared(report: LoadReport, df: pd.DataFrame, config: Config) -> dict[str, Path]:
    """Cleaned records (all translators), prepared verses and the issue list."""
    folder = config.output_dir("processed")
    write_json(folder / "summary.json", report.summary)
    return {
        "cleaned": export_dataset(report.records[COLUMN_NAMES], folder / "cleaned_dataset.xlsx", report.issues),
        "prepared": export_dataset(df, folder / "prepared_verses.csv"),
    }


def discover_themes(
    df: pd.DataFrame, config: Config, generator: EmbeddingGenerator, save: bool = True, use_llm: bool = True
) -> ThemeResult:
    """Hierarchy on the improved chronological-semantic distance, then label suggestions."""
    embedding = generator.generate(df, "contextual")
    distances = build_combined_distance(
        embedding.vectors, df["verse_position"].to_numpy(), df["scripture_name"].to_numpy(), version="improved", **chrono_options(config)
    )
    h = config.get("hierarchy")
    hierarchy = discover_hierarchy(
        distances,
        h["n_themes"],
        tuple(config.get("clustering.n_clusters_range")),
        h["theme_threshold"],
        h["subtheme_threshold"],
        h["subtheme_ratio"],
        config.get("clustering.chrono_semantic.linkage"),
    )
    labels = suggest_labels(df, hierarchy, embedding.vectors, config, LLMLabeler.from_config(config) if use_llm else None)
    folder = config.output_dir("clusters")
    if save:
        labels, review = save_labels(labels, folder)
        logger.info("Label suggestions to review: %s", review)
    else:
        labels = labels.assign(label=labels["suggested_label"])
    names, assignments = label_names(labels), assignment_table(df, hierarchy)
    verses = attach_labels(df, assignments, names)
    if save:
        save_hierarchy(df, assignments, folder, names)
        export_dataset(verses[[*COLUMN_NAMES, "theme", "subtheme"]], folder / "clustered_dataset.xlsx")
        # Verses of the first text show as 2.47; those of other texts carry their code.
        first = df["scripture_name"].iloc[0]
        leaves = [
            f"{'' if r.scripture_name == first else r.verse_id.split('_')[0] + ' '}{r.chapter_number}.{r.verse_label}"
            for r in df.itertuples()
        ]
        plot_dendrogram(hierarchy, leaves, config.output_dir("visualizations") / "dendrogram.png", dataset_is_synthetic(df))
    return ThemeResult(hierarchy, labels, verses, embedding.label)


def attach_saved_themes(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Add themes from the last clustering run, if it covered exactly these verses."""
    folder = config.output_dir("clusters")
    assignments, labels = folder / "theme_assignments.csv", folder / "theme_labels.csv"
    if not (assignments.exists() and labels.exists()):
        return df
    table = pd.read_csv(assignments)
    if set(table["verse_id"]) != set(df["verse_id"]):
        logger.warning("Saved themes are for a different set of verses; run scripts/run_clustering.py again.")
        return df
    return attach_labels(df, table, label_names(pd.read_csv(labels, keep_default_na=False)))
