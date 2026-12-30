"""Run any algorithm by name on a prepared dataset and save what it produced."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import pandas as pd

from src.clustering.agglomerative import agglomerative_clustering
from src.clustering.base import ClusteringResult
from src.clustering.chronological_semantic import chronological_semantic_clustering
from src.clustering.hdbscan_clustering import hdbscan_clustering
from src.clustering.kmeans import kmeans_clustering
from src.embeddings.embedding_generator import EmbeddingGenerator, EmbeddingResult
from src.utils.config import Config
from src.utils.runtime import set_seed, write_json

logger = logging.getLogger(__name__)

# key: (method, embedding, display template)
ALGORITHMS: dict[str, tuple[str, str, str]] = {
    "kmeans_tfidf": ("kmeans", "tfidf", "KMeans + {}"),
    "kmeans_word2vec": ("kmeans", "word2vec", "KMeans + {}"),
    "kmeans_bert": ("kmeans", "contextual", "KMeans + {}"),
    "agglomerative_bert": ("agglomerative", "contextual", "Agglomerative + {}"),
    "hdbscan_bert": ("hdbscan", "contextual", "HDBSCAN + {}"),
    "chrono_semantic_initial": ("chrono_initial", "contextual", "Chronological-semantic, initial + {}"),
    "chrono_semantic": ("chrono_improved", "contextual", "Chronological-semantic, improved + {}"),
}
ID_COLUMNS = ["verse_id", "scripture_name", "chapter_number", "verse_label", "verse_position"]


@dataclass
class ExperimentRun:
    algorithm: str
    display_name: str
    result: ClusteringResult
    embedding: EmbeddingResult
    seconds: float


def chrono_options(config: Config) -> dict:
    s = config.get("clustering.chrono_semantic")
    return {
        "alpha": float(s["alpha"]),
        "cap": float(s["chronological_cap"]),
        "normalization": s["normalization"],
        "cross_scripture": s["cross_scripture"],
    }


def run_algorithm(
    algorithm: str, df: pd.DataFrame, config: Config, generator: EmbeddingGenerator, embedding: str | None = None
) -> ExperimentRun:
    """Cluster ``df`` with one algorithm. ``embedding`` replaces the usual backend."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from: {', '.join(ALGORITHMS)}")
    method, default_embedding, template = ALGORITHMS[algorithm]
    vectors = generator.generate(df, embedding or default_embedding)
    set_seed(config.seed)
    counts = {"n_clusters": config.get("clustering.n_clusters", "auto"), "bounds": tuple(config.get("clustering.n_clusters_range"))}
    started = time.perf_counter()
    if method == "kmeans":
        result = kmeans_clustering(vectors.vectors, **counts, n_init=config.get("clustering.kmeans.n_init", 10), seed=config.seed)
    elif method == "agglomerative":
        result = agglomerative_clustering(vectors.vectors, **counts, linkage=config.get("clustering.agglomerative.linkage"))
    elif method == "hdbscan":
        result = hdbscan_clustering(vectors.vectors, **config.get("clustering.hdbscan"))
    else:
        options = chrono_options(config)
        if method == "chrono_initial":  # this version has no cap or scaling
            options.pop("cap")
            options.pop("normalization")
        result = chronological_semantic_clustering(
            vectors.vectors,
            df["verse_position"].to_numpy(),
            df["scripture_name"].to_numpy(),
            version=method.removeprefix("chrono_"),
            linkage=config.get("clustering.chrono_semantic.linkage"),
            **counts,
            **options,
        )
    run = ExperimentRun(algorithm, template.format(vectors.label), result, vectors, time.perf_counter() - started)
    logger.info("%s: %d clusters, %d noise", run.display_name, result.n_clusters, result.n_noise)
    return run


def save_run(run: ExperimentRun, df: pd.DataFrame, config: Config) -> None:
    """Write verse assignments (CSV) and run details (JSON) to outputs/clusters."""
    folder = config.output_dir("clusters")
    table = df[ID_COLUMNS].assign(cluster_id=run.result.labels)
    table.to_csv(folder / f"{run.algorithm}_assignments.csv", index=False, encoding="utf-8-sig")
    write_json(folder / f"{run.algorithm}_run.json", describe_run(run))


def describe_run(run: ExperimentRun) -> dict:
    return {
        "algorithm": run.algorithm,
        "display_name": run.display_name,
        "params": run.result.params,
        "n_clusters": run.result.n_clusters,
        "n_noise": run.result.n_noise,
        "n_verses": len(run.result.labels),
        "embedding_requested": run.embedding.requested,
        "embedding_used": run.embedding.backend.name,
        "embedding_model": run.embedding.backend.settings.get("model_name"),
        "fallback_reason": run.embedding.fallback_reason,
        "text_source": run.embedding.text_source,
        "seconds": round(run.seconds, 3),
    }
