import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src.clustering.base import relabel_by_first_appearance
from src.clustering.hierarchical_clustering import discover_hierarchy, representative_indices
from src.clustering.runner import ALGORITHMS, run_algorithm, save_run


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_runs_alone(algorithm, config, verses, generator):
    if algorithm == "kmeans_word2vec":
        pytest.importorskip("gensim")
    run = run_algorithm(algorithm, verses, config, generator)
    assert len(run.result.labels) == len(verses) and run.result.n_clusters >= 2
    again = run_algorithm(algorithm, verses, config, generator)
    np.testing.assert_array_equal(run.result.labels, again.result.labels)
    save_run(run, verses, config)
    saved = pd.read_csv(config.output_dir("clusters") / f"{algorithm}_assignments.csv")
    assert saved["verse_id"].tolist() == verses["verse_id"].tolist()
    assert saved["cluster_id"].tolist() == run.result.labels.tolist()


def test_fixed_cluster_count_and_bad_input(config, verses, generator):
    fixed = config.with_overrides({"clustering.n_clusters": 7})
    assert run_algorithm("chrono_semantic", verses, fixed, generator).result.n_clusters == 7
    with pytest.raises(ValueError):
        run_algorithm("kmeans_tfidf", verses, config.with_overrides({"clustering.n_clusters": 999}), generator)
    with pytest.raises(ValueError):
        run_algorithm("magic", verses, config, generator)


def test_clusters_relate_to_the_planted_themes(config, verses, generator):
    run = run_algorithm("chrono_semantic", verses, config, generator)
    assert adjusted_rand_score(verses["manual_theme"], run.result.labels) > 0.3


def test_relabelling():
    assert relabel_by_first_appearance(np.array([5, -1, 2, 5])).tolist() == [0, -1, 1, 0]


def points(n=30):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, 3))
    return np.linalg.norm(x[:, None] - x[None], axis=2)


def test_subthemes_nest_inside_themes():
    result = discover_hierarchy(points(), n_themes=5, subtheme_ratio=0.6)
    assert result.n_themes == 5 and result.n_subthemes >= 5
    by_height = discover_hierarchy(points(), theme_threshold=result.theme_height, subtheme_threshold=result.subtheme_height)
    np.testing.assert_array_equal(by_height.themes, result.themes)
    np.testing.assert_array_equal(by_height.subthemes, result.subthemes)
    with pytest.raises(ValueError):
        discover_hierarchy(points(), theme_threshold=1, subtheme_threshold=2)


def test_representatives_are_central():
    matrix = np.abs(np.subtract.outer([0, 1, 2, 10], [0, 1, 2, 10])).astype(float)
    assert representative_indices(matrix, np.arange(4), 1) == [1] or representative_indices(matrix, np.arange(4), 1) == [2]


def test_theme_outputs(config, verses, generator):
    from src.pipeline import attach_saved_themes, discover_themes

    themes = discover_themes(verses, config, generator)
    folder = config.output_dir("clusters")
    tree = json.loads((folder / "theme_hierarchy.json").read_text(encoding="utf-8"))
    listed = [v for s in tree for t in s["themes"] for u in t["subthemes"] for v in u["verses"]]
    assert sorted(listed) == sorted(verses["verse_id"])
    assert (config.output_dir("visualizations") / "dendrogram.png").stat().st_size > 5000
    restored = attach_saved_themes(verses, config)
    assert restored["theme"].tolist() == themes.verses["theme"].tolist()
    assert "theme" not in attach_saved_themes(verses.head(10), config)
