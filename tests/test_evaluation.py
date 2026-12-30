import json

import numpy as np
import pytest

from src.evaluation.historical import historical_table
from src.evaluation.metrics import evaluate, external_metrics, internal_metrics, load_ground_truth
from src.evaluation.reports import compare_algorithms, parameter_sweep, write_evaluation_report


def test_external_metrics():
    perfect = external_metrics(["a", "a", "b", "b"], np.array([1, 1, 0, 0]))
    assert perfect["v_measure"] == perfect["adjusted_rand"] == pytest.approx(1)
    split = external_metrics(["a", "a", "b", "b"], np.array([0, 1, 2, 3]))
    assert split["homogeneity"] == pytest.approx(1) and split["completeness"] == pytest.approx(0.5)


def test_blank_labels_and_noise():
    truth, labels = ["a", "", "b", "b"], np.array([0, 1, 1, -1])
    assert external_metrics(truth, labels)["labelled_verses"] == 3
    assert external_metrics(truth, labels, "exclude")["labelled_verses"] == 2
    assert external_metrics(["", ""], np.array([0, 1]))["v_measure"] is None


def test_silhouette_edge_cases():
    x = np.array([0.0, 0.1, 5.0, 5.1])
    distances = np.abs(x[:, None] - x[None])
    assert internal_metrics(distances, np.array([0, 0, 1, 1])) > 0.9
    assert internal_metrics(distances, np.zeros(4, int)) is None
    assert internal_metrics(distances, np.arange(4)) is None
    scores = evaluate(np.array([0, 0, 1, 1]), distances, distances, np.c_[x, x], ["a", "a", "b", "b"])
    assert scores["davies_bouldin"] < 0.1 and scores["v_measure"] == pytest.approx(1)


def test_ground_truth_file_wins(config, verses, tmp_path):
    path = tmp_path / "labels.csv"
    name = verses["scripture_name"].iloc[0]
    path.write_text(
        f"# note\nscripture_name,chapter_number,verse_number,theme_label\n{name},1,1,Chosen\n{name},1,999,Lost\n", encoding="utf-8"
    )
    truth = load_ground_truth(verses, config.with_overrides({"paths.ground_truth": str(path)}))
    assert truth[0] == "Chosen" and truth[1] == verses["manual_theme"].iloc[1]


def test_report(config, verses, generator):
    table, runs = compare_algorithms(verses, config, generator, ["kmeans_tfidf", "hdbscan_bert", "chrono_semantic"])
    sweep = parameter_sweep(verses, config, generator, alphas=[0.0, 0.7, 1.0], caps=[6])
    assert len(sweep) == 6 and set(sweep["version"]) == {"initial", "improved"}
    paths = write_evaluation_report(config, table, runs, sweep, synthetic=True)
    text = paths["report"].read_text(encoding="utf-8")
    assert "SYNTHETIC" in text and "not reproduced" in text
    assert all(paths[k].stat().st_size > 1000 for k in ("comparison_chart", "size_chart", "sweep_chart"))
    log = (config.output_dir("evaluations") / "experiment_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 3 and json.loads(log[0])["seed"] == config.seed


def test_report_without_labels(config, verses, generator):
    unlabelled = verses.assign(manual_theme="")
    table, runs = compare_algorithms(unlabelled, config, generator, ["chrono_semantic"])
    assert table["v_measure"].isna().all() and table["silhouette_semantic"].notna().all()
    write_evaluation_report(config, table, runs, None, synthetic=False)


def test_historical_results_are_complete():
    assert len(historical_table()) == 9
