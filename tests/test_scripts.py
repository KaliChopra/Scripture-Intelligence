"""Runs the documented commands as a user would, against a temporary folder."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run(workbook, tmp_path):
    settings = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    settings["paths"].update(dataset=str(workbook), outputs=str(tmp_path / "out"))
    settings["embeddings"]["contextual_backend"] = "lsa"
    file = tmp_path / "config.yaml"
    file.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")

    def call(script, *arguments, ok=True):
        command = [sys.executable, str(ROOT / "scripts" / script), *arguments, "--config", str(file)]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, timeout=300)
        assert (done.returncode == 0) == ok, done.stdout + done.stderr
        return done.stdout + done.stderr

    call.out = tmp_path / "out"
    return call


def test_pipeline_and_follow_up_commands(run):
    run("run_pipeline.py", "--no-sweep")
    assert {p.suffix for p in (run.out / "generated_books").iterdir()} == {".docx", ".pdf"}
    assert "Theme:" in run("search_verses.py", "fear", "--top-k", "2")
    run("generate_book.py", "--template", "pocket", "--formats", "docx", "--title", "Small")
    assert (run.out / "generated_books" / "Small.docx").exists()


def test_single_steps(run, workbook, tmp_path):
    assert "unique_verses: 70" in run("preprocess_data.py")
    run("generate_embeddings.py", "--models", "tfidf")
    assert "7 clusters" in run("run_clustering.py", "--algorithm", "chrono_semantic", "--n-clusters", "7", "--alpha", "0.6")
    target = tmp_path / "imported.xlsx"
    run("generate_input_excel.py", "--import-from", str(workbook), "--output", str(target))
    assert "already holds 70 records" in run("generate_input_excel.py", "--output", str(target), ok=False)


def test_errors_are_one_line(run):
    message = run("preprocess_data.py", "--input", "missing.xlsx", ok=False)
    assert message.strip().splitlines()[-1].startswith("Error:") and "Traceback" not in message
