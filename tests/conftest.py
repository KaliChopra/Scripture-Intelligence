"""Shared fixtures. Everything uses synthetic data, no network and no paid API."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.workbook_builder import build_input_workbook  # noqa: E402
from src.embeddings.embedding_generator import EmbeddingGenerator  # noqa: E402
from src.pipeline import prepare  # noqa: E402
from src.utils.config import Config, load_config  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ("SCRIPTURE_DATASET", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def workbook(tmp_path_factory) -> Path:
    return build_input_workbook(tmp_path_factory.mktemp("data") / "input.xlsx")


@pytest.fixture
def config(workbook, tmp_path) -> Config:
    """Project settings with outputs in a temporary folder and the offline LSA backend."""
    return load_config().with_overrides(
        {
            "paths.dataset": str(workbook),
            "paths.outputs": str(tmp_path / "outputs"),
            "paths.ground_truth": str(tmp_path / "none.csv"),
            "embeddings.contextual_backend": "lsa",
        }
    )


@pytest.fixture
def verses(config):
    return prepare(config)[1]


@pytest.fixture
def generator(config) -> EmbeddingGenerator:
    return EmbeddingGenerator(config)
