"""YAML configuration with dotted lookups and repository-relative paths."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


class Config:
    """Nested settings. ``cfg.get("a.b")`` reads, ``cfg.with_overrides({...})`` copies."""

    def __init__(self, data: dict[str, Any], root: Path = ROOT):
        self.data = data
        self.root = Path(root)

    def get(self, key: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def with_overrides(self, overrides: dict[str, Any]) -> Config:
        """Return a copy with dotted-key overrides; ``None`` values are skipped."""
        data = copy.deepcopy(self.data)
        for key, value in overrides.items():
            if value is None:
                continue
            *parents, leaf = key.split(".")
            node = data
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        return Config(data, self.root)

    def resolve(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        return path if path.is_absolute() else self.root / path

    def path(self, name: str) -> Path:
        return self.resolve(self.get(f"paths.{name}"))

    def output_dir(self, name: str) -> Path:
        folder = self.path("outputs") / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def seed(self) -> int:
        return int(self.get("project.random_seed", 42))


def load_config(
    config_file: str | Path | None = None,
    model_file: str | Path | None = None,
    root: Path = ROOT,
) -> Config:
    """Merge config.yaml, model_config.yaml (under ``model_config``) and the environment."""
    load_dotenv(root / ".env")
    config_file = Path(config_file or root / "configs" / "config.yaml")
    model_file = Path(model_file or root / "configs" / "model_config.yaml")
    data = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    data["model_config"] = yaml.safe_load(model_file.read_text(encoding="utf-8")) or {}
    dataset = os.environ.get("SCRIPTURE_DATASET", "").strip()
    if dataset:
        data.setdefault("paths", {})["dataset"] = dataset
    return Config(data, root)
