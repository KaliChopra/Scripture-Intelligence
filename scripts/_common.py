"""Shared command-line plumbing: import path, options and friendly errors."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import Config, load_config  # noqa: E402
from src.utils.runtime import set_seed, setup_logging  # noqa: E402

for stream in (sys.stdout, sys.stderr):  # Devanagari on Windows consoles
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def parser(description: str, data: bool = True) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", help="alternative config.yaml")
    if data:
        result.add_argument("--input", help="Excel workbook (default: paths.dataset in the configuration)")
        result.add_argument("--sheet", help="sheet name (default: chosen automatically)")
        result.add_argument("--scripture", help="scripture name for workbooks without that column")
        result.add_argument("--chapters", nargs="+", type=int, help="limit to these chapters, e.g. 2 3")
    return result


def number_or_auto(value: str) -> int | str:
    return value if value == "auto" else int(value)


def configure(args: argparse.Namespace, **overrides) -> Config:
    config = load_config(args.config)
    overrides["data.chapters"] = getattr(args, "chapters", None)
    if getattr(args, "input", None):
        overrides["paths.dataset"] = str(Path(args.input).expanduser().resolve())
    config = config.with_overrides(overrides)
    setup_logging(config.get("project.log_level", "INFO"))
    set_seed(config.seed)
    return config


def load(args: argparse.Namespace, config: Config):
    from src.pipeline import prepare

    return prepare(config, sheet=args.sheet, default_scripture=args.scripture)


def run(main: Callable[[], None]) -> None:
    """Show expected problems as one line, not a traceback."""
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        sys.exit(f"Error: {error}")
