"""One call to write a book in Word, PDF or both."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.book_generation.book_config import BookConfig
from src.book_generation.content import build_book
from src.book_generation.docx_generator import generate_docx
from src.book_generation.pdf_generator import generate_pdf
from src.utils.config import Config


def generate_books(
    df: pd.DataFrame,
    book_config: BookConfig,
    config: Config,
    formats: Sequence[str] = ("docx", "pdf"),
    folder: Path | None = None,
    name: str | None = None,
) -> dict[str, Path]:
    unknown = set(formats) - {"docx", "pdf"}
    if unknown:
        raise ValueError(f"Unknown book format(s): {', '.join(sorted(unknown))}")
    book = build_book(df, book_config)
    folder = Path(folder) if folder else config.output_dir("generated_books")
    stem = re.sub(r"[^\w-]+", "_", name or book_config.title).strip("_") or "book"
    paths = {}
    if "docx" in formats:
        paths["docx"] = generate_docx(book, book_config, folder / f"{stem}.docx")
    if "pdf" in formats:
        paths["pdf"] = generate_pdf(book, book_config, folder / f"{stem}.pdf", config.path("fonts"))
    return paths
