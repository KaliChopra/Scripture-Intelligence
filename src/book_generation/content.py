"""Turn a verse table into sections. Shared by the Word and PDF writers."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.book_generation.book_config import BOOK_FIELDS, BookConfig
from src.data_processing.preprocessing import normalize_sanskrit
from src.data_processing.schema import is_synthetic


@dataclass
class Entry:
    """One verse. ``number`` is what the chosen numbering prints; ``reference`` is always full."""

    number: str
    reference: str
    blocks: list[tuple[str, str]]  # (field, text)
    tag: str = ""


@dataclass
class Section:
    title: str
    level: int
    entries: list[Entry] = field(default_factory=list)


@dataclass
class Book:
    title: str
    subtitle: str
    sections: list[Section]
    notice: str = ""

    @property
    def verse_count(self) -> int:
        return sum(len(s.entries) for s in self.sections)


def select_verses(df: pd.DataFrame, book: BookConfig) -> pd.DataFrame:
    for column, wanted in (("scripture_name", book.scriptures), ("chapter_number", book.chapters), ("theme", book.themes)):
        if wanted:
            if column not in df:
                raise ValueError("Run clustering before choosing verses by theme.")
            df = df[df[column].isin(wanted)]
    if df.empty:
        raise ValueError("No verses match the chosen scriptures, chapters and themes.")
    return df


def build_book(df: pd.DataFrame, book: BookConfig) -> Book:
    df = select_verses(df, book)
    several = df["scripture_name"].nunique() > 1
    counter = 0

    def entry(row: dict) -> Entry:
        nonlocal counter
        counter += 1
        place = f"{row['chapter_number']}.{row['verse_label']}"
        # Under a theme, verses of several texts sit side by side, so name the text too.
        full = f"{row['scripture_name']} {place}" if several and book.organize_by == "theme" else place
        number = {"chapter_verse": full, "verse": str(row["verse_label"]), "sequential": str(counter), "none": ""}[book.verse_numbering]
        blocks = []
        for name in BOOK_FIELDS:  # fixed reading order
            text = str(row.get(name) or "").strip()
            if name in book.fields and text:
                blocks.append((name, normalize_sanskrit(text) if name == "sanskrit_shloka" else text))
        if "english_translation" in book.fields and row.get("translation_author"):
            blocks = [(n, f"{t} ({row['translation_author']})" if n == "english_translation" else t) for n, t in blocks]
        tag = " / ".join(filter(None, [row.get("theme"), row.get("subtheme")])) if book.show_theme_tags else ""
        return Entry(number, f"{row['scripture_name']} {place}", blocks, tag or "")

    sections: list[Section] = []
    if book.organize_by == "theme":
        if "theme" not in df or not (df["theme"].fillna("") != "").any():
            raise ValueError("Run clustering before organising a book by theme.")
        keys = ["theme_id", "subtheme_id"]
        for _, theme_rows in df.sort_values([*keys, "scripture_name", "verse_position"], kind="stable").groupby("theme_id"):
            sections.append(Section(str(theme_rows["theme"].iloc[0]), 1))
            for _, rows in theme_rows.groupby("subtheme_id"):
                sections.append(Section(str(rows["subtheme"].iloc[0]), 2, [entry(r) for r in rows.to_dict("records")]))
    else:
        for scripture, part in df.groupby("scripture_name", sort=False):
            for chapter, rows in part.sort_values("verse_position").groupby("chapter_number"):
                title = f"{scripture}: Chapter {chapter}" if several else f"Chapter {chapter}"
                sections.append(Section(title, 1, [entry(r) for r in rows.to_dict("records")]))
    notice = ""
    if df["scripture_name"].map(is_synthetic).any():
        notice = "Sample output. Contains synthetic test records that are not scripture."
    subtitle = book.subtitle or ("" if several else str(df["scripture_name"].iloc[0]))
    return Book(book.title, subtitle, sections, notice)
