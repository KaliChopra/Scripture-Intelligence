"""Book layout settings, loaded from a YAML template and overridable field by field."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import Config

PAGE_SIZES_MM = {"A4": (210.0, 297.0), "A5": (148.0, 210.0), "LETTER": (215.9, 279.4)}
BOOK_FIELDS = {
    "sanskrit_shloka": "Sanskrit",
    "transliteration": "Transliteration",
    "english_translation": "Translation",
    "verse_meaning": "Meaning",
    "commentary": "Commentary",
}
NUMBERING = ("chapter_verse", "verse", "sequential", "none")


@dataclass
class BookConfig:
    title: str = "Selected Verses"
    subtitle: str = ""
    page_size: str | list[float] = "A4"
    margins_mm: dict[str, float] = field(default_factory=lambda: {"top": 22, "bottom": 22, "left": 22, "right": 22})
    latin_font: str = "Times New Roman"
    devanagari_font: str = "Mangal"
    font_size: float = 11
    sanskrit_font_size: float = 15
    heading_font_size: float = 20
    line_spacing: float = 1.35
    verse_numbering: str = "chapter_verse"
    organize_by: str = "chapter"
    fields: list[str] = field(default_factory=lambda: list(BOOK_FIELDS))
    show_theme_tags: bool = True
    include_toc: bool = True
    page_break_between_sections: bool = True
    scriptures: list[str] = field(default_factory=list)
    chapters: list[int] = field(default_factory=list)
    themes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        width, height = self.page_mm
        m = self.margins_mm
        if set(m) != {"top", "bottom", "left", "right"} or min(m.values()) < 0:
            raise ValueError("margins_mm needs top, bottom, left and right, none negative")
        if width - m["left"] - m["right"] < 50 or height - m["top"] - m["bottom"] < 60:
            raise ValueError("The margins leave too little room for text on this page size")
        for name in ("font_size", "sanskrit_font_size", "heading_font_size"):
            if not 6 <= getattr(self, name) <= 60:
                raise ValueError(f"{name} must be between 6 and 60 points")
        if not 0.9 <= self.line_spacing <= 3:
            raise ValueError("line_spacing must be between 0.9 and 3")
        if self.verse_numbering not in NUMBERING:
            raise ValueError(f"verse_numbering must be one of {NUMBERING}")
        if self.organize_by not in ("chapter", "theme"):
            raise ValueError("organize_by must be 'chapter' or 'theme'")
        unknown = set(self.fields) - set(BOOK_FIELDS)
        if unknown or not self.fields:
            raise ValueError(f"fields must be chosen from {list(BOOK_FIELDS)}" + (f"; unknown: {sorted(unknown)}" if unknown else ""))

    @property
    def page_mm(self) -> tuple[float, float]:
        if isinstance(self.page_size, str):
            try:
                return PAGE_SIZES_MM[self.page_size.upper()]
            except KeyError:
                raise ValueError(f"page_size must be one of {list(PAGE_SIZES_MM)} or [width_mm, height_mm]") from None
        width, height = self.page_size
        return float(width), float(height)


def available_templates(config: Config) -> dict[str, Path]:
    return {p.stem: p for p in sorted((config.root / "configs" / "book_templates").glob("*.yaml"))}


def load_book_config(config: Config, template: str | None = None, **overrides: Any) -> BookConfig:
    """Template by name or path, with ``None`` overrides ignored."""
    name = template or config.get("book.template", "study")
    path = available_templates(config).get(name) or config.resolve(name)
    if not path.is_file():
        raise ValueError(f"Unknown book template '{name}'. Available: {', '.join(available_templates(config))}")
    settings = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(settings) - {f.name for f in fields(BookConfig)}
    if unknown:
        raise ValueError(f"Unknown book setting(s): {', '.join(sorted(unknown))}")
    return BookConfig(**settings)
