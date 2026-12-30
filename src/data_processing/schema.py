"""Workbook columns, header aliases and scripture registry."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SYNTHETIC_PREFIX = "SYNTHETIC"
DATASET_SHEET = "Dataset"
SAMPLE_SHEET = "Sample_Data"

# name: (width, description, required)
COLUMNS: dict[str, tuple[int, str, str]] = {
    "scripture_name": (24, "Name of the text, e.g. Bhagavad Gita. Use one spelling throughout.", "Required"),
    "chapter_number": (18, "Chapter as a whole number. Use 1 for texts without chapters.", "Required"),
    "verse_number": (18, "Verse as a whole number. A range such as 4-6 is accepted when a translation covers verses together.", "Required"),
    "verse_id": (20, "Leave blank: generated as CODE_chapter_verse, e.g. BG_02_047.", "Generated"),
    "sanskrit_shloka": (
        52,
        "The verse in Unicode Devanagari. Text typed in legacy fonts such as Kruti Dev must be converted first.",
        "Required",
    ),
    "transliteration": (44, "Roman transliteration (IAST recommended). Diacritics are preserved.", "Optional"),
    "english_translation": (52, "English translation. One row per translator if you have several.", "Recommended"),
    "translation_author": (22, "Translator's name. Rows sharing a verse are told apart by this.", "Recommended"),
    "verse_meaning": (52, "Plain-language meaning of the verse.", "Recommended"),
    "commentary": (60, "Commentary text.", "Optional"),
    "manual_theme": (22, "Human-assigned theme. This is the ground truth for V-measure. Never fill it from model output.", "Optional"),
    "manual_subtheme": (22, "Human-assigned subtheme.", "Optional"),
    "cluster_id": (14, "Leave blank: filled by the clustering pipeline on export.", "Generated"),
}
COLUMN_NAMES = list(COLUMNS)
TEXT_COLUMNS = [c for c in COLUMN_NAMES if c not in ("chapter_number", "verse_number", "cluster_id")]

ALIASES: dict[str, list[str]] = {
    "scripture_name": ["scripture", "text", "book", "text_name"],
    "chapter_number": ["chapter", "chapter_no", "adhyaya", "ch"],
    "verse_number": ["verse", "verse_no", "shloka_number", "shloka_no", "sloka_number", "sloka_no"],
    "verse_id": ["id"],
    "sanskrit_shloka": ["sanskrit", "shloka", "sloka", "sanskrit_verse", "sanskrit_text", "shlokas"],
    "transliteration": ["iast", "transliterated_text", "roman"],
    "english_translation": ["translation", "english", "eng_translation"],
    "translation_author": ["author", "translator", "translated_by"],
    "verse_meaning": ["meaning", "meanings", "word_meaning", "word_meanings"],
    "commentary": ["commentry", "purport", "explanation"],
    "manual_theme": ["theme", "label", "manual_label"],
    "manual_subtheme": ["subtheme", "sub_theme"],
    "cluster_id": ["cluster"],
}


def header_key(header: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(header).strip().lower()).strip("_")


def canonical_headers(headers: list[Any]) -> dict[Any, str]:
    """Map source headers to schema names. Exact names win over aliases."""
    keys = {header: header_key(header) for header in headers}
    mapping = {header: key for header, key in keys.items() if key in COLUMNS}
    taken = set(mapping.values())
    lookup = {alias: name for name, aliases in ALIASES.items() for alias in aliases}
    for header, key in keys.items():
        name = lookup.get(key)
        if header not in mapping and name and name not in taken:
            mapping[header] = name
            taken.add(name)
    return mapping


@dataclass
class Scripture:
    name: str
    code: str
    verses_per_chapter: list[int] = field(default_factory=list)


class ScriptureRegistry:
    """Known scriptures from the configuration; unknown names get a derived code."""

    def __init__(self, settings: dict[str, Any] | None = None):
        self._known: dict[str, Scripture] = {}
        for name, info in (settings or {}).items():
            entry = Scripture(name, info.get("code") or self._slug(name), list(info.get("verses_per_chapter") or []))
            for alias in [name, *info.get("aliases", [])]:
                self._known[self._slug(alias)] = entry

    @staticmethod
    def _slug(name: str) -> str:
        return re.sub(r"\W+", "_", name.strip()).strip("_").upper()

    def lookup(self, name: str) -> Scripture:
        return self._known.get(self._slug(name)) or Scripture(name.strip(), self._slug(name))


def is_synthetic(scripture_name: Any) -> bool:
    return str(scripture_name).upper().startswith(SYNTHETIC_PREFIX)
