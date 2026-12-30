"""Find font files for the PDF writer.

Mangal and Kokila belong to Microsoft and may not be redistributed, and Samyak is
not bundled. If a chosen font is not on the computer, PDFs use the bundled Noto
fonts (SIL Open Font License) and a warning says so. Word files store only the
font's name, so the reader's computer needs the font.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont, TTLibError

logger = logging.getLogger(__name__)
FALLBACK = {"latin": "Noto Serif", "devanagari": "Noto Serif Devanagari"}
DEVANAGARI_FONTS = ["Mangal", "Kokila", "Samyak Devanagari", "Noto Serif Devanagari"]
_SYNONYMS = {"samyak": "samyak devanagari"}
# One letter each font must have for its job.
_PROBE = {"latin": (0x41, 0x1E63), "devanagari": (0x0915, 0x094D)}


@dataclass
class FontFace:
    family: str
    regular: Path
    bold: Path
    substituted_for: str | None = None


def system_font_folders() -> list[Path]:
    home = Path.home()
    if sys.platform == "win32":
        folders = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts", home / "AppData/Local/Microsoft/Windows/Fonts"]
    elif sys.platform == "darwin":
        folders = [Path("/System/Library/Fonts"), Path("/Library/Fonts"), home / "Library/Fonts"]
    else:
        folders = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".fonts", home / ".local/share/fonts"]
    return [f for f in folders if f.is_dir()]


@lru_cache(maxsize=8)
def _index(folders: tuple[Path, ...]) -> dict[tuple[str, bool], Path]:
    """(family in lower case, is bold) -> file, for upright TrueType/OpenType fonts."""
    found: dict[tuple[str, bool], Path] = {}
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in (".ttf", ".otf"):
                continue
            try:
                with TTFont(path, lazy=True) as font:
                    names = {str(font["name"].getDebugName(i)).lower() for i in (1, 16) if font["name"].getDebugName(i)}
                    style = str(font["name"].getDebugName(17) or font["name"].getDebugName(2) or "").lower()
            except (TTLibError, OSError, KeyError, AssertionError):
                continue
            if style in ("regular", "bold", "normal", "book", "roman"):
                for name in names:
                    found.setdefault((name, style == "bold"), path)
    return found


def _supports(path: Path, script: str) -> bool:
    with TTFont(path, lazy=True) as font:
        table = font.getBestCmap() or {}
        return all(code in table for code in _PROBE[script])


def find_font(family: str, script: str, bundled: Path, extra: tuple[Path, ...] = ()) -> FontFace:
    """The requested family if it is installed and covers ``script``, else the bundled one."""
    key = _SYNONYMS.get(family.strip().lower(), family.strip().lower())
    # The bundled folder is looked at first and is quick; system folders only if needed.
    for folders in ((bundled, *extra), tuple(system_font_folders())):
        index = _index(folders)
        regular = index.get((key, False))
        if regular and _supports(regular, script):
            return FontFace(family, regular, index.get((key, True), regular))
    fallback = FALLBACK[script]
    index = _index((bundled,))
    if (fallback.lower(), False) not in index:
        raise FileNotFoundError(f"The bundled font '{fallback}' is missing from {bundled}")
    logger.warning("Font '%s' is not installed (or lacks %s letters); the PDF uses '%s'.", family, script, fallback)
    regular = index[(fallback.lower(), False)]
    return FontFace(fallback, regular, index.get((fallback.lower(), True), regular), substituted_for=family)
