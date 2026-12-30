"""Text cleaning. Sanskrit and English are handled by separate functions.

``normalize_sanskrit`` is safe for display: same letters, tidier spacing.
``sanskrit_for_nlp`` goes further (drops punctuation, digits, accents, joiners)
and is used only for models. The original column is never modified.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable

import pandas as pd

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_INVISIBLE = re.compile("[\u200b\u2060\ufeff\u00ad]")
_JOINERS = re.compile("[\u200c\u200d]")
_VEDIC = re.compile("[\u0951-\u0954\u1cd0-\u1cff\ua8e0-\ua8f1]")
_DANDA_RUN = re.compile(r"[|।॥](?:\s*[|।॥])*")
# A verse reference between or after double dandas: ॥ २-४७ ॥, ||2.47||
_VERSE_MARK = re.compile(r"॥\s*[0-9०-९]+(?:\s*[-.:–/]\s*[0-9०-९]+)*\s*(?:॥|$)")

# --------------------------------------------------------------------------- Sanskrit


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI.search(text or ""))


def _danda(match: re.Match[str]) -> str:
    marks = re.sub(r"\s", "", match.group())
    strokes = sum(2 if mark == "॥" else 1 for mark in marks)
    return "॥" if strokes >= 2 else "।"


def normalize_sanskrit(text: str) -> str:
    """NFC, no stray invisible characters, uniform dandas and spacing. Keeps line breaks."""
    text = unicodedata.normalize("NFC", text or "")
    text = _INVISIBLE.sub("", text).replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = []
    for line in text.split("\n"):
        line = _DANDA_RUN.sub(_danda, line)
        line = re.sub(r"\s*([।॥])\s*", r" \1 ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def sanskrit_for_nlp(text: str) -> str:
    """Space-separated Devanagari words only. The avagraha (ऽ) is kept."""
    text = normalize_sanskrit(text)
    text = _VERSE_MARK.sub(" ", text)
    text = _JOINERS.sub("", _VEDIC.sub("", text))
    text = re.sub(r"[।॥॰०-९]", " ", text)
    text = re.sub(r"[^\u0900-\u097F]+", " ", text)
    return " ".join(text.split())


# --------------------------------------------------------------------------- English

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " ", "\u2026": "..."})
_LEADING_REF = re.compile(r"^\s*(?:\|\|\s*)?\d{1,2}\s*[.:]\s*\d{1,3}(?:\s*[-–]\s*\d{1,3})?\s*(?:\|\||[.:)])?\s+")


def clean_english(text: str) -> str:
    """Strip markup, leading verse numbers and odd spacing; keep diacritics such as ā, ṛ, ṣ."""
    text = html.unescape(text or "")
    text = re.sub(r"<[a-zA-Z/][^>]*>", " ", text)
    text = unicodedata.normalize("NFC", text).translate(_QUOTES)
    text = _INVISIBLE.sub("", text)
    text = _LEADING_REF.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([,.;:!?])", r"\1", text).strip()


# --------------------------------------------------------------------------- Dataset


def find_similar_sanskrit(df: pd.DataFrame) -> pd.DataFrame:
    """Verses whose Sanskrit is identical after cleaning but whose references differ.

    Scriptures do repeat verses, so these are reported, not removed.
    """
    keys = df["sanskrit_shloka"].fillna("").map(sanskrit_for_nlp)
    work = df.assign(_key=keys)[keys.str.len() > 0].drop_duplicates("verse_id")
    repeated = work[work.duplicated("_key", keep=False)]
    return repeated.sort_values("_key")[["verse_id", "sanskrit_shloka"]].reset_index(drop=True)


def preprocess_dataframe(df: pd.DataFrame, segmenter: Callable[[list[str]], list[str]] | None = None) -> pd.DataFrame:
    """Add model-ready columns next to the untouched source columns.

    ``segmenter`` takes and returns a list of texts (see ``src.sanskrit``); its
    output goes to ``sanskrit_segmented``, separate from the original.
    """
    out = df.copy()
    out["sanskrit_normalized"] = out["sanskrit_shloka"].map(normalize_sanskrit)
    out["sanskrit_nlp"] = out["sanskrit_shloka"].map(sanskrit_for_nlp)
    out["sanskrit_segmented"] = segmenter(out["sanskrit_nlp"].tolist()) if segmenter else out["sanskrit_nlp"]
    for source, target in (
        ("english_translation", "translation_clean"),
        ("verse_meaning", "meaning_clean"),
        ("commentary", "commentary_clean"),
    ):
        out[target] = out[source].map(clean_english)
    out["text_english"] = (out["translation_clean"] + " " + out["meaning_clean"]).str.strip()
    out["text_sanskrit"] = out["sanskrit_segmented"]
    out["text_combined"] = (out["text_sanskrit"] + " " + out["text_english"]).str.strip()
    return out
