"""Load, validate, de-duplicate and export scripture workbooks."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from src.data_processing.preprocessing import find_similar_sanskrit, has_devanagari, normalize_sanskrit
from src.data_processing.schema import (
    COLUMN_NAMES,
    DATASET_SHEET,
    SAMPLE_SHEET,
    TEXT_COLUMNS,
    ScriptureRegistry,
    canonical_headers,
    is_synthetic,
)
from src.utils.config import Config

logger = logging.getLogger(__name__)
ISSUE_COLUMNS = ["excel_row", "verse", "severity", "check", "message"]
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


class DatasetError(ValueError):
    """The workbook cannot be used at all (no sheet, no usable columns, no rows)."""


@dataclass
class LoadReport:
    """Everything the loader produced. ``records`` keeps one row per verse and translator."""

    records: pd.DataFrame
    issues: pd.DataFrame
    sheet: str
    rows_read: int
    duplicates_removed: int

    @property
    def synthetic(self) -> bool:
        return bool(len(self.records) and self.records["scripture_name"].map(is_synthetic).all())

    @property
    def summary(self) -> dict[str, Any]:
        severity = self.issues["severity"].value_counts()
        return {
            "sheet": self.sheet,
            "rows_read": self.rows_read,
            "rows_kept": len(self.records),
            "unique_verses": int(self.records["verse_id"].nunique()),
            "duplicates_removed": self.duplicates_removed,
            "errors": int(severity.get("error", 0)),
            "warnings": int(severity.get("warning", 0)),
            "synthetic": self.synthetic,
        }


def parse_number(value: Any) -> int | None:
    """Whole number from 3, 3.0, "3", "३" or "Chapter 3"; otherwise None."""
    if value is None or isinstance(value, bool) or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else None
    match = re.fullmatch(r"\D*?(\d+)(?:\.0+)?\D*", str(value).translate(_DIGITS).strip())
    return int(match.group(1)) if match and not str(value).strip().startswith("-") else None


def parse_verse(value: Any) -> tuple[int, int] | None:
    """(first, last) verse. Accepts single numbers and ranges such as "4-6"."""
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-|–|—|to)\s*(\d+)\s*", value.translate(_DIGITS))
        if match:
            first, last = int(match.group(1)), int(match.group(2))
            return (first, last) if 1 <= first <= last else None
    number = parse_number(value)
    return None if number is None else (number, number)


def make_verse_id(code: str, chapter: int, first: int, last: int | None = None) -> str:
    verse_id = f"{code}_{chapter:02d}_{first:03d}"
    return verse_id if last in (None, first) else f"{verse_id}_{last:03d}"


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip()


def _read_sheet(source: str | Path | BinaryIO, sheet: str) -> tuple[pd.DataFrame, str]:
    with pd.ExcelFile(source, engine="openpyxl") as book:
        frames: dict[str, pd.DataFrame] = {}

        def read(name: str) -> pd.DataFrame:
            if name not in frames:
                frames[name] = book.parse(name, dtype=object)
            return frames[name]

        if sheet != "auto":
            if sheet not in book.sheet_names:
                raise DatasetError(f"Sheet '{sheet}' not found. Available: {', '.join(map(str, book.sheet_names))}")
            return read(sheet), sheet
        if DATASET_SHEET in book.sheet_names:
            frame = read(DATASET_SHEET)
            if len(frame.dropna(how="all")):
                return frame, DATASET_SHEET
            if SAMPLE_SHEET in book.sheet_names:
                logger.warning("The '%s' sheet is empty: using SYNTHETIC records from '%s'.", DATASET_SHEET, SAMPLE_SHEET)
                return read(SAMPLE_SHEET), SAMPLE_SHEET
            raise DatasetError(f"The '{DATASET_SHEET}' sheet has no records.")
        # A foreign workbook: take the first sheet that looks like verse data.
        for name in book.sheet_names:
            if "sanskrit_shloka" in canonical_headers(list(read(name).columns)).values():
                return read(name), name
    raise DatasetError("No sheet has a recognisable Sanskrit verse column. See docs/data_dictionary.md for headers.")


def load_dataset(
    source: str | Path | BinaryIO,
    config: Config,
    sheet: str | None = None,
    default_scripture: str | None = None,
) -> LoadReport:
    """Read a workbook and return clean records plus a list of problems.

    Rows with errors are left out of ``records`` and listed in ``issues``; warnings
    are listed but kept. ``default_scripture`` fills the name for single-text
    workbooks that have no such column.
    """
    raw, sheet_name = _read_sheet(source, sheet or config.get("data.sheet", "auto"))
    mapping = canonical_headers(list(raw.columns))
    df = raw.rename(columns=mapping)[list(mapping.values())]
    df["excel_row"] = raw.index + 2
    df = df[~df.drop(columns="excel_row").map(_is_blank).all(axis=1)]
    if default_scripture and "scripture_name" not in df:
        df["scripture_name"] = default_scripture
    required = config.get("data.required_fields")
    absent = [column for column in required if column not in df]
    if absent:
        raise DatasetError(f"Sheet '{sheet_name}' is missing required column(s): {', '.join(absent)}")
    for column in COLUMN_NAMES:
        if column not in df:
            df[column] = None
    if df.empty:
        raise DatasetError(f"Sheet '{sheet_name}' has no records.")

    # Text is only trimmed at the ends here; the shloka itself is not touched.
    for column in TEXT_COLUMNS:
        df[column] = df[column].map(lambda v: "" if _is_blank(v) else str(v).strip())

    registry = ScriptureRegistry(config.get("scriptures"))
    issues: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    recommended = config.get("data.recommended_fields", [])
    for record in df.to_dict("records"):
        reference = f"{record['scripture_name']} {record['chapter_number']}.{record['verse_number']}"
        failed = False

        def report(severity: str, check: str, message: str, record=record, reference=reference) -> None:
            issues.append(dict(zip(ISSUE_COLUMNS, (record["excel_row"], reference, severity, check, message))))

        for column in required:
            if _is_blank(record[column]):
                report("error", "missing_required", f"{column} is blank")
                failed = True
        scripture = registry.lookup(record["scripture_name"])
        chapter, verses = parse_number(record["chapter_number"]), parse_verse(record["verse_number"])
        if not _is_blank(record["chapter_number"]) and (chapter is None or chapter < 1):
            report("error", "invalid_chapter", f"chapter_number '{record['chapter_number']}' is not a positive whole number")
            failed = True
        if not _is_blank(record["verse_number"]) and (verses is None or verses[0] < 1):
            report("error", "invalid_verse", f"verse_number '{record['verse_number']}' is not a positive whole number or range")
            failed = True
        limits = scripture.verses_per_chapter
        if not failed and limits:
            if chapter > len(limits):
                report("error", "chapter_out_of_range", f"{scripture.name} has {len(limits)} chapters")
                failed = True
            elif verses[1] > limits[chapter - 1]:
                report("error", "verse_out_of_range", f"chapter {chapter} has at most {limits[chapter - 1]} verses")
                failed = True
        if record["sanskrit_shloka"] and not has_devanagari(record["sanskrit_shloka"]):
            report("warning", "not_devanagari", "sanskrit_shloka has no Unicode Devanagari (legacy font or transliteration?)")
        for column in recommended:
            if not record[column]:
                report("warning", "missing_recommended", f"{column} is blank")
        if failed:
            continue
        record.update(
            scripture_name=scripture.name,
            chapter_number=chapter,
            verse_number=verses[0],
            verse_end=verses[1],
            verse_label=str(verses[0]) if verses[0] == verses[1] else f"{verses[0]}-{verses[1]}",
            verse_id=make_verse_id(scripture.code, chapter, *verses),
        )
        rows.append(record)

    clean = pd.DataFrame(rows, columns=[*COLUMN_NAMES, "verse_end", "verse_label", "excel_row"])
    clean, removed, duplicate_issues = _remove_duplicates(clean)
    issues.extend(duplicate_issues)
    clean = add_positions(clean)
    if len(clean):
        for verse_id in find_similar_sanskrit(clean)["verse_id"]:
            row = clean.loc[clean["verse_id"] == verse_id, "excel_row"].iloc[0]
            issues.append(
                dict(
                    zip(
                        ISSUE_COLUMNS, (row, verse_id, "warning", "repeated_sanskrit", "same Sanskrit text appears under another reference")
                    )
                )
            )
    issue_frame = pd.DataFrame(issues, columns=ISSUE_COLUMNS).sort_values("excel_row", kind="stable").reset_index(drop=True)
    report_obj = LoadReport(clean, issue_frame, sheet_name, len(df), removed)
    logger.info("Loaded %s", report_obj.summary)
    return report_obj


def _remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int, list[dict[str, Any]]]:
    """Keep the first row per verse and translator; flag rows that disagree."""
    issues = []
    author = df["translation_author"].str.casefold()
    duplicated = df.assign(_author=author).duplicated(["verse_id", "_author"], keep="first")
    text = df["sanskrit_shloka"].map(normalize_sanskrit)
    first_text = text.groupby(df["verse_id"]).transform("first") if len(df) else text
    for index in df.index[duplicated]:
        row = df.loc[index]
        issues.append(
            dict(
                zip(
                    ISSUE_COLUMNS,
                    (row["excel_row"], row["verse_id"], "warning", "duplicate_removed", "same verse and translator as an earlier row"),
                )
            )
        )
    for index in df.index[text != first_text]:
        row = df.loc[index]
        issues.append(
            dict(
                zip(
                    ISSUE_COLUMNS,
                    (
                        row["excel_row"],
                        row["verse_id"],
                        "warning",
                        "conflicting_sanskrit",
                        "Sanskrit differs from an earlier row for the same verse",
                    ),
                )
            )
        )
    return df[~duplicated].reset_index(drop=True), int(duplicated.sum()), issues


def add_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Sort into reading order and number verses 1..n separately in each scripture.

    Computed before any chapter filter, so gaps left by a filter stay real gaps.
    """
    order = {name: i for i, name in enumerate(dict.fromkeys(df["scripture_name"]))}
    df = df.assign(_scripture=df["scripture_name"].map(order))
    df = df.sort_values(["_scripture", "chapter_number", "verse_number", "verse_end"], kind="stable")
    df = df.drop(columns="_scripture").reset_index(drop=True)
    unique = df.drop_duplicates("verse_id")
    position = dict(zip(unique["verse_id"], unique.groupby("scripture_name").cumcount() + 1))
    df["verse_position"] = df["verse_id"].map(position).astype(int)
    return df


def verse_level(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """One row per verse for analysis, choosing the preferred translator."""
    ranking = {name.casefold(): i for i, name in enumerate(config.get("data.preferred_translation_authors") or [])}
    rank = df["translation_author"].str.casefold().map(lambda a: ranking.get(a, len(ranking)))
    chosen = df.assign(_rank=rank, _order=range(len(df))).sort_values(["_rank", "_order"]).drop_duplicates("verse_id")
    chosen = chosen.sort_values("_order").drop(columns=["_rank", "_order"])
    # A manual label on any translator's row applies to the verse.
    for column in ("manual_theme", "manual_subtheme"):
        labels = df[df[column] != ""].drop_duplicates("verse_id").set_index("verse_id")[column]
        chosen[column] = chosen["verse_id"].map(labels).fillna("")
    chapters = config.get("data.chapters") or []
    if chapters:
        chosen = chosen[chosen["chapter_number"].isin([int(c) for c in chapters])]
        if chosen.empty:
            raise DatasetError(f"No verses in the selected chapters {chapters}.")
    return chosen.reset_index(drop=True)


def export_dataset(df: pd.DataFrame, path: str | Path, issues: pd.DataFrame | None = None) -> Path:
    """Write .xlsx (formatted, with an Issues sheet) or .csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    from src.data_processing.workbook_builder import write_table_workbook

    sheets = {"Cleaned_Data": df}
    if issues is not None:
        sheets["Issues"] = issues
    return write_table_workbook(path, sheets)
