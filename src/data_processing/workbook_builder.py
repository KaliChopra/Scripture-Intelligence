"""Build the formatted input workbook and formatted exports with openpyxl."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from src.data_processing.schema import COLUMN_NAMES, COLUMNS, DATASET_SHEET, SAMPLE_SHEET
from src.data_processing.synthetic_data import NOTE, synthetic_records

logger = logging.getLogger(__name__)
FONT, DEVANAGARI_FONT = "Arial", "Mangal"
INK, HEADER_FILL, REQUIRED_FILL = "1F2933", "264653", "B5532A"
SAMPLE_FILL, INPUT_FILL, MISSING_FILL = "FFF4D6", "FFFFFF", "F8D0C8"
TEMPLATE_ROWS = 1500  # rows given validation, wrapping and checks
_RULE = Side(style="thin", color="D9DEE3")


def _header(sheet: Worksheet, columns: list[str], row: int = 1) -> None:
    for index, name in enumerate(columns, start=1):
        cell = sheet.cell(row, index, name)
        required = COLUMNS.get(name, (0, "", ""))[2] == "Required"
        cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        cell.fill = PatternFill("solid", fgColor=REQUIRED_FILL if required else HEADER_FILL)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        sheet.column_dimensions[get_column_letter(index)].width = COLUMNS.get(name, (20,))[0]
    sheet.row_dimensions[row].height = 32
    sheet.freeze_panes = sheet.cell(row + 1, 1)


def _style_body(sheet: Worksheet, columns: list[str], first: int, last: int, fill: str | None = None) -> None:
    for row in sheet.iter_rows(min_row=first, max_row=last, max_col=len(columns)):
        for cell, name in zip(row, columns):
            sanskrit = name.startswith("sanskrit")
            cell.font = Font(name=DEVANAGARI_FONT if sanskrit else FONT, size=12 if sanskrit else 10, color=INK)
            cell.alignment = Alignment(
                vertical="top", wrap_text=True, horizontal="center" if name in ("chapter_number", "verse_number", "cluster_id") else None
            )
            cell.border = Border(bottom=_RULE)
            if fill:
                cell.fill = PatternFill("solid", fgColor=fill)


def _write_rows(sheet: Worksheet, df: pd.DataFrame, first_row: int = 2) -> int:
    for offset, record in enumerate(df.itertuples(index=False)):
        for column, value in enumerate(record, start=1):
            blank = value is None or value == "" or (not isinstance(value, str) and pd.isna(value))
            cell = sheet.cell(first_row + offset, column, None if blank else value)
            if isinstance(value, str) and value.startswith("="):
                cell.data_type = "s"  # text from a dataset is never a formula
    return first_row + len(df) - 1


def _add_validation(sheet: Worksheet, last: int) -> None:
    letter = {name: get_column_letter(i) for i, name in enumerate(COLUMN_NAMES, start=1)}
    chapter = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="1", allow_blank=True, showErrorMessage=True)
    chapter.errorTitle, chapter.error = "Chapter number", "Enter a whole number of 1 or more."
    chapter.add(f"{letter['chapter_number']}2:{letter['chapter_number']}{last}")
    sheet.add_data_validation(chapter)
    missing = PatternFill("solid", bgColor=MISSING_FILL)
    for name in ("scripture_name", "chapter_number", "verse_number", "sanskrit_shloka"):
        cells = f"{letter[name]}2:{letter[name]}{last}"
        started = f"COUNTA($A2:${letter['cluster_id']}2)>0"
        sheet.conditional_formatting.add(cells, FormulaRule(formula=[f"AND({started},ISBLANK({letter[name]}2))"], fill=missing))
    pair = f"${letter['chapter_number']}$2:${letter['chapter_number']}${last}"
    key = [f"${letter[n]}$2:${letter[n]}${last},${letter[n]}2" for n in ("scripture_name", "verse_number", "translation_author")]
    same = f"COUNTIFS({key[0]},{pair},${letter['chapter_number']}2,{key[1]})>1"
    cells = f"{letter['verse_number']}2:{letter['verse_number']}{last}"
    sheet.conditional_formatting.add(
        cells, FormulaRule(formula=[f"AND(NOT(ISBLANK({letter['verse_number']}2)),{same})"], font=Font(color="B5532A", bold=True))
    )


def _checks_sheet(book: Workbook, last: int) -> None:
    sheet = book.create_sheet("Validation")
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width, sheet.column_dimensions["B"].width, sheet.column_dimensions["C"].width = 46, 12, 74
    sheet["A1"] = "Checks on the Dataset sheet"
    sheet["A1"].font = Font(name=FONT, bold=True, size=14, color=INK)
    sheet["A2"] = "Live counts. The Python loader runs these and further checks, and lists each problem row."
    sheet["A2"].font = Font(name=FONT, size=10, color="52606D")
    for column, text in enumerate(("Check", "Count", "What to do"), start=1):
        cell = sheet.cell(4, column, text)
        cell.font, cell.fill = Font(name=FONT, bold=True, color="FFFFFF"), PatternFill("solid", fgColor=HEADER_FILL)

    def rng(name: str) -> str:
        letter = get_column_letter(COLUMN_NAMES.index(name) + 1)
        return f"{DATASET_SHEET}!${letter}$2:${letter}${last}"

    started = f'(({rng("scripture_name")}<>"")+({rng("chapter_number")}<>"")+({rng("verse_number")}<>"")+({rng("sanskrit_shloka")}<>"")>0)'

    def blank(name: str) -> str:
        return f'=SUMPRODUCT({started}*({rng(name)}=""))'

    checks = [
        ("Rows with data", f"=SUMPRODUCT({started}*1)", "Bhagavad Gita: 700 or 701 verses, times the number of translators."),
        ("Missing scripture_name", blank("scripture_name"), "Required. These rows are left out on import."),
        ("Missing chapter_number", blank("chapter_number"), "Required. These rows are left out on import."),
        ("Missing verse_number", blank("verse_number"), "Required. These rows are left out on import."),
        ("Missing sanskrit_shloka", blank("sanskrit_shloka"), "Required. These rows are left out on import."),
        (
            "Missing english_translation",
            blank("english_translation"),
            "Recommended. Clustering and search read the English text by default.",
        ),
        ("Missing verse_meaning", blank("verse_meaning"), "Recommended."),
        (
            "Chapter numbers entered as text",
            f'=SUMPRODUCT(ISTEXT({rng("chapter_number")})*({rng("chapter_number")}<>""))',
            "The loader converts these where it can.",
        ),
        (
            "Verses with a manual theme",
            f'=SUMPRODUCT(({rng("manual_theme")}<>"")*1)',
            "Needed for V-measure, homogeneity, completeness and ARI.",
        ),
    ]
    for row, (label, formula, advice) in enumerate(checks, start=5):
        for column, value in enumerate((label, formula, advice), start=1):
            cell = sheet.cell(row, column, value)
            cell.font = Font(name=FONT, size=10, color=INK)
            cell.alignment = Alignment(vertical="top", wrap_text=True, indent=1)
            cell.border = Border(bottom=_RULE)
        sheet.cell(row, 2).number_format = "#,##0"
    sheet.conditional_formatting.add("B6:B9", FormulaRule(formula=["B6>0"], fill=PatternFill("solid", bgColor=MISSING_FILL)))


def _readme_sheet(sheet: Worksheet) -> None:
    sheet.title = "README"
    sheet.sheet_view.showGridLines = False
    for letter, width in zip("ABC", (26, 16, 96)):
        sheet.column_dimensions[letter].width = width
    lines = [
        ("Scripture dataset workbook", 16, True),
        (f"1. Enter or paste verses in the '{DATASET_SHEET}' sheet, one row per verse and translator. It starts empty.", 10, False),
        (f"2. '{SAMPLE_SHEET}' shows the expected format. Its records are SYNTHETIC: invented for testing, not scripture.", 10, False),
        ("3. While the Dataset sheet is empty the software runs on the synthetic records and says so.", 10, False),
        ("4. Header colours: orange = required, dark = optional or generated. Pink cells are missing a required value.", 10, False),
        ("5. Only add translations and commentary you have the right to use, and name the translator.", 10, False),
    ]
    for row, (text, size, bold) in enumerate(lines, start=1):
        sheet.cell(row, 1, text).font = Font(name=FONT, size=size, bold=bold, color=INK)
    start = len(lines) + 2
    for column, text in enumerate(("Column", "Status", "Description"), start=1):
        cell = sheet.cell(start, column, text)
        cell.font, cell.fill = Font(name=FONT, bold=True, color="FFFFFF"), PatternFill("solid", fgColor=HEADER_FILL)
    for row, (name, (_, description, status)) in enumerate(COLUMNS.items(), start=start + 1):
        for column, text in enumerate((name, status, description), start=1):
            cell = sheet.cell(row, column, text)
            cell.font = Font(name=FONT, size=10, bold=column == 1, color=INK)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = Border(bottom=_RULE)


def dataset_row_count(path: Path) -> int:
    """Rows already entered in the Dataset sheet of an existing workbook."""
    book = load_workbook(path, read_only=True)
    try:
        if DATASET_SHEET not in book.sheetnames:
            return 0
        return sum(any(v not in (None, "") for v in row) for row in book[DATASET_SHEET].iter_rows(min_row=2, values_only=True))
    finally:
        book.close()


def build_input_workbook(path: str | Path, records: pd.DataFrame | None = None, overwrite: bool = False) -> Path:
    """Create the input workbook, empty or filled with ``records``.

    Refuses to replace a workbook whose Dataset sheet has rows unless ``overwrite``.
    """
    path = Path(path)
    if path.exists() and not overwrite and (rows := dataset_row_count(path)):
        raise FileExistsError(f"{path} already holds {rows} records; pass --force to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    _readme_sheet(book.active)

    data = book.create_sheet(DATASET_SHEET)
    _header(data, COLUMN_NAMES)
    filled = 1
    if records is not None and len(records):
        filled = _write_rows(data, records.reindex(columns=COLUMN_NAMES))
    last = max(TEMPLATE_ROWS, filled + 200)
    _style_body(data, COLUMN_NAMES, 2, last)
    _add_validation(data, last)
    data.auto_filter.ref = f"A1:{get_column_letter(len(COLUMN_NAMES))}{last}"

    sample = book.create_sheet(SAMPLE_SHEET)
    sample.sheet_properties.tabColor = "E9B949"
    _header(sample, COLUMN_NAMES)
    end = _write_rows(sample, synthetic_records())
    _style_body(sample, COLUMN_NAMES, 2, end, fill=SAMPLE_FILL)
    sample.auto_filter.ref = f"A1:{get_column_letter(len(COLUMN_NAMES))}{end}"

    _checks_sheet(book, last)
    book.properties.title = "Scripture dataset"
    book.properties.creator = "scripture-intelligence"
    book.properties.description = NOTE if records is None else ""
    book.active = book.sheetnames.index(DATASET_SHEET) if filled > 1 else 0
    book.save(path)
    logger.info("Wrote %s", path)
    return path


def write_table_workbook(path: str | Path, sheets: dict[str, pd.DataFrame], input_columns: tuple[str, ...] = ()) -> Path:
    """Write plain tables with headers, filters and wrapping. ``input_columns`` are highlighted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    book.remove(book.active)
    for title, df in sheets.items():
        sheet = book.create_sheet(title[:31])
        columns = [str(c) for c in df.columns]
        _header(sheet, columns)
        end = _write_rows(sheet, df)
        if len(df):
            _style_body(sheet, columns, 2, end)
            for name in set(input_columns) & set(columns):
                for row in range(2, end + 1):
                    sheet.cell(row, columns.index(name) + 1).fill = PatternFill("solid", fgColor=SAMPLE_FILL)
        for index, name in enumerate(columns, start=1):
            if name not in COLUMNS and len(df):
                longest = max(df.iloc[:, index - 1].astype(str).str.len().max(), len(name))
                sheet.column_dimensions[get_column_letter(index)].width = min(60, max(12, longest + 2))
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{max(end, 1)}"
    book.save(path)
    return path
