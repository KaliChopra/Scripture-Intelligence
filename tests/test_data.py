import openpyxl
import pandas as pd
import pytest

from src.data_processing.excel_loader import (
    DatasetError,
    export_dataset,
    load_dataset,
    parse_number,
    parse_verse,
    verse_level,
)
from src.data_processing.schema import COLUMN_NAMES
from src.data_processing.synthetic_data import synthetic_records
from src.data_processing.workbook_builder import build_input_workbook

SHLOKA = "परीक्षणवाक्यम् एकम् ।"


def row(chapter=1, verse=1, shloka=SHLOKA, **extra):
    return {
        "scripture_name": "Bhagavad Gita",
        "chapter_number": chapter,
        "verse_number": verse,
        "sanskrit_shloka": shloka,
        "english_translation": "Synthetic line.",
        "verse_meaning": "Synthetic.",
        "translation_author": "A",
        **extra,
    }


def load(rows, tmp_path, config, **options):
    path = tmp_path / "data.xlsx"
    pd.DataFrame(rows).to_excel(path, index=False)
    return load_dataset(path, config, **options)


def checks(report):
    return set(report.issues["check"])


def test_template_has_the_required_layout(workbook):
    book = openpyxl.load_workbook(workbook)
    assert book.sheetnames == ["README", "Dataset", "Sample_Data", "Validation"]
    sheet = book["Dataset"]
    assert [c.value for c in sheet[1]] == COLUMN_NAMES
    assert sheet.freeze_panes == "A2" and sheet.auto_filter.ref
    assert sheet.data_validations.dataValidation
    assert sheet["A2"].value is None


def test_empty_dataset_falls_back_to_marked_synthetic_rows(workbook, config):
    report = load_dataset(workbook, config)
    assert report.sheet == "Sample_Data" and report.synthetic
    assert len(report.records) == len(synthetic_records()) and report.issues.empty
    assert report.records["scripture_name"].str.startswith("SYNTHETIC").all()


def test_filled_workbook_is_not_overwritten(tmp_path):
    path = build_input_workbook(tmp_path / "a.xlsx", pd.DataFrame([row()]))
    with pytest.raises(FileExistsError):
        build_input_workbook(path)
    build_input_workbook(path, overwrite=True)


def test_bad_rows_are_reported_and_dropped(tmp_path, config):
    report = load([row(), row(19, 1), row(2, 73), row(0, 1), row(1, "x"), row(1, 5, shloka=None)], tmp_path, config)
    assert report.records["verse_id"].tolist() == ["BG_01_001"]
    assert {"chapter_out_of_range", "verse_out_of_range", "invalid_chapter", "invalid_verse", "missing_required"} <= checks(report)
    assert report.issues.set_index("check").loc["chapter_out_of_range", "excel_row"] == 3


def test_duplicates_and_translators(tmp_path, config):
    rows = [
        row(),
        row(english_translation="Again."),
        row(translation_author="B", english_translation="Second."),
        row(translation_author="C", shloka="अन्यत् वाक्यम् ।"),
    ]
    report = load(rows, tmp_path, config)
    assert report.duplicates_removed == 1
    assert report.records["translation_author"].tolist() == ["A", "B", "C"]
    assert {"duplicate_removed", "conflicting_sanskrit"} <= checks(report)
    chosen = verse_level(report.records, config.with_overrides({"data.preferred_translation_authors": ["b"]}))
    assert chosen["english_translation"].tolist() == ["Second."]


def test_original_sanskrit_is_untouched(tmp_path, config):
    original = "रामः  गच्छति ।।१।।\nपुनः\u200d ||"
    report = load([row(shloka=original)], tmp_path, config)
    assert report.records["sanskrit_shloka"].iloc[0] == original


def test_foreign_headers_and_default_scripture(tmp_path, config):
    rows = [{"Chapter": 2, "Verse No": "4-6", "Shloka": SHLOKA, "Translation": "Synthetic."}]
    report = load(rows, tmp_path, config, default_scripture="Bhagavad-Gita")
    record = report.records.iloc[0]
    assert (record["scripture_name"], record["verse_id"], record["verse_label"]) == ("Bhagavad Gita", "BG_02_004_006", "4-6")


def test_non_devanagari_is_flagged(tmp_path, config):
    assert "not_devanagari" in checks(load([row(shloka="jke% xPNfr")], tmp_path, config))


def test_missing_columns_and_unknown_sheet(tmp_path, config, workbook):
    with pytest.raises(DatasetError, match="verse"):
        load([{"Chapter": 1, "Shloka": SHLOKA, "scripture_name": "X"}], tmp_path, config)
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(workbook, config, sheet="Nope")


def test_positions_follow_reading_order_per_scripture(tmp_path, config):
    rows = [row(2, 1), row(1, 10), row(1, 2)] + [{**row(1, 1), "scripture_name": "Other Text"}]
    records = load(rows, tmp_path, config).records
    assert records[["verse_id", "verse_position"]].values.tolist() == [
        ["BG_01_002", 1],
        ["BG_01_010", 2],
        ["BG_02_001", 3],
        ["OTHER_TEXT_01_001", 1],
    ]


def test_chapter_filter_keeps_full_text_positions(config, workbook):
    records = load_dataset(workbook, config).records
    part = verse_level(records, config.with_overrides({"data.chapters": [3]}))
    assert part["verse_position"].min() > 1


@pytest.mark.parametrize(
    "value, expected", [(3, 3), (3.0, 3), ("3", 3), ("३", 3), ("Chapter 3", 3), (2.5, None), ("-2", None), (None, None), ("", None)]
)
def test_parse_number(value, expected):
    assert parse_number(value) == expected


@pytest.mark.parametrize("value, expected", [("4-6", (4, 6)), ("४–६", (4, 6)), (7, (7, 7)), ("6-4", None), ("x", None)])
def test_parse_verse(value, expected):
    assert parse_verse(value) == expected


def test_export_round_trip(tmp_path, config, workbook):
    report = load_dataset(workbook, config)
    path = export_dataset(report.records[COLUMN_NAMES], tmp_path / "out.xlsx", report.issues)
    again = load_dataset(path, config)
    assert again.records["sanskrit_shloka"].tolist() == report.records["sanskrit_shloka"].tolist()


def test_dataset_text_never_becomes_a_formula(tmp_path):
    path = export_dataset(pd.DataFrame({"commentary": ["=1+1"]}), tmp_path / "f.xlsx")
    assert openpyxl.load_workbook(path).active["A2"].data_type == "s"
