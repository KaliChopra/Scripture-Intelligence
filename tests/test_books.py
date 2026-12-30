import re

import pytest
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Mm
from pypdf import PdfReader

from src.book_generation.book_config import BookConfig, load_book_config
from src.book_generation.content import build_book
from src.book_generation.fonts import find_font
from src.book_generation.generator import generate_books
from src.pipeline import discover_themes

NOTO = {"latin_font": "Noto Serif", "devanagari_font": "Noto Serif Devanagari"}


def test_docx_layout_and_content(verses, config, tmp_path):
    book = load_book_config(config, "pocket", title="Test Book", devanagari_font="Kokila", chapters=[1])
    path = generate_books(verses, book, config, ["docx"], tmp_path)["docx"]
    document = Document(path)
    page = document.sections[0]
    assert abs(page.page_width - Mm(148)) < 1000 and abs(page.left_margin - Mm(15)) < 1000
    shloka = document.styles["Shloka"].element.rPr
    assert shloka.find(qn("w:rFonts")).get(qn("w:cs")) == "Kokila"
    assert shloka.find(qn("w:szCs")).get(qn("w:val")) == "28"
    text = "\n".join(p.text for p in document.paragraphs)
    chosen = verses[verses["chapter_number"] == 1]
    assert all(line in text for line in chosen["sanskrit_shloka"])
    assert "synthetic test records" in text and "Transliteration" not in text


def test_pdf_pages_fonts_and_references(verses, config, tmp_path):
    book = load_book_config(config, "study", title="Test Book", page_size="LETTER", **NOTO)
    path = generate_books(verses, book, config, ["pdf"], tmp_path)["pdf"]
    reader = PdfReader(path)
    assert [round(float(v)) for v in reader.pages[0].mediabox[2:]] == [612, 792]
    fonts = {str(f.get_object()["/BaseFont"]) for page in reader.pages for f in page["/Resources"]["/Font"].get_object().values()}
    assert any("Devanagari" in f for f in fonts)
    text = "\n".join(page.extract_text() for page in reader.pages)
    assert re.search(r"[\u0900-\u097f]", text) and "3.19" in text
    assert len(reader.outline) == 4  # three chapters and the second text


def test_theme_book_keeps_references(verses, config, generator):
    themed = discover_themes(verses, config, generator).verses
    book = build_book(themed, BookConfig(organize_by="theme"))
    assert book.verse_count == len(verses)
    assert {s.level for s in book.sections} == {1, 2}
    assert all(e.number == e.reference for s in book.sections for e in s.entries)  # two texts, so both are named
    one = themed["theme"].iloc[0]
    assert build_book(themed, BookConfig(organize_by="theme", themes=[one])).verse_count == (themed["theme"] == one).sum()


@pytest.mark.parametrize("numbering, first", [("chapter_verse", "1.1"), ("verse", "1"), ("sequential", "1"), ("none", "")])
def test_numbering(verses, numbering, first):
    assert build_book(verses, BookConfig(verse_numbering=numbering)).sections[0].entries[0].number == first


def test_errors(verses, config):
    for bad in (
        {"page_size": "A9"},
        {"font_size": 2},
        {"fields": ["x"]},
        {"organize_by": "mood"},
        {"margins_mm": {"top": 1, "bottom": 1, "left": 90, "right": 90}},
    ):
        with pytest.raises(ValueError):
            BookConfig(**bad)
    with pytest.raises(ValueError, match="clustering"):
        build_book(verses, BookConfig(organize_by="theme"))
    with pytest.raises(ValueError, match="No verses"):
        build_book(verses, BookConfig(chapters=[99]))
    with pytest.raises(ValueError, match="template"):
        load_book_config(config, "missing")


def test_missing_font_is_replaced_and_reported(config):
    face = find_font("No Such Font", "devanagari", config.path("fonts"))
    assert face.family == "Noto Serif Devanagari" and face.substituted_for == "No Such Font"


def test_conjuncts_are_shaped(config):
    """HarfBuzz must turn क् + ष into one conjunct glyph, or the PDF would show broken Sanskrit."""
    import uharfbuzz as hb

    face = find_font("Noto Serif Devanagari", "devanagari", config.path("fonts"))
    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(face.regular))))
    buffer = hb.Buffer()
    buffer.add_str("क्ष")
    buffer.guess_segment_properties()
    hb.shape(font, buffer)
    assert len(buffer.glyph_infos) == 1 and buffer.glyph_infos[0].codepoint != 0
