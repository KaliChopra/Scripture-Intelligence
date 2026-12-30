"""Word books with python-docx.

Word picks the "complex script" font slot for Devanagari, with its own size and
bold switches, so each style sets both slots.
"""

from __future__ import annotations

import logging
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

from src.book_generation.book_config import BOOK_FIELDS, BookConfig
from src.book_generation.content import Book, Entry

logger = logging.getLogger(__name__)
INK, SOFT, ACCENT = RGBColor(32, 33, 36), RGBColor(105, 108, 114), RGBColor(142, 58, 32)


def _font(style, config: BookConfig, size: float, bold: bool = False, color: RGBColor = INK) -> None:
    font = style.font
    font.name, font.size, font.bold, font.italic, font.color.rgb = config.latin_font, Pt(size), bold, False, color
    properties = style.element.get_or_add_rPr()
    fonts = properties.find(qn("w:rFonts"))
    for slot in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{slot}"), None)
    fonts.set(qn("w:cs"), config.devanagari_font)
    fonts.set(qn("w:eastAsia"), config.latin_font)
    font.cs_bold = bold
    for tag, attributes in (("w:szCs", {"w:val": str(int(size * 2))}), ("w:lang", {"w:val": "en-US", "w:bidi": "sa-IN"})):
        old = properties.find(qn(tag))
        if old is not None:
            properties.remove(old)
        element = OxmlElement(tag)
        for key, value in attributes.items():
            element.set(qn(key), value)
        if tag == "w:szCs":
            properties.find(qn("w:sz")).addnext(element)
        else:
            properties.append(element)


def _style(
    document,
    name: str,
    config: BookConfig,
    size: float,
    *,
    bold=False,
    color=INK,
    align=None,
    before=0.0,
    after=3.0,
    spacing=None,
    keep_next=False,
):
    styles = document.styles
    style = styles[name] if name in [s.name for s in styles] else styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    if style.name != "Normal":
        style.base_style = styles["Normal"]
    _font(style, config, size, bold, color)
    layout = style.paragraph_format
    layout.space_before, layout.space_after = Pt(before), Pt(after)
    layout.line_spacing = spacing or config.line_spacing
    layout.keep_with_next, layout.widow_control = keep_next, True
    if align is not None:
        layout.alignment = align
    return style


def _define_styles(document, config: BookConfig) -> None:
    size, center = config.font_size, WD_ALIGN_PARAGRAPH.CENTER
    _style(document, "Normal", config, size)
    _style(document, "Title", config, config.heading_font_size * 1.5, bold=True, align=center, before=150, after=8, spacing=1.2)
    borders = document.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if borders is not None:
        document.styles["Title"].element.pPr.remove(borders)
    _style(document, "Subtitle", config, size + 3, color=SOFT, align=center, after=14)
    _style(document, "Notice", config, size, bold=True, color=ACCENT, align=center, before=14)
    _style(document, "Contents Heading", config, config.heading_font_size, bold=True, after=8, spacing=1.2)
    _style(document, "Heading 1", config, config.heading_font_size, bold=True, before=12, after=8, spacing=1.2, keep_next=True)
    _style(document, "Heading 2", config, config.heading_font_size * 0.72, bold=True, before=10, after=6, spacing=1.2, keep_next=True)
    _style(document, "Verse Number", config, size, bold=True, color=ACCENT, before=12, after=2, keep_next=True)
    _style(document, "Shloka", config, config.sanskrit_font_size, align=center, after=5, keep_next=True)
    _style(document, "Transliteration", config, size, color=SOFT, align=center, after=5, keep_next=True)
    _style(document, "Field Label", config, size - 1.5, bold=True, color=SOFT, before=3, after=0, spacing=1.15, keep_next=True)
    _style(document, "Verse Text", config, size, after=3)
    _style(document, "Theme Tag", config, size - 1.5, color=SOFT, before=2, after=2)
    for level in (1, 2):
        _style(document, f"TOC {level}", config, size, bold=level == 1, after=2)
        document.styles[f"TOC {level}"].paragraph_format.left_indent = Mm(6 * (level - 1))


def _field(paragraph, code: str, placeholder: str = ""):
    """Insert a Word field such as PAGE."""
    for kind, text in (("begin", None), (None, code), ("separate", None), ("text", placeholder), ("end", None)):
        run = paragraph.add_run()
        if kind == "text":
            run.text = text
        elif kind is None:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = f" {text} "
            run._r.append(element)
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
            run._r.append(element)


def _contents(document, book: Book) -> None:
    """A real TOC field, pre-filled with titles. Word adds page numbers on Update Field (F9)."""
    document.add_paragraph("Contents", style="Contents Heading")

    def mark(paragraph, kind: str) -> None:
        run = paragraph.add_run()
        element = OxmlElement("w:fldChar")
        element.set(qn("w:fldCharType"), kind)
        run._r.append(element)

    paragraphs = []
    for index, section in enumerate(book.sections):
        paragraph = document.add_paragraph(style=f"TOC {section.level}")
        if index == 0:
            mark(paragraph, "begin")
            instruction = OxmlElement("w:instrText")
            instruction.set(qn("xml:space"), "preserve")
            instruction.text = ' TOC \\o "1-2" \\h \\z \\u '
            paragraph.add_run()._r.append(instruction)
            mark(paragraph, "separate")
        paragraph.add_run(section.title)
        paragraphs.append(paragraph)
    mark(paragraphs[-1], "end")


def _add_lines(document, text: str, style: str) -> None:
    paragraph = document.add_paragraph(style=style)
    for index, line in enumerate(text.split("\n")):
        run = paragraph.add_run()
        if index:
            run.add_break()
        run.add_text(line)


def _entry(document, entry: Entry) -> None:
    if entry.number:
        document.add_paragraph(entry.number, style="Verse Number")
    for name, text in entry.blocks:
        if name in ("sanskrit_shloka", "transliteration"):
            _add_lines(document, text, "Shloka" if name == "sanskrit_shloka" else "Transliteration")
        else:
            document.add_paragraph(BOOK_FIELDS[name], style="Field Label")
            _add_lines(document, text, "Verse Text")
    if entry.tag:
        document.add_paragraph(f"Theme: {entry.tag}", style="Theme Tag")
    # Only the last paragraph of a verse may separate from what follows.
    document.paragraphs[-1].paragraph_format.keep_with_next = False


def generate_docx(book: Book, config: BookConfig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    page = document.sections[0]
    page.page_width, page.page_height = (Mm(v) for v in config.page_mm)
    m = config.margins_mm
    page.top_margin, page.bottom_margin, page.left_margin, page.right_margin = (Mm(m[s]) for s in ("top", "bottom", "left", "right"))
    page.footer_distance = Mm(max(5, m["bottom"] / 2))
    page.different_first_page_header_footer = True
    _define_styles(document, config)
    document.core_properties.title = book.title
    document.core_properties.author = ""
    document.core_properties.comments = book.notice

    document.add_paragraph(book.title, style="Title")
    if book.subtitle:
        document.add_paragraph(book.subtitle, style="Subtitle")
    if book.notice:
        document.add_paragraph(book.notice, style="Notice")
    if config.include_toc and len(book.sections) > 1:
        document.add_page_break()
        _contents(document, book)
    for index, section in enumerate(book.sections):
        heading = document.add_heading(section.title, level=section.level)
        if index == 0 or (section.level == 1 and config.page_break_between_sections):
            heading.paragraph_format.page_break_before = True
        for entry in section.entries:
            _entry(document, entry)
    footer = page.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(footer, "PAGE", "1")
    document.save(str(path))
    logger.info("Wrote %s (%d verses)", path, book.verse_count)
    return path
