"""PDF books with fpdf2. HarfBuzz shapes the text, so conjuncts and vowel signs join correctly."""

from __future__ import annotations

import logging
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.book_generation.book_config import BOOK_FIELDS, BookConfig
from src.book_generation.content import Book, Entry, Section
from src.book_generation.fonts import FontFace, find_font

logger = logging.getLogger(__name__)
INK, SOFT, ACCENT = (32, 33, 36), (105, 108, 114), (142, 58, 32)
PT = 25.4 / 72


class _BookPDF(FPDF):
    def __init__(self, book: Book, config: BookConfig, latin: FontFace, devanagari: FontFace):
        width, height = config.page_mm
        super().__init__(unit="mm", format=(width, height))
        self.book, self.cfg = book, config
        m = config.margins_mm
        self.set_margins(m["left"], m["top"], m["right"])
        self.set_auto_page_break(True, m["bottom"])
        self.add_font("latin", "", str(latin.regular))
        self.add_font("latin", "B", str(latin.bold))
        self.add_font("deva", "", str(devanagari.regular))
        self.add_font("deva", "B", str(devanagari.bold))
        self.set_text_shaping(True)
        self.set_title(book.title)
        self.set_creator("scripture-intelligence")
        self.set_lang("en")
        self.show_footer = False

    def use(self, family: str, style: str = "", size: float | None = None, color: tuple[int, int, int] = INK) -> None:
        """Pick a font, with the other script's font standing by for mixed text."""
        self.set_font(family, style, size or self.cfg.font_size)
        self.set_fallback_fonts(["deva" if family == "latin" else "latin"], exact_match=False)
        self.set_text_color(*color)

    def text_block(self, text: str, size: float, align: str = "L", spacing: float | None = None) -> None:
        self.multi_cell(0, size * PT * (spacing or self.cfg.line_spacing), text, align=align, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def footer(self) -> None:
        if not self.show_footer:
            return
        self.set_y(-self.cfg.margins_mm["bottom"] + 4)
        self.use("latin", size=8.5, color=SOFT)
        self.cell(0, 5, str(self.page_no()), align="C")


def _title_page(pdf: _BookPDF, book: Book) -> None:
    pdf.add_page()
    pdf.set_y(pdf.h * 0.3)
    size = pdf.cfg.heading_font_size * 1.5
    pdf.use("latin", "B", size)
    pdf.text_block(book.title, size, "C", 1.25)
    if book.subtitle:
        pdf.ln(4)
        pdf.use("latin", size=pdf.cfg.font_size + 3, color=SOFT)
        pdf.text_block(book.subtitle, pdf.cfg.font_size + 3, "C")
    if book.notice:
        pdf.ln(10)
        pdf.use("latin", "B", pdf.cfg.font_size, ACCENT)
        pdf.text_block(book.notice, pdf.cfg.font_size, "C")


def _render_toc(pdf: _BookPDF, outline) -> None:
    pdf.set_x(pdf.l_margin)  # called at the very end, wherever the last line stopped
    pdf.use("latin", "B", pdf.cfg.heading_font_size)
    pdf.text_block("Contents", pdf.cfg.heading_font_size)
    pdf.ln(3)
    size = pdf.cfg.font_size
    line = size * PT * 1.7
    for item in outline:
        indent = 6 * item.level
        pdf.use("latin", "B" if item.level == 0 else "", size)
        link = pdf.add_link(page=item.page_number)
        room = pdf.epw - indent - 12
        name = item.name
        while pdf.get_string_width(name) > room and len(name) > 4:
            name = name[:-2].rstrip(" /…") + "…"
        pdf.set_x(pdf.l_margin + indent)
        pdf.cell(room, line, name, link=link)
        pdf.use("latin", size=size, color=SOFT)
        pdf.cell(12, line, str(item.page_number), align="R", link=link, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _toc_pages(book: Book, config: BookConfig) -> int:
    height = config.page_mm[1] - config.margins_mm["top"] - config.margins_mm["bottom"]
    first = height - config.heading_font_size * PT * config.line_spacing - 4
    line = config.font_size * PT * 1.7
    rest = len(book.sections) - int(first // line)
    return 1 if rest <= 0 else 1 + -(-rest // int(height // line))


def _heading(pdf: _BookPDF, title: str, level: int, mark: bool = True) -> None:
    size = pdf.cfg.heading_font_size * (1 if level == 1 else 0.72)
    if mark:
        pdf.start_section(title, level - 1)
    pdf.use("latin", "B", size)
    pdf.text_block(title, size, spacing=1.3)
    pdf.ln(size * PT * 0.5)


def _entry(pdf: _BookPDF, entry: Entry) -> None:
    cfg = pdf.cfg
    if entry.number:
        pdf.use("latin", "B", cfg.font_size, ACCENT)
        pdf.text_block(entry.number, cfg.font_size)
    for name, text in entry.blocks:
        if name == "sanskrit_shloka":
            pdf.use("deva", size=cfg.sanskrit_font_size)
            pdf.text_block(text, cfg.sanskrit_font_size, "C")
            pdf.ln(1.2)
            continue
        if name == "transliteration":
            pdf.use("latin", size=cfg.font_size, color=SOFT)
            pdf.text_block(text, cfg.font_size, "C")
            pdf.ln(1.2)
            continue
        pdf.use("latin", "B", cfg.font_size - 1.5, SOFT)
        pdf.text_block(BOOK_FIELDS[name], cfg.font_size - 1.5, spacing=1.25)
        pdf.use("latin", size=cfg.font_size)
        pdf.text_block(text, cfg.font_size)
        pdf.ln(1)
    if entry.tag:
        pdf.use("latin", size=cfg.font_size - 1.5, color=SOFT)
        pdf.text_block(f"Theme: {entry.tag}", cfg.font_size - 1.5)


def _write(pdf: _BookPDF, headings: list[Section], entry: Entry, mark: bool = True) -> None:
    for index, section in enumerate(headings):
        if index == 0 and pdf.get_y() > pdf.t_margin + 0.01:
            pdf.ln(4)
        _heading(pdf, section.title, section.level, mark)
    _entry(pdf, entry)
    pdf.ln(5)


def generate_pdf(book: Book, config: BookConfig, path: str | Path, fonts_dir: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fonts = Path(fonts_dir)
    pdf = _BookPDF(book, config, find_font(config.latin_font, "latin", fonts), find_font(config.devanagari_font, "devanagari", fonts))
    _title_page(pdf, book)
    pdf.show_footer = True
    if config.include_toc and len(book.sections) > 1:
        pdf.add_page()
        pdf.insert_toc_placeholder(_render_toc, pages=_toc_pages(book, config))
    else:
        pdf.add_page()
    waiting: list[Section] = []  # headings held back so they stay with their first verse
    for section in book.sections:
        if section.level == 1 and config.page_break_between_sections and pdf.get_y() > pdf.t_margin + 0.01:
            pdf.add_page()
        waiting.append(section)
        for entry in section.entries:
            # Rehearse, then move to a new page if this does not fit on the current one.
            with pdf.offset_rendering() as trial:
                _write(trial, waiting, entry, mark=False)
            if trial.page_break_triggered and pdf.get_y() > pdf.t_margin + 25:
                pdf.add_page()
            _write(pdf, waiting, entry)
            waiting = []
    pdf.output(str(path))
    logger.info("Wrote %s (%d verses, %d pages)", path, book.verse_count, pdf.pages_count)
    return path
