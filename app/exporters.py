"""Export a saved summary as TXT, DOCX or PDF."""
from __future__ import annotations

import io

from app.config import UNICODE_FONT_PATH


def to_txt(title: str, body: str) -> bytes:
    return f"{title}\n\n{body}\n".encode("utf-8")


def to_docx(title: str, body: str) -> bytes:
    from docx import Document

    doc = Document()
    doc.add_heading(title, level=1)
    for line in body.split("\n"):
        if line.strip():
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def to_pdf(title: str, body: str) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    font = "Helvetica"
    if UNICODE_FONT_PATH:
        pdf.add_font(family="Unicode", style="", fname=UNICODE_FONT_PATH)
        font = "Unicode"
    else:
        # Core PDF fonts only cover Latin-1, so normalise and fail with a clear message.
        body = body.replace("•", "-")
        try:
            (title + body).encode("latin-1")
        except UnicodeEncodeError as exc:
            raise ValueError(
                "This summary needs a Unicode font for PDF. Set UNICODE_FONT_PATH to a .ttf "
                "such as Noto Sans Devanagari, or export as TXT or DOCX."
            ) from exc

    pdf.set_font(font, size=16)
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)
    pdf.set_font(font, size=11)
    pdf.multi_cell(0, 6, body)
    return bytes(pdf.output())