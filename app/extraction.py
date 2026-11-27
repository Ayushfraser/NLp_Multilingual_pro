"""Turn uploaded files into plain text: TXT/MD, PDF (OCR fallback for scans), DOCX, images (OCR)."""
from __future__ import annotations

import io


class ExtractionError(ValueError):
    """User-facing extraction problem."""


IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_ocr_reader = None


def extract(filename: str, data: bytes) -> tuple[str, str]:
    """Return (text, source_type) where source_type is text | pdf | docx | image."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext in ("", ".txt", ".md"):
        return _decode(data), "text"
    if ext == ".pdf":
        return _pdf(data), "pdf"
    if ext == ".docx":
        return _docx(data), "docx"
    if ext in IMAGE_EXT:
        return _ocr(data), "image"
    raise ExtractionError(f"Unsupported file type '{ext}'. Use TXT, MD, PDF, DOCX or an image.")


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # never fails


def _pdf(data: bytes) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ExtractionError("PDF support needs PyMuPDF: pip install pymupdf") from exc

    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.page_count > 300:
            raise ExtractionError("PDF is too long (max 300 pages).")
        for page in doc:
            text = page.get_text("text").strip()
            if not text:  # scanned page: OCR the rendered image instead
                text = _ocr(page.get_pixmap(dpi=200).tobytes("png"))
            pages.append(text)
    return "\n\n".join(p for p in pages if p.strip())


def _docx(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ExtractionError("DOCX support needs python-docx: pip install python-docx") from exc

    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _ocr(data: bytes) -> str:
    try:
        import easyocr
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise ExtractionError("Image OCR needs EasyOCR: pip install -r requirements-ml.txt") from exc

    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(["en", "hi"], gpu=False, verbose=False)  # Hindi + English
    image = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    return "\n".join(_ocr_reader.readtext(image, detail=0, paragraph=True))