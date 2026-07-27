"""
extract.py — Load source files and extract clean text.

Supports:  .pdf  (native text, with OCR fallback for scanned pages)
           .png/.jpg/.jpeg/.webp/.bmp/.tiff  (OCR)
           .txt/.md  (plain read)

Each file becomes a list of page-level "records":
    {"source": <filename>, "page": <int>, "text": <str>, "method": "native"|"ocr"}
Keeping source + page on every record is what lets us CITE answers later.
"""

import os
import io
import fitz                    # PyMuPDF — imported as 'fitz' for historical reasons
import pytesseract
from PIL import Image

# A PDF page with fewer than this many extractable characters is assumed
# to be a SCANNED page (an image of text) and is routed through OCR instead.
MIN_TEXT_CHARS = 50


def _ocr_pixmap(pix) -> str:
    """OCR a rendered PDF page (a PyMuPDF pixmap) via Tesseract."""
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)


def extract_pdf(path: str) -> list[dict]:
    records = []
    filename = os.path.basename(path)
    doc = fitz.open(path)
    for page_number, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) < MIN_TEXT_CHARS:
            # Scanned page: render to an image at 200 DPI, then OCR it.
            pix = page.get_pixmap(dpi=200)
            text = _ocr_pixmap(pix).strip()
            method = "ocr"
        else:
            method = "native"
        if text:
            records.append(
                {"source": filename, "page": page_number,
                 "text": text, "method": method}
            )
    doc.close()
    return records


def extract_image(path: str) -> list[dict]:
    filename = os.path.basename(path)
    text = pytesseract.image_to_string(Image.open(path)).strip()
    return ([{"source": filename, "page": 1, "text": text, "method": "ocr"}]
            if text else [])


def extract_txt(path: str) -> list[dict]:
    filename = os.path.basename(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    return ([{"source": filename, "page": 1, "text": text, "method": "native"}]
            if text else [])


def load_document(path: str) -> list[dict]:
    """Dispatch to the right extractor based on file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}:
        return extract_image(path)
    if ext in {".txt", ".md"}:
        return extract_txt(path)
    raise ValueError(f"Unsupported file type: {ext}")
