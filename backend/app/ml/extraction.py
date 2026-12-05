"""PDF text extraction using pypdf.

Validates PDF signature, detects encrypted/corrupt files, and extracts
embedded text page by page. Operates on bytes passed in by the caller;
this module performs no disk I/O.
"""

import io

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read or its text cannot be extracted.

    Callers convert this into a user-facing HTTP error without leaking
    internal exception details.
    """


def has_pdf_signature(file_bytes: bytes) -> bool:
    """Return True if the file starts with the PDF signature %PDF-."""
    return file_bytes.startswith(b"%PDF-")


def extract_text_from_pdf(file_bytes: bytes) -> dict:
    """Extract embedded text from a PDF byte string.

    Returns a dict with:
        text: str          concatenated text from all pages
        page_count: int    number of pages in the PDF
        text_extracted: bool  True if any non-empty text was found

    Raises:
        PDFExtractionError: if the PDF is invalid, encrypted, corrupt,
            or contains no readable text.
    """
    if not has_pdf_signature(file_bytes):
        raise PDFExtractionError("Invalid PDF file: missing PDF signature")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFExtractionError(
            "Invalid PDF file: unable to read contents"
        ) from exc

    if reader.is_encrypted:
        raise PDFExtractionError(
            "Encrypted PDFs are not supported"
        )

    page_texts = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        page_texts.append(page_text)

    full_text = "\n".join(page_texts).strip()

    if not full_text:
        raise PDFExtractionError(
            "No extractable text found in PDF"
        )

    return {
        "text": full_text,
        "page_count": len(reader.pages),
        "text_extracted": True,
    }