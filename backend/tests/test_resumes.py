"""Unit tests for the resume upload and text extraction endpoint.

Uses a committed synthetic PDF fixture (backend/tests/fixtures/sample_resume.pdf)
containing actual extractable text. No private data or real resumes are used.
"""

import io
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import app

client = TestClient(app)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_resume.pdf"


def _read_fixture() -> bytes:
    with open(FIXTURE_PATH, "rb") as f:
        return f.read()


def _make_encrypted_pdf() -> bytes:
    """Create a small encrypted PDF using pypdf's encryption."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(user_password="secret", owner_password="owner")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_upload_valid_pdf_returns_text():
    """A valid text-containing PDF should return 200 with extracted text."""
    pdf_data = _read_fixture()
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("sample_resume.pdf", io.BytesIO(pdf_data), "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "sample_resume.pdf"
    assert data["content_type"] == "application/pdf"
    assert data["size_bytes"] == len(pdf_data)
    assert data["page_count"] == 1
    assert data["text_extracted"] is True
    assert "Hello World" in data["text"]


def test_upload_non_pdf_extension_rejected():
    """A file with a non-.pdf extension should be rejected with 400."""
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("resume.txt", io.BytesIO(b"hello"), "application/pdf")},
    )
    assert response.status_code == 400


def test_upload_non_pdf_content_type_rejected():
    """A file with a non-PDF content type should be rejected with 400."""
    pdf_data = _read_fixture()
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("sample_resume.pdf", io.BytesIO(pdf_data), "text/plain")},
    )
    assert response.status_code == 400


def test_upload_empty_pdf_rejected():
    """A 0-byte file should be rejected with 400."""
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
    )
    assert response.status_code == 400


def test_upload_encrypted_pdf_rejected():
    """An encrypted PDF should be rejected with 400."""
    encrypted_pdf = _make_encrypted_pdf()
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("encrypted.pdf", io.BytesIO(encrypted_pdf), "application/pdf")},
    )
    assert response.status_code == 400


def test_upload_corrupt_pdf_rejected():
    """Garbage bytes with a .pdf extension should be rejected with 400."""
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("corrupt.pdf", io.BytesIO(b"not a pdf at all"), "application/pdf")},
    )
    assert response.status_code == 400


def test_upload_over_size_rejected():
    """A file larger than 10 MB should be rejected with 413."""
    oversized = b"x" * (11 * 1024 * 1024)  # 11 MB
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("big.pdf", io.BytesIO(oversized), "application/pdf")},
    )
    assert response.status_code == 413


def test_upload_valid_signature_but_corrupt_structure_rejected():
    """A PDF with a valid %PDF- signature but corrupt structure is rejected."""
    fake_pdf = b"%PDF-1.3\n%%EOF"  # valid signature, minimal/invalid structure
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("fake.pdf", io.BytesIO(fake_pdf), "application/pdf")},
    )
    assert response.status_code == 400