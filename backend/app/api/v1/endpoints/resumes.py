"""Resume upload endpoint.

Accepts a PDF resume via multipart/form-data, validates it, extracts
embedded text from the uploaded bytes, and returns the extracted text
plus metadata. This endpoint processes the upload and does not persist
it to permanent storage.
"""

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    PDF_SIGNATURE,
)
from app.ml.extraction import PDFExtractionError, extract_text_from_pdf

router = APIRouter()

CHUNK_SIZE = 1024 * 1024  # 1 MB chunks for size enforcement while reading


def _has_allowed_extension(filename: str) -> bool:
    """Return True if filename ends with a permitted extension."""
    return any(
        filename.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS
    )


@router.post(
    "/resumes/upload",
    summary="Upload a PDF resume and extract its text",
    description=(
        "Upload a PDF resume (max 10 MB). Returns the extracted text, "
        "page count, and extraction status. Encrypted or corrupt PDFs "
        "are rejected. This endpoint does not persist uploaded files."
    ),
)
async def upload_resume(file: UploadFile = File(...)):
    """Validate and extract text from an uploaded PDF resume."""
    # 1. Filename extension check
    if not file.filename or not _has_allowed_extension(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type: only .pdf files are accepted",
        )

    # 2. Content-Type check (defense in depth; signature is authoritative)
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid content type: application/pdf is required",
        )

    # 3. Read in chunks while enforcing the 10 MB limit before processing
    chunks = []
    total_size = 0
    while True:
        chunk = await file.read(CHUNK_SIZE)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"File too large: maximum {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB"
                ),
            )
        chunks.append(chunk)

    file_bytes = b"".join(chunks)

    # 4. Empty file check
    if total_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file: the uploaded PDF contains no data",
        )

    # 5. PDF signature check (%PDF-)
    if not file_bytes.startswith(PDF_SIGNATURE):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file: missing PDF signature",
        )

    # 6. Extract text (handles encryption and corrupt PDFs internally)
    try:
        result = extract_text_from_pdf(file_bytes)
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    return {
        "filename": file.filename,
        "content_type": file.content_type,
        "size_bytes": total_size,
        "text": result["text"],
        "page_count": result["page_count"],
        "text_extracted": result["text_extracted"],
    }