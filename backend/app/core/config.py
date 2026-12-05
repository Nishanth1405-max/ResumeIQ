"""Application configuration settings.

Phase 1: plain Python class with app metadata and CORS origins for
local React development (Vite on 5173, alternative port 3000).
No pydantic-settings dependency is introduced yet to keep Phase 1
lightweight; environment-variable support can be added later.
"""

APP_NAME = "ResumeIQ Backend"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = "Intelligent Resume Analyzer and Job Matcher - API"

# CORS origins permitted during local frontend development
CORS_ORIGINS = [
    "http://localhost:5173",  # Vite default dev server
    "http://localhost:3000",  # Alternative React dev server
]

CORS_ALLOW_CREDENTIALS = True
CORS_ALLOW_METHODS = ["*"]
CORS_ALLOW_HEADERS = ["*"]

# Resume upload limits and validation
MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

ALLOWED_CONTENT_TYPES = ["application/pdf"]
ALLOWED_EXTENSIONS = [".pdf"]
PDF_SIGNATURE = b"%PDF-"