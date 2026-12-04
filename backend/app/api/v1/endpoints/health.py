"""Health-check endpoint.

Phase 1: simple liveness/readiness check. Returns service status and
version so the frontend and deployment tooling can verify the backend
is running.
"""

from fastapi import APIRouter

from app.core.config import APP_NAME, APP_VERSION

router = APIRouter()


@router.get(
    "/health",
    summary="Health check",
    description="Return the current health status of the ResumeIQ backend.",
)
def health_check() -> dict:
    """Return service health metadata."""
    return {
        "status": "healthy",
        "service": APP_NAME,
        "version": APP_VERSION,
    }