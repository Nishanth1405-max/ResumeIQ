"""Semantic embedding generation using the pretrained all-MiniLM-L6-v2 model.

Provides a lazy singleton wrapper around sentence-transformers'
SentenceTransformer. The model is loaded only on first use, never at
module import time. Embeddings are generated for resume and job
description text to support semantic similarity scoring independent of
the existing TF-IDF pipeline.

The model is purely pretrained; no training or fine-tuning is performed.
"""

from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer

# --- Constants ---
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Accepted embedding shapes from SentenceTransformer.encode(): (dim,) for a
# single string, or (1, dim) when a batch of one is returned.
_ACCEPTED_SHAPES = ((EMBEDDING_DIMENSION,), (1, EMBEDDING_DIMENSION))

# --- Module-level singleton state ---
_model: SentenceTransformer | None = None
_model_lock = Lock()


def get_embedding_model() -> SentenceTransformer:
    """Return the shared SentenceTransformer instance, loading it lazily.

    The model is loaded on first call and cached for subsequent calls.
    Loading is thread-safe via a double-checked lock. The model is never
    loaded at module import time; it is purely pretrained (no training
    or fine-tuning).

    Returns:
        A loaded SentenceTransformer instance for all-MiniLM-L6-v2.

    Raises:
        RuntimeError: if the model cannot be loaded (propagated from
            SentenceTransformer constructor).
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = SentenceTransformer(MODEL_NAME)
    return _model


def is_model_loaded() -> bool:
    """Return True if the embedding model has already been loaded."""
    return _model is not None


def _validate_embedding(embedding: np.ndarray) -> np.ndarray:
    """Validate embedding shape and finiteness, returning a 1-D view.

    Accepts only shape (384,) or (1, 384). Rejects NaN and infinity.
    Does not flatten or reshape unexpected dimensions.

    Args:
        embedding: Numpy array produced by SentenceTransformer.encode().

    Returns:
        A 1-D numpy array of shape (384,).

    Raises:
        ValueError: if the shape is not (384,) or (1, 384), or if the
            embedding contains NaN or infinite values.
    """
    if embedding.shape not in _ACCEPTED_SHAPES:
        raise ValueError(
            f"Expected embedding shape (384,) or (1, 384), "
            f"got {embedding.shape}"
        )

    if not np.isfinite(embedding).all():
        raise ValueError(
            "Embedding contains non-finite values (NaN or infinity)"
        )

    if embedding.ndim == 2:
        return embedding[0]
    return embedding


def encode_text(text: str | None) -> np.ndarray | None:
    """Encode a single text string into a dense embedding.

    Args:
        text: Input text. None or whitespace-only returns None without
            attempting to encode.

    Returns:
        A 1-D numpy array of shape (EMBEDDING_DIMENSION,), or None if
        the input is empty or whitespace-only.

    Raises:
        TypeError: if text is not a str or None.
        ValueError: if the produced embedding does not have the expected
            shape (384,) or (1, 384), or contains non-finite values.
        RuntimeError: if the model fails to load or encode (propagated
            from SentenceTransformer.encode()).
    """
    # --- Input validation ---
    if text is None:
        return None
    if not isinstance(text, str):
        raise TypeError(
            f"text must be str or None, got {type(text).__name__}"
        )
    if not text.strip():
        return None

    # --- Encode via the lazily-loaded model ---
    model = get_embedding_model()
    embedding = model.encode(text, convert_to_numpy=True)
    embedding = np.asarray(embedding, dtype=np.float32)

    return _validate_embedding(embedding)


def encode_pair(
    resume_text: str | None,
    job_description_text: str | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Encode a resume and job description pair into dense embeddings.

    Both inputs are type-validated before either is encoded, so an
    invalid input raises TypeError without loading the model or encoding
    the other input. Both texts are encoded with the same model instance
    so their embeddings live in the same vector space. Empty or
    whitespace-only inputs yield None for that side without encoding.

    Args:
        resume_text: Resume text (or None).
        job_description_text: Job description text (or None).

    Returns:
        A tuple (resume_embedding, job_embedding). Each element is a
        1-D numpy array of shape (EMBEDDING_DIMENSION,) or None if the
        corresponding input was empty/whitespace-only.

    Raises:
        TypeError: if either input is not a str or None (raised before
            any model loading or encoding).
        ValueError: if an embedding has the wrong shape or contains
            non-finite values.
        RuntimeError: if the model fails to load or encode.
    """
    # --- Validate both inputs before loading the model or encoding ---
    if resume_text is not None and not isinstance(resume_text, str):
        raise TypeError(
            f"resume_text must be str or None, "
            f"got {type(resume_text).__name__}"
        )
    if (
        job_description_text is not None
        and not isinstance(job_description_text, str)
    ):
        raise TypeError(
            f"job_description_text must be str or None, "
            f"got {type(job_description_text).__name__}"
        )

    resume_embedding = encode_text(resume_text)
    job_embedding = encode_text(job_description_text)
    return resume_embedding, job_embedding


def reset_model_for_testing() -> None:
    """Reset the cached model so tests can reload or re-mock it.

    Thread-safe: acquires _model_lock before clearing the singleton.
    """
    global _model
    with _model_lock:
        _model = None
