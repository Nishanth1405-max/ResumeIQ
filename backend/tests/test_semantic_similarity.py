"""Unit tests for semantic cosine similarity.

No model is loaded; embeddings are constructed directly with numpy.
"""

import numpy as np
import pytest

from app.ml.semantic_embedding import EMBEDDING_DIMENSION
from app.ml.semantic_similarity import (
    compute_cosine_similarity,
    compute_semantic_similarity,
)


# --- Helpers ---


def _embedding(value: float = 0.5) -> np.ndarray:
    """Return a 1-D array of shape (EMBEDDING_DIMENSION,) filled with value."""
    return np.full(EMBEDDING_DIMENSION, value, dtype=np.float32)


# --- compute_cosine_similarity: normal pairs ---


def test_compute_cosine_similarity_normal_pair():
    """Normal non-zero embeddings produce a score in [-1.0, 1.0]."""
    resume = _embedding(0.5)
    job = _embedding(0.3)
    result = compute_cosine_similarity(resume, job)

    assert result["is_zero_vector"] is False
    assert -1.0 <= result["similarity_score"] <= 1.0
    assert result["resume_embedding_shape"] == (EMBEDDING_DIMENSION,)
    assert result["job_embedding_shape"] == (EMBEDDING_DIMENSION,)


def test_compute_cosine_similarity_identical_score_one():
    """Identical embeddings produce a score of exactly 1.0."""
    vector = _embedding(1.0)
    result = compute_cosine_similarity(vector, vector)

    assert result["similarity_score"] == pytest.approx(1.0, abs=1e-6)
    assert result["is_zero_vector"] is False


def test_compute_cosine_similarity_opposite_score_minus_one():
    """Opposite embeddings produce a score of exactly -1.0."""
    resume = _embedding(1.0)
    job = _embedding(-1.0)
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == pytest.approx(-1.0, abs=1e-6)
    assert result["is_zero_vector"] is False


def test_compute_cosine_similarity_orthogonal_score_zero():
    """Orthogonal non-zero embeddings produce a score of 0.0."""
    resume = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    resume[0] = 1.0
    job = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    job[1] = 1.0
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is False


# --- compute_cosine_similarity: empty / zero inputs ---


def test_compute_cosine_similarity_none_resume():
    """None resume embedding returns 0.0 with is_zero_vector True."""
    job = _embedding()
    result = compute_cosine_similarity(None, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True
    assert result["resume_embedding_shape"] is None


def test_compute_cosine_similarity_none_job():
    """None job embedding returns 0.0 with is_zero_vector True."""
    resume = _embedding()
    result = compute_cosine_similarity(resume, None)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True
    assert result["job_embedding_shape"] is None


def test_compute_cosine_similarity_both_none():
    """Both None embeddings return 0.0 with is_zero_vector True."""
    result = compute_cosine_similarity(None, None)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True
    assert result["resume_embedding_shape"] is None
    assert result["job_embedding_shape"] is None


def test_compute_cosine_similarity_zero_resume_vector():
    """All-zero resume vector returns 0.0 with is_zero_vector True."""
    resume = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    job = _embedding()
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


def test_compute_cosine_similarity_zero_job_vector():
    """All-zero job vector returns 0.0 with is_zero_vector True."""
    resume = _embedding()
    job = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


# --- compute_cosine_similarity: non-finite values ---


def test_compute_cosine_similarity_nan_resume():
    """NaN in resume embedding returns 0.0 with is_zero_vector True."""
    resume = _embedding()
    resume[0] = np.nan
    job = _embedding()
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


def test_compute_cosine_similarity_inf_job():
    """Inf in job embedding returns 0.0 with is_zero_vector True."""
    resume = _embedding()
    job = _embedding()
    job[0] = np.inf
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


# --- compute_cosine_similarity: invalid inputs ---


def test_compute_cosine_similarity_non_numpy_resume_raises_type_error():
    """A non-numpy resume embedding raises TypeError."""
    job = _embedding()
    with pytest.raises(TypeError):
        compute_cosine_similarity([1.0, 2.0], job)


def test_compute_cosine_similarity_non_numpy_job_raises_type_error():
    """A non-numpy job embedding raises TypeError."""
    resume = _embedding()
    with pytest.raises(TypeError):
        compute_cosine_similarity(resume, [1.0, 2.0])


def test_compute_cosine_similarity_wrong_dim_raises_value_error():
    """Embedding with wrong dimension raises ValueError."""
    resume = np.zeros(128, dtype=np.float32)
    job = _embedding()
    with pytest.raises(ValueError):
        compute_cosine_similarity(resume, job)


def test_compute_cosine_similarity_wrong_ndim_raises_value_error():
    """2-D embedding raises ValueError (not flattened)."""
    resume = np.zeros((1, EMBEDDING_DIMENSION), dtype=np.float32)
    job = _embedding()
    with pytest.raises(ValueError):
        compute_cosine_similarity(resume, job)


# --- compute_semantic_similarity wrapper ---


def test_compute_semantic_similarity_normal_pair():
    """A normal dict produces a score plus passthrough flags."""
    semantic_result = {
        "resume_embedding": _embedding(),
        "job_embedding": _embedding(),
        "resume_is_empty": False,
        "job_is_empty": False,
    }
    sim = compute_semantic_similarity(semantic_result)

    assert "similarity_score" in sim
    assert -1.0 <= sim["similarity_score"] <= 1.0
    assert sim["resume_is_empty"] is False
    assert sim["job_is_empty"] is False


def test_compute_semantic_similarity_empty_resume():
    """An empty resume yields score 0.0 with resume_is_empty True."""
    semantic_result = {
        "resume_embedding": None,
        "job_embedding": _embedding(),
        "resume_is_empty": True,
        "job_is_empty": False,
    }
    sim = compute_semantic_similarity(semantic_result)

    assert sim["similarity_score"] == 0.0
    assert sim["is_zero_vector"] is True
    assert sim["resume_is_empty"] is True
    assert sim["job_is_empty"] is False


def test_compute_semantic_similarity_not_dict_raises_type_error():
    """A non-dict input raises TypeError."""
    with pytest.raises(TypeError):
        compute_semantic_similarity("not a dict")


def test_compute_semantic_similarity_missing_keys_raises_value_error():
    """Missing required keys raise ValueError."""
    result = {
        "resume_embedding": _embedding(),
        "job_embedding": _embedding(),
        # "resume_is_empty" and "job_is_empty" are intentionally absent
    }
    with pytest.raises(ValueError):
        compute_semantic_similarity(result)


def test_compute_semantic_similarity_non_bool_flags_raise_type_error():
    """Non-bool empty flags raise TypeError."""
    result = {
        "resume_embedding": _embedding(),
        "job_embedding": _embedding(),
        "resume_is_empty": "yes",
        "job_is_empty": False,
    }
    with pytest.raises(TypeError):
        compute_semantic_similarity(result)
