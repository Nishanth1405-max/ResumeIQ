"""Unit tests for the cosine similarity module."""

from unittest.mock import patch

import pytest
from scipy.sparse import csr_matrix, issparse

from app.ml.similarity import (
    compute_cosine_similarity,
    compute_resume_job_similarity,
)
from app.ml.vectorization import vectorize_resume_job_pair


# --- compute_cosine_similarity ---


def test_compute_cosine_similarity_normal_pair():
    """Normal non-zero vectors produce a similarity score in [0.0, 1.0]."""
    resume = csr_matrix([[1.0, 0.0, 1.0]])
    job = csr_matrix([[0.0, 1.0, 1.0]])
    result = compute_cosine_similarity(resume, job)

    assert result["is_zero_vector"] is False
    assert 0.0 <= result["similarity_score"] <= 1.0
    assert result["resume_vector_shape"] == (1, 3)
    assert result["job_vector_shape"] == (1, 3)


def test_compute_cosine_similarity_identical_vectors_score_one():
    """Identical vectors produce a similarity score of exactly 1.0."""
    vector = csr_matrix([[1.0, 2.0, 3.0]])
    result = compute_cosine_similarity(vector, vector)

    assert result["similarity_score"] == 1.0
    assert result["is_zero_vector"] is False


def test_compute_cosine_similarity_orthogonal_vectors_score_zero():
    """Orthogonal non-zero vectors produce a similarity score of 0.0."""
    resume = csr_matrix([[1.0, 0.0]])
    job = csr_matrix([[0.0, 1.0]])
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is False


def test_compute_cosine_similarity_zero_resume_vector():
    """A zero resume vector returns 0.0 with is_zero_vector True."""
    resume = csr_matrix((1, 3))
    job = csr_matrix([[1.0, 2.0, 3.0]])
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


def test_compute_cosine_similarity_zero_job_vector():
    """A zero job vector returns 0.0 with is_zero_vector True."""
    resume = csr_matrix([[1.0, 2.0, 3.0]])
    job = csr_matrix((1, 3))
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


def test_compute_cosine_similarity_both_zero_vectors():
    """Two zero vectors return 0.0 with is_zero_vector True."""
    resume = csr_matrix((1, 3))
    job = csr_matrix((1, 3))
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True


def test_compute_cosine_similarity_empty_vocabulary():
    """Vectors with zero features (empty vocabulary) return 0.0."""
    resume = csr_matrix((1, 0))
    job = csr_matrix((1, 0))
    result = compute_cosine_similarity(resume, job)

    assert result["similarity_score"] == 0.0
    assert result["is_zero_vector"] is True
    assert result["resume_vector_shape"] == (1, 0)
    assert result["job_vector_shape"] == (1, 0)


def test_compute_cosine_similarity_non_sparse_resume_raises_type_error():
    """A non-sparse resume vector raises TypeError."""
    job = csr_matrix([[1.0, 2.0]])
    with pytest.raises(TypeError):
        compute_cosine_similarity([[1.0, 2.0]], job)


def test_compute_cosine_similarity_non_sparse_job_raises_type_error():
    """A non-sparse job vector raises TypeError."""
    resume = csr_matrix([[1.0, 2.0]])
    with pytest.raises(TypeError):
        compute_cosine_similarity(resume, [[1.0, 2.0]])


def test_compute_cosine_similarity_resume_not_one_row_raises_value_error():
    """A resume vector with more than one row raises ValueError."""
    resume = csr_matrix([[1.0, 2.0], [3.0, 4.0]])
    job = csr_matrix([[1.0, 2.0]])
    with pytest.raises(ValueError):
        compute_cosine_similarity(resume, job)


def test_compute_cosine_similarity_job_not_one_row_raises_value_error():
    """A job vector with more than one row raises ValueError."""
    resume = csr_matrix([[1.0, 2.0]])
    job = csr_matrix([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        compute_cosine_similarity(resume, job)


def test_compute_cosine_similarity_mismatched_columns_raises_value_error():
    """Vectors with different column counts raise ValueError."""
    resume = csr_matrix([[1.0, 2.0, 3.0]])
    job = csr_matrix([[1.0, 2.0]])
    with pytest.raises(ValueError):
        compute_cosine_similarity(resume, job)


# --- compute_resume_job_similarity ---


def test_compute_resume_job_similarity_normal_pair():
    """A normal vectorization result produces a score plus passthrough flags."""
    result = vectorize_resume_job_pair("Python developer", "Python engineer")
    sim = compute_resume_job_similarity(result)

    assert "similarity_score" in sim
    assert 0.0 <= sim["similarity_score"] <= 1.0
    assert sim["resume_is_empty"] is False
    assert sim["job_is_empty"] is False
    assert sim["is_zero_vector"] is False


def test_compute_resume_job_similarity_empty_resume():
    """An empty resume yields score 0.0 with resume_is_empty True."""
    result = vectorize_resume_job_pair("", "Python developer")
    sim = compute_resume_job_similarity(result)

    assert sim["similarity_score"] == 0.0
    assert sim["is_zero_vector"] is True
    assert sim["resume_is_empty"] is True
    assert sim["job_is_empty"] is False


def test_compute_resume_job_similarity_both_empty():
    """Both documents empty yields score 0.0 with both flags True."""
    result = vectorize_resume_job_pair("", "")
    sim = compute_resume_job_similarity(result)

    assert sim["similarity_score"] == 0.0
    assert sim["is_zero_vector"] is True
    assert sim["resume_is_empty"] is True
    assert sim["job_is_empty"] is True


def test_compute_resume_job_similarity_not_dict_raises_type_error():
    """A non-dict input raises TypeError."""
    with pytest.raises(TypeError):
        compute_resume_job_similarity("not a dict")


def test_compute_resume_job_similarity_missing_keys_raises_value_error():
    """Missing required keys raise ValueError."""
    result = {
        "resume_vector": csr_matrix([[1.0, 2.0]]),
        "job_vector": csr_matrix([[1.0, 2.0]]),
        # "resume_is_empty" and "job_is_empty" are intentionally absent
    }
    with pytest.raises(ValueError):
        compute_resume_job_similarity(result)


def test_compute_resume_job_similarity_non_bool_flags_raise_type_error():
    """Non-bool empty flags raise TypeError."""
    result = {
        "resume_vector": csr_matrix([[1.0, 2.0]]),
        "job_vector": csr_matrix([[1.0, 2.0]]),
        "resume_is_empty": "yes",
        "job_is_empty": False,
    }
    with pytest.raises(TypeError):
        compute_resume_job_similarity(result)


def test_compute_resume_job_similarity_non_sparse_job_vector_raises_type_error():
    """A job_vector that is a Python list instead of sparse raises TypeError."""
    result = {
        "resume_vector": csr_matrix([[1.0, 2.0]]),
        "job_vector": [[1.0, 2.0]],
        "resume_is_empty": False,
        "job_is_empty": False,
    }
    with pytest.raises(TypeError):
        compute_resume_job_similarity(result)


def test_compute_resume_job_similarity_non_bool_job_is_empty_raises_type_error():
    """A job_is_empty set to an invalid value such as 1 raises TypeError."""
    result = {
        "resume_vector": csr_matrix([[1.0, 2.0]]),
        "job_vector": csr_matrix([[1.0, 2.0]]),
        "resume_is_empty": False,
        "job_is_empty": 1,
    }
    with pytest.raises(TypeError):
        compute_resume_job_similarity(result)


# --- sparse preservation ---


def test_cosine_similarity_sparse_preserved():
    """Function does not densify the original sparse matrix instances.

    Only resume_vector and job_vector are guarded against toarray(); the
    csr_matrix class is not patched globally.
    """
    result = vectorize_resume_job_pair("Python developer", "Python engineer")
    resume_vector = result["resume_vector"]
    job_vector = result["job_vector"]

    assert issparse(resume_vector)
    assert issparse(job_vector)

    def _guard_toarray(*args, **kwargs):
        raise AssertionError("Matrix was densified via toarray()")

    with patch.object(resume_vector, "toarray", _guard_toarray), patch.object(
        job_vector, "toarray", _guard_toarray
    ):
        sim = compute_cosine_similarity(resume_vector, job_vector)

    assert 0.0 <= sim["similarity_score"] <= 1.0
    assert issparse(resume_vector)
    assert issparse(job_vector)
