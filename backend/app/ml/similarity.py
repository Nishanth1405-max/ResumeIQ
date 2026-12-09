"""Cosine similarity for resume and job-description TF-IDF vectors.

Computes cosine similarity between pre-vectorized resume and job-description
TF-IDF vectors using scikit-learn's cosine_similarity. Reuses the sparse
vectors produced by app.ml.vectorization without re-vectorizing the text.

Handles zero vectors and empty vocabulary safely, returning 0.0 instead of
NaN or division errors. Preserves sparse CSR matrix efficiency throughout
-- no densification of vectors.

Only sklearn.metrics.pairwise.cosine_similarity and scipy.sparse are used.
No skill matching or semantic embeddings are implemented.
"""

from scipy.sparse import csr_matrix, issparse
from sklearn.metrics.pairwise import cosine_similarity


def compute_cosine_similarity(
    resume_vector: csr_matrix,
    job_vector: csr_matrix,
) -> dict:
    """Compute cosine similarity between a resume vector and a job vector.

    Zero vectors and empty vocabulary return a similarity_score of 0.0.
    Invalid inputs raise TypeError or ValueError.

    Args:
        resume_vector: Sparse CSR matrix of shape (1, n_features).
        job_vector: Sparse CSR matrix of shape (1, n_features).

    Returns:
        A dict with:
            similarity_score: float in [0.0, 1.0]. Returns 0.0 if either
                vector is all zeros or the vocabulary is empty.
            is_zero_vector: bool, True if either vector has no non-zero
                entries or the vocabulary is empty.
            resume_vector_shape: tuple, shape of the resume vector.
            job_vector_shape: tuple, shape of the job vector.

    Raises:
        TypeError: if either input is not a sparse matrix.
        ValueError: if either vector does not have exactly 1 row, or if
            the vectors have different numbers of columns.
    """
    # --- Input type validation ---
    if not issparse(resume_vector):
        raise TypeError(
            f"resume_vector must be a sparse matrix, "
            f"got {type(resume_vector).__name__}"
        )
    if not issparse(job_vector):
        raise TypeError(
            f"job_vector must be a sparse matrix, "
            f"got {type(job_vector).__name__}"
        )

    # --- Shape validation ---
    if resume_vector.shape[0] != 1:
        raise ValueError(
            f"resume_vector must have exactly 1 row, "
            f"got {resume_vector.shape[0]}"
        )
    if job_vector.shape[0] != 1:
        raise ValueError(
            f"job_vector must have exactly 1 row, "
            f"got {job_vector.shape[0]}"
        )
    if resume_vector.shape[1] != job_vector.shape[1]:
        raise ValueError(
            f"resume_vector and job_vector must have the same number of "
            f"columns, got {resume_vector.shape[1]} and {job_vector.shape[1]}"
        )

    n_features = resume_vector.shape[1]

    # --- Empty vocabulary / zero vector handling ---
    is_zero_vector = (
        n_features == 0
        or resume_vector.nnz == 0
        or job_vector.nnz == 0
    )

    if is_zero_vector:
        return {
            "similarity_score": 0.0,
            "is_zero_vector": True,
            "resume_vector_shape": resume_vector.shape,
            "job_vector_shape": job_vector.shape,
        }

    # --- Compute cosine similarity ---
    score = float(cosine_similarity(resume_vector, job_vector)[0][0])
    score = max(0.0, min(1.0, score))

    return {
        "similarity_score": score,
        "is_zero_vector": False,
        "resume_vector_shape": resume_vector.shape,
        "job_vector_shape": job_vector.shape,
    }


def compute_resume_job_similarity(
    vectorization_result: dict,
) -> dict:
    """Compute cosine similarity from a vectorization result dict.

    Convenience wrapper around compute_cosine_similarity(). Accepts the
    dictionary returned by vectorize_resume_job_pair() and extracts the
    resume and job vectors for comparison.

    Args:
        vectorization_result: A dict returned by vectorize_resume_job_pair()
            containing at least the keys "resume_vector", "job_vector",
            "resume_is_empty", and "job_is_empty".

    Returns:
        A dict with the same keys as compute_cosine_similarity(), plus:
            resume_is_empty: bool, passed through from the input dict.
            job_is_empty: bool, passed through from the input dict.

    Raises:
        TypeError: if vectorization_result is not a dict, or if
            resume_vector/job_vector are not sparse matrices, or if
            resume_is_empty/job_is_empty are not bool values.
        ValueError: if any required key is missing from the dict, or if
            the vectors have invalid shapes or mismatched dimensions.
    """
    # --- Input type validation ---
    if not isinstance(vectorization_result, dict):
        raise TypeError(
            f"vectorization_result must be a dict, "
            f"got {type(vectorization_result).__name__}"
        )

    # --- Required keys validation ---
    required_keys = (
        "resume_vector",
        "job_vector",
        "resume_is_empty",
        "job_is_empty",
    )
    missing_keys = [
        key
        for key in required_keys
        if key not in vectorization_result
    ]
    if missing_keys:
        raise ValueError(
            f"vectorization_result is missing required keys: {missing_keys}"
        )

    resume_vector = vectorization_result["resume_vector"]
    job_vector = vectorization_result["job_vector"]
    resume_is_empty = vectorization_result["resume_is_empty"]
    job_is_empty = vectorization_result["job_is_empty"]

    # --- Flag type validation ---
    if not isinstance(resume_is_empty, bool):
        raise TypeError(
            f"resume_is_empty must be a bool, "
            f"got {type(resume_is_empty).__name__}"
        )
    if not isinstance(job_is_empty, bool):
        raise TypeError(
            f"job_is_empty must be a bool, "
            f"got {type(job_is_empty).__name__}"
        )

    # --- Delegate to compute_cosine_similarity for validation and scoring ---
    result = compute_cosine_similarity(resume_vector, job_vector)

    # --- Augment with preprocessing flags ---
    result["resume_is_empty"] = resume_is_empty
    result["job_is_empty"] = job_is_empty

    return result
