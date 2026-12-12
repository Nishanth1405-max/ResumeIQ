"""Cosine similarity for resume and job-description semantic embeddings.

Computes cosine similarity between dense embedding vectors produced by
the pretrained all-MiniLM-L6-v2 model (see app.ml.semantic_embedding).
This module is entirely independent of the existing TF-IDF pipeline in
app.ml.similarity and app.ml.vectorization.

Handles zero vectors, empty inputs, and non-finite values safely,
returning 0.0 instead of NaN or division errors. No training or
fine-tuning is performed; embeddings come from a purely pretrained model.
"""

import numpy as np

from app.ml.semantic_embedding import EMBEDDING_DIMENSION


def compute_cosine_similarity(
    resume_embedding: np.ndarray | None,
    job_embedding: np.ndarray | None,
) -> dict:
    """Compute cosine similarity between a resume embedding and a job embedding.

    Args:
        resume_embedding: 1-D numpy array of shape (EMBEDDING_DIMENSION,),
            or None if the resume text was empty/whitespace-only.
        job_embedding: 1-D numpy array of shape (EMBEDDING_DIMENSION,),
            or None if the job description text was empty/whitespace-only.

    Returns:
        A dict with:
            similarity_score: float in [-1.0, 1.0]. Returns 0.0 if either
                embedding is None, all zeros, or contains non-finite values.
            is_zero_vector: bool, True if either embedding is None, all
                zeros, or contains non-finite values.
            resume_embedding_shape: tuple or None, shape of the resume
                embedding (None if the input was None).
            job_embedding_shape: tuple or None, shape of the job embedding
                (None if the input was None).

    Raises:
        TypeError: if either input is not a numpy array or None.
        ValueError: if either embedding is not a 1-D array of shape
            (EMBEDDING_DIMENSION,).
    """
    # --- Input type validation ---
    if resume_embedding is not None and not isinstance(resume_embedding, np.ndarray):
        raise TypeError(
            f"resume_embedding must be a numpy array or None, "
            f"got {type(resume_embedding).__name__}"
        )
    if job_embedding is not None and not isinstance(job_embedding, np.ndarray):
        raise TypeError(
            f"job_embedding must be a numpy array or None, "
            f"got {type(job_embedding).__name__}"
        )

    resume_shape = None if resume_embedding is None else resume_embedding.shape
    job_shape = None if job_embedding is None else job_embedding.shape

    # --- Missing / empty input handling ---
    if resume_embedding is None or job_embedding is None:
        return {
            "similarity_score": 0.0,
            "is_zero_vector": True,
            "resume_embedding_shape": resume_shape,
            "job_embedding_shape": job_shape,
        }

    # --- Shape validation ---
    if (
        resume_embedding.ndim != 1
        or resume_embedding.shape[0] != EMBEDDING_DIMENSION
    ):
        raise ValueError(
            f"resume_embedding must be a 1-D array of shape "
            f"({EMBEDDING_DIMENSION},), "
            f"got shape {resume_embedding.shape}"
        )
    if (
        job_embedding.ndim != 1
        or job_embedding.shape[0] != EMBEDDING_DIMENSION
    ):
        raise ValueError(
            f"job_embedding must be a 1-D array of shape "
            f"({EMBEDDING_DIMENSION},), "
            f"got shape {job_embedding.shape}"
        )

    # --- Finiteness validation ---
    if not np.isfinite(resume_embedding).all():
        return {
            "similarity_score": 0.0,
            "is_zero_vector": True,
            "resume_embedding_shape": resume_shape,
            "job_embedding_shape": job_shape,
        }
    if not np.isfinite(job_embedding).all():
        return {
            "similarity_score": 0.0,
            "is_zero_vector": True,
            "resume_embedding_shape": resume_shape,
            "job_embedding_shape": job_shape,
        }

    # --- Zero-vector detection ---
    is_zero_vector = (
        not np.any(resume_embedding)
        or not np.any(job_embedding)
    )

    if is_zero_vector:
        return {
            "similarity_score": 0.0,
            "is_zero_vector": True,
            "resume_embedding_shape": resume_shape,
            "job_embedding_shape": job_shape,
        }

    # --- Cosine similarity computation ---
    resume_norm = np.linalg.norm(resume_embedding)
    job_norm = np.linalg.norm(job_embedding)

    if resume_norm == 0.0 or job_norm == 0.0:
        return {
            "similarity_score": 0.0,
            "is_zero_vector": True,
            "resume_embedding_shape": resume_shape,
            "job_embedding_shape": job_shape,
        }

    score = float(np.dot(resume_embedding, job_embedding) / (resume_norm * job_norm))

    return {
        "similarity_score": score,
        "is_zero_vector": False,
        "resume_embedding_shape": resume_shape,
        "job_embedding_shape": job_shape,
    }


def compute_semantic_similarity(
    semantic_result: dict,
) -> dict:
    """Compute cosine similarity from a semantic embedding result dict.

    Convenience wrapper around compute_cosine_similarity(). Accepts a
    dictionary containing resume and job embeddings plus emptiness flags,
    mirroring the structure returned by encode_pair().

    Args:
        semantic_result: A dict containing at least the keys
            "resume_embedding", "job_embedding", "resume_is_empty", and
            "job_is_empty". The embeddings are 1-D numpy arrays of shape
            (EMBEDDING_DIMENSION,) or None; the flags are bools.

    Returns:
        A dict with the same keys as compute_cosine_similarity(), plus:
            resume_is_empty: bool, passed through from the input dict.
            job_is_empty: bool, passed through from the input dict.

    Raises:
        TypeError: if semantic_result is not a dict, or if
            resume_is_empty/job_is_empty are not bool values.
        ValueError: if any required key is missing from the dict.
    """
    # --- Input type validation ---
    if not isinstance(semantic_result, dict):
        raise TypeError(
            f"semantic_result must be a dict, "
            f"got {type(semantic_result).__name__}"
        )

    # --- Required keys validation ---
    required_keys = (
        "resume_embedding",
        "job_embedding",
        "resume_is_empty",
        "job_is_empty",
    )
    missing_keys = [
        key
        for key in required_keys
        if key not in semantic_result
    ]
    if missing_keys:
        raise ValueError(
            f"semantic_result is missing required keys: {missing_keys}"
        )

    resume_embedding = semantic_result["resume_embedding"]
    job_embedding = semantic_result["job_embedding"]
    resume_is_empty = semantic_result["resume_is_empty"]
    job_is_empty = semantic_result["job_is_empty"]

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

    # --- Delegate to compute_cosine_similarity ---
    result = compute_cosine_similarity(resume_embedding, job_embedding)

    # --- Augment with emptiness flags ---
    result["resume_is_empty"] = resume_is_empty
    result["job_is_empty"] = job_is_empty

    return result
