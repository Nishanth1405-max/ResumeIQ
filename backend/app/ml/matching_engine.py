"""Matching engine for resume and job-description analysis.

Combines preprocessing, skill extraction, TF-IDF vectorization, cosine
similarity, and skill gap analysis into a single structured result.

Only existing app.ml modules are reused; no new ML models or external
dependencies are introduced.
"""

from app.ml.preprocessing import preprocess_text
from app.ml.skill_extraction import extract_skills
from app.ml.vectorization import vectorize_resume_job_pair
from app.ml.similarity import compute_resume_job_similarity
from app.ml.skill_gap import compute_skill_gap


def compute_resume_job_match(
    resume_text: str | None,
    job_description_text: str | None,
) -> dict:
    """Run the full resume-to-job matching pipeline.

    Args:
        resume_text: Raw resume text. None is treated as an empty string.
        job_description_text: Raw job description text. None is treated as
            an empty string.

    Returns:
        A dict with:
            resume_text: str — the original resume text (None -> "").
            job_description_text: str — the original job description text
                (None -> "").
            resume_preprocessed: str — cleaned resume text.
            job_preprocessed: str — cleaned job description text.
            resume_is_empty: bool — True if resume was empty/whitespace.
            job_is_empty: bool — True if job description was empty/whitespace.
            resume_skills: list[dict[str, str]] — skills extracted from the
                preprocessed resume text.
            job_skills: list[dict[str, str]] — skills extracted from the
                preprocessed job description text.
            similarity: dict — full result from compute_resume_job_similarity().
            skill_gap: dict — full result from compute_skill_gap().
            similarity_score: float — alias into similarity["similarity_score"].
            skill_coverage_ratio: float — alias into
                skill_gap["skill_coverage_ratio"].

    Raises:
        TypeError: if either input is not a str or None.

    Downstream exceptions (from preprocessing, vectorization, similarity,
    or skill gap computation) are propagated unchanged.
    """
    # --- Input validation ---
    if resume_text is not None and not isinstance(resume_text, str):
        raise TypeError(
            f"resume_text must be a str or None, "
            f"got {type(resume_text).__name__}"
        )
    if job_description_text is not None and not isinstance(job_description_text, str):
        raise TypeError(
            f"job_description_text must be a str or None, "
            f"got {type(job_description_text).__name__}"
        )

    # --- Normalize None to empty strings ---
    resume_text = resume_text or ""
    job_description_text = job_description_text or ""

    # --- Preprocess each text exactly once ---
    resume_preprocessed = preprocess_text(resume_text)
    job_preprocessed = preprocess_text(job_description_text)

    resume_preprocessed_text = resume_preprocessed["preprocessed"]
    job_preprocessed_text = job_preprocessed["preprocessed"]

    # --- Skill extraction from preprocessed text ---
    resume_skills = extract_skills(resume_preprocessed_text)
    job_skills = extract_skills(job_preprocessed_text)

    # --- TF-IDF vectorization using preprocessed text (no double cleaning) ---
    vectorization_result = vectorize_resume_job_pair(
        resume_preprocessed_text,
        job_preprocessed_text,
        preprocess=False,
    )

    # --- Cosine similarity from shared TF-IDF vectors ---
    similarity = compute_resume_job_similarity(vectorization_result)

    # --- Skill gap analysis ---
    skill_gap = compute_skill_gap(resume_skills, job_skills)

    # --- Assemble combined result ---
    return {
        "resume_text": resume_text,
        "job_description_text": job_description_text,
        "resume_preprocessed": resume_preprocessed_text,
        "job_preprocessed": job_preprocessed_text,
        "resume_is_empty": resume_preprocessed["is_empty"],
        "job_is_empty": job_preprocessed["is_empty"],
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "similarity": similarity,
        "skill_gap": skill_gap,
        "similarity_score": similarity["similarity_score"],
        "skill_coverage_ratio": skill_gap["skill_coverage_ratio"],
    }
