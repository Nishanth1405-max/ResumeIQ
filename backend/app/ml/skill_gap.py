"""Skill gap analysis between resume and job-description skills.

Compares the canonical skills extracted from a resume against those
required by a job description, identifying matched, missing, and extra
skills plus coverage metrics.

Only the Python standard library is used. Inputs are expected to be the
output of ``app.ml.skill_extraction.extract_skills()`` — lists of
``{"skill": <canonical name>, "category": <category>}`` dicts — but the
function validates and sanitizes its inputs defensively.
"""


def compute_skill_gap(resume_skills, job_skills):
    """Compare resume skills against job-description skills.

    Args:
        resume_skills: List of ``{"skill": <canonical name>,
            "category": <category>}`` dicts, or None. None is treated as
            an empty list.
        job_skills: List of ``{"skill": <canonical name>,
            "category": <category>}`` dicts, or None. None is treated as
            an empty list.

    Returns:
        A dict with:
            matched_skills: list[str] — canonical skills present in both
                the resume and job description, in job-description order.
            missing_skills: list[str] — canonical skills required by the
                job description but absent from the resume, in
                job-description order.
            extra_skills: list[str] — canonical skills present in the
                resume but not required by the job description, in
                resume order.
            required_skill_count: int — number of unique job skills.
            matched_skill_count: int — number of matched skills.
            missing_skill_count: int — number of missing skills.
            skill_coverage_ratio: float — matched / required, or 0.0 when
                there are no required skills.

    Raises:
        TypeError: if either input is not a list or None.

    Malformed list entries (non-dict items, items without a "skill" key,
    or items whose "skill" is not a non-empty string) are skipped safely.
    Canonical skill names are compared exactly; duplicates are removed
    while preserving first-appearance order.
    """
    # --- Input type validation ---
    if resume_skills is not None and not isinstance(resume_skills, list):
        raise TypeError(
            f"resume_skills must be a list or None, "
            f"got {type(resume_skills).__name__}"
        )
    if job_skills is not None and not isinstance(job_skills, list):
        raise TypeError(
            f"job_skills must be a list or None, "
            f"got {type(job_skills).__name__}"
        )

    # --- Normalize None to empty lists ---
    resume_skills = resume_skills or []
    job_skills = job_skills or []

    def _unique_canonical_skills(skills_list):
        """Extract unique, valid canonical skill names in first-appearance order.

        Only dict entries with a non-empty string "skill" value are kept.
        Names are stripped of surrounding whitespace and compared exactly
        (no case folding or alias resolution).
        """
        seen: set[str] = set()
        unique: list[str] = []
        for entry in skills_list:
            if not isinstance(entry, dict):
                continue
            skill = entry.get("skill")
            if not isinstance(skill, str) or not skill.strip():
                continue
            canonical = skill.strip()
            if canonical in seen:
                continue
            seen.add(canonical)
            unique.append(canonical)
        return unique

    resume_canonicals = _unique_canonical_skills(resume_skills)
    job_canonicals = _unique_canonical_skills(job_skills)

    resume_set = set(resume_canonicals)
    job_set = set(job_canonicals)

    matched_skills = [skill for skill in job_canonicals if skill in resume_set]
    missing_skills = [skill for skill in job_canonicals if skill not in resume_set]
    extra_skills = [skill for skill in resume_canonicals if skill not in job_set]

    required_skill_count = len(job_canonicals)
    matched_skill_count = len(matched_skills)
    missing_skill_count = len(missing_skills)

    if required_skill_count == 0:
        skill_coverage_ratio = 0.0
    else:
        skill_coverage_ratio = matched_skill_count / required_skill_count

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
        "required_skill_count": required_skill_count,
        "matched_skill_count": matched_skill_count,
        "missing_skill_count": missing_skill_count,
        "skill_coverage_ratio": skill_coverage_ratio,
    }
