"""Integration tests for the matching engine module."""

import pytest

from app.ml.matching_engine import compute_resume_job_match
from app.ml.skill_extraction import extract_skills


def test_compute_resume_job_match_normal_pair():
    """Normal resume and job description produce similarity and skill-gap results."""
    resume_text = "Python developer with React.js and PostgreSQL experience"
    job_text = "Senior Python engineer with React.js and AWS skills"
    result = compute_resume_job_match(resume_text, job_text)

    assert result["resume_text"] == resume_text
    assert result["job_description_text"] == job_text
    assert isinstance(result["similarity_score"], float)
    assert 0.0 <= result["similarity_score"] <= 1.0
    assert isinstance(result["skill_coverage_ratio"], float)
    assert 0.0 <= result["skill_coverage_ratio"] <= 1.0
    assert isinstance(result["resume_skills"], list)
    assert isinstance(result["job_skills"], list)
    assert result["resume_is_empty"] is False
    assert result["job_is_empty"] is False
    assert result["resume_preprocessed"] != ""
    assert result["job_preprocessed"] != ""


def test_compute_resume_job_match_identical_texts():
    """Identical resume and job texts yield similarity_score 1.0 and full coverage."""
    text = "Python developer with React.js and PostgreSQL experience"
    result = compute_resume_job_match(text, text)

    assert result["similarity_score"] == 1.0
    assert result["similarity"]["is_zero_vector"] is False
    assert result["skill_gap"]["skill_coverage_ratio"] == 1.0
    assert result["skill_gap"]["missing_skills"] == []
    assert result["skill_gap"]["extra_skills"] == []
    # Every job skill name must appear in matched_skills
    job_skill_names = {s["skill"] for s in result["job_skills"]}
    assert set(result["skill_gap"]["matched_skills"]) == job_skill_names


def test_compute_resume_job_match_empty_resume():
    """Empty resume yields zero similarity and all job skills missing."""
    resume_text = ""
    job_text = "Python developer with React.js skills"
    result = compute_resume_job_match(resume_text, job_text)

    assert result["similarity_score"] == 0.0
    assert result["similarity"]["is_zero_vector"] is True
    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is False
    assert result["skill_gap"]["matched_skills"] == []
    assert (
        result["skill_gap"]["missing_skills"]
        == [s["skill"] for s in result["job_skills"]]
    )
    assert result["skill_gap"]["extra_skills"] == []
    assert result["skill_gap"]["skill_coverage_ratio"] == 0.0


def test_compute_resume_job_match_empty_job():
    """Empty job yields zero similarity and all resume skills extra."""
    resume_text = "Python developer with React.js skills"
    job_text = ""
    result = compute_resume_job_match(resume_text, job_text)

    assert result["similarity_score"] == 0.0
    assert result["similarity"]["is_zero_vector"] is True
    assert result["resume_is_empty"] is False
    assert result["job_is_empty"] is True
    assert result["skill_gap"]["matched_skills"] == []
    assert result["skill_gap"]["missing_skills"] == []
    assert (
        result["skill_gap"]["extra_skills"]
        == [s["skill"] for s in result["resume_skills"]]
    )
    assert result["skill_gap"]["skill_coverage_ratio"] == 0.0


def test_compute_resume_job_match_both_empty():
    """Both inputs empty yields zero similarity and zero coverage."""
    result = compute_resume_job_match("", "")

    assert result["similarity_score"] == 0.0
    assert result["similarity"]["is_zero_vector"] is True
    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is True
    assert result["skill_gap"]["matched_skills"] == []
    assert result["skill_gap"]["missing_skills"] == []
    assert result["skill_gap"]["extra_skills"] == []
    assert result["skill_gap"]["required_skill_count"] == 0
    assert result["skill_gap"]["matched_skill_count"] == 0
    assert result["skill_gap"]["skill_coverage_ratio"] == 0.0


def test_compute_resume_job_match_none_inputs():
    """None inputs are treated as empty strings without crashing."""
    result = compute_resume_job_match(None, None)

    assert result["resume_text"] == ""
    assert result["job_description_text"] == ""
    assert result["resume_preprocessed"] == ""
    assert result["job_preprocessed"] == ""
    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is True
    assert result["similarity_score"] == 0.0
    assert result["skill_coverage_ratio"] == 0.0
    assert result["skill_gap"]["matched_skills"] == []
    assert result["skill_gap"]["missing_skills"] == []
    assert result["skill_gap"]["extra_skills"] == []


def test_compute_resume_job_match_none_resume_with_job():
    """None resume against populated job is handled gracefully."""
    job_text = "Python developer with React.js skills"
    result = compute_resume_job_match(None, job_text)

    assert result["resume_text"] == ""
    assert result["job_description_text"] == job_text
    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is False
    assert result["skill_gap"]["matched_skills"] == []
    assert (
        result["skill_gap"]["missing_skills"]
        == [s["skill"] for s in result["job_skills"]]
    )
    assert result["skill_gap"]["skill_coverage_ratio"] == 0.0


def test_compute_resume_job_match_disjoint_skills():
    """Completely disjoint skill sets yield zero coverage."""
    resume_text = "Ruby developer with Rust and Go experience"
    job_text = "Python engineer with React.js and Django skills"
    result = compute_resume_job_match(resume_text, job_text)

    assert result["skill_gap"]["matched_skills"] == []
    assert (
        result["skill_gap"]["missing_skills"]
        == [s["skill"] for s in result["job_skills"]]
    )
    assert result["skill_gap"]["skill_coverage_ratio"] == 0.0


def test_compute_resume_job_match_skill_extraction():
    """Extracted skills in output match direct extract_skills() calls on preprocessed text."""
    resume_text = "Python developer with React.js and PostgreSQL"
    job_text = "Python engineer with AWS and Docker"
    result = compute_resume_job_match(resume_text, job_text)

    expected_resume_skills = extract_skills(result["resume_preprocessed"])
    expected_job_skills = extract_skills(result["job_preprocessed"])

    assert result["resume_skills"] == expected_resume_skills
    assert result["job_skills"] == expected_job_skills


def test_compute_resume_job_match_preprocessed_text():
    """Preprocessed text in output is cleaned and whitespace-normalized."""
    resume_text = "Python   developer  \n\n with  React.js"
    job_text = "Senior   Python   engineer"
    result = compute_resume_job_match(resume_text, job_text)

    assert "  " not in result["resume_preprocessed"]
    assert "\n\n" not in result["resume_preprocessed"]
    assert result["resume_preprocessed"] == result["resume_preprocessed"].strip()
    assert result["job_preprocessed"] == result["job_preprocessed"].strip()


def test_compute_resume_job_match_invalid_input_types():
    """Non-str and non-None inputs raise TypeError."""
    with pytest.raises(TypeError):
        compute_resume_job_match(123, "Python developer")
    with pytest.raises(TypeError):
        compute_resume_job_match("Python developer", 456)
    with pytest.raises(TypeError):
        compute_resume_job_match(["Python"], None)
    with pytest.raises(TypeError):
        compute_resume_job_match(None, {"job": "desc"})


def test_compute_resume_job_match_similarity_nested_structure():
    """Nested similarity dict contains keys from compute_resume_job_similarity."""
    result = compute_resume_job_match("Python developer", "Python engineer")

    assert "similarity_score" in result["similarity"]
    assert "is_zero_vector" in result["similarity"]
    assert "resume_vector_shape" in result["similarity"]
    assert "job_vector_shape" in result["similarity"]
    assert "resume_is_empty" in result["similarity"]
    assert "job_is_empty" in result["similarity"]
    assert result["similarity"]["resume_is_empty"] is False
    assert result["similarity"]["job_is_empty"] is False


def test_compute_resume_job_match_skill_gap_nested_structure():
    """Nested skill_gap dict contains keys from compute_skill_gap."""
    result = compute_resume_job_match(
        "Python developer with React.js", "Python engineer with Go"
    )

    assert "matched_skills" in result["skill_gap"]
    assert "missing_skills" in result["skill_gap"]
    assert "extra_skills" in result["skill_gap"]
    assert "required_skill_count" in result["skill_gap"]
    assert "matched_skill_count" in result["skill_gap"]
    assert "missing_skill_count" in result["skill_gap"]
    assert "skill_coverage_ratio" in result["skill_gap"]


def test_compute_resume_job_match_convenience_aliases():
    """Top-level aliases match their nested values."""
    result = compute_resume_job_match("Python developer", "Python engineer")

    assert result["similarity_score"] == result["similarity"]["similarity_score"]
    assert (
        result["skill_coverage_ratio"]
        == result["skill_gap"]["skill_coverage_ratio"]
    )


def test_compute_resume_job_match_end_to_end_consistency():
    """Full result is internally consistent across nested results and top-level fields."""
    resume_text = "Python developer with React.js and PostgreSQL experience"
    job_text = "Senior Python engineer with React.js and AWS skills"
    result = compute_resume_job_match(resume_text, job_text)

    # Top-level aliases match nested values
    assert result["similarity_score"] == result["similarity"]["similarity_score"]
    assert (
        result["skill_coverage_ratio"]
        == result["skill_gap"]["skill_coverage_ratio"]
    )

    # Skill gap counts match list lengths
    assert (
        result["skill_gap"]["matched_skill_count"]
        == len(result["skill_gap"]["matched_skills"])
    )
    assert (
        result["skill_gap"]["missing_skill_count"]
        == len(result["skill_gap"]["missing_skills"])
    )
    assert result["skill_gap"]["required_skill_count"] == len(result["job_skills"])

    # Coverage ratio consistency
    required = result["skill_gap"]["required_skill_count"]
    if required == 0:
        assert result["skill_gap"]["skill_coverage_ratio"] == 0.0
    else:
        assert (
            abs(
                result["skill_gap"]["skill_coverage_ratio"]
                - result["skill_gap"]["matched_skill_count"] / required
            )
            < 1e-12
        )

    # No skill appears in more than one category list
    matched_set = set(result["skill_gap"]["matched_skills"])
    missing_set = set(result["skill_gap"]["missing_skills"])
    extra_set = set(result["skill_gap"]["extra_skills"])
    assert matched_set & missing_set == set()
    assert matched_set & extra_set == set()
    assert missing_set & extra_set == set()
