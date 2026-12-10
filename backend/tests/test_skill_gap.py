"""Unit tests for the skill gap analysis module."""

import pytest

from app.ml.skill_gap import compute_skill_gap


def _skill(name, category="programming_languages"):
    """Build a skill dict matching extract_skills() output shape."""
    return {"skill": name, "category": category}


def test_compute_skill_gap_partial_match():
    """Partial overlap returns matched, missing, and extra with correct counts and coverage."""
    resume = [_skill("Python"), _skill("React.js"), _skill("PostgreSQL")]
    job = [_skill("Python"), _skill("React.js"), _skill("Go"), _skill("AWS")]
    result = compute_skill_gap(resume, job)

    assert result == {
        "matched_skills": ["Python", "React.js"],
        "missing_skills": ["Go", "AWS"],
        "extra_skills": ["PostgreSQL"],
        "required_skill_count": 4,
        "matched_skill_count": 2,
        "missing_skill_count": 2,
        "skill_coverage_ratio": 0.5,
    }


def test_compute_skill_gap_exact_match():
    """Identical skill sets produce full coverage with no missing or extra skills."""
    resume = [_skill("Python"), _skill("React.js"), _skill("PostgreSQL")]
    job = [_skill("React.js"), _skill("Python"), _skill("PostgreSQL")]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == ["React.js", "Python", "PostgreSQL"]
    assert result["missing_skills"] == []
    assert result["extra_skills"] == []
    assert result["required_skill_count"] == 3
    assert result["matched_skill_count"] == 3
    assert result["missing_skill_count"] == 0
    assert result["skill_coverage_ratio"] == 1.0


def test_compute_skill_gap_empty_resume():
    """Empty resume lists all job skills as missing with zero coverage."""
    resume = []
    job = [_skill("Python"), _skill("React.js")]
    result = compute_skill_gap(resume, job)

    assert result == {
        "matched_skills": [],
        "missing_skills": ["Python", "React.js"],
        "extra_skills": [],
        "required_skill_count": 2,
        "matched_skill_count": 0,
        "missing_skill_count": 2,
        "skill_coverage_ratio": 0.0,
    }


def test_compute_skill_gap_empty_job():
    """Empty job description lists all resume skills as extra with zero coverage."""
    resume = [_skill("Python"), _skill("React.js")]
    job = []
    result = compute_skill_gap(resume, job)

    assert result == {
        "matched_skills": [],
        "missing_skills": [],
        "extra_skills": ["Python", "React.js"],
        "required_skill_count": 0,
        "matched_skill_count": 0,
        "missing_skill_count": 0,
        "skill_coverage_ratio": 0.0,
    }


def test_compute_skill_gap_both_empty():
    """Both inputs empty yields all-empty output with zero coverage."""
    result = compute_skill_gap([], [])

    assert result == {
        "matched_skills": [],
        "missing_skills": [],
        "extra_skills": [],
        "required_skill_count": 0,
        "matched_skill_count": 0,
        "missing_skill_count": 0,
        "skill_coverage_ratio": 0.0,
    }


def test_compute_skill_gap_none_inputs():
    """None inputs are treated as empty lists."""
    result = compute_skill_gap(None, None)

    assert result == {
        "matched_skills": [],
        "missing_skills": [],
        "extra_skills": [],
        "required_skill_count": 0,
        "matched_skill_count": 0,
        "missing_skill_count": 0,
        "skill_coverage_ratio": 0.0,
    }


def test_compute_skill_gap_none_resume_with_job():
    """None resume against a populated job marks every job skill missing."""
    job = [_skill("Python"), _skill("Go")]
    result = compute_skill_gap(None, job)

    assert result["matched_skills"] == []
    assert result["missing_skills"] == ["Python", "Go"]
    assert result["extra_skills"] == []
    assert result["required_skill_count"] == 2
    assert result["matched_skill_count"] == 0
    assert result["skill_coverage_ratio"] == 0.0


def test_compute_skill_gap_none_job_with_resume():
    """None job against a populated resume marks every resume skill extra."""
    resume = [_skill("Python"), _skill("Go")]
    result = compute_skill_gap(resume, None)

    assert result["matched_skills"] == []
    assert result["missing_skills"] == []
    assert result["extra_skills"] == ["Python", "Go"]
    assert result["required_skill_count"] == 0
    assert result["matched_skill_count"] == 0
    assert result["skill_coverage_ratio"] == 0.0


def test_compute_skill_gap_duplicate_skills():
    """Duplicate entries in either input are deduplicated without affecting counts."""
    resume = [_skill("Python"), _skill("Python"), _skill("React.js")]
    job = [_skill("Python"), _skill("React.js"), _skill("React.js")]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == ["Python", "React.js"]
    assert result["missing_skills"] == []
    assert result["extra_skills"] == []
    assert result["required_skill_count"] == 2
    assert result["matched_skill_count"] == 2
    assert result["skill_coverage_ratio"] == 1.0


def test_compute_skill_gap_no_overlap():
    """Completely disjoint skill sets yield zero matches and zero coverage."""
    resume = [_skill("Python"), _skill("React.js")]
    job = [_skill("Go"), _skill("Rust")]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == []
    assert result["missing_skills"] == ["Go", "Rust"]
    assert result["extra_skills"] == ["Python", "React.js"]
    assert result["required_skill_count"] == 2
    assert result["matched_skill_count"] == 0
    assert result["missing_skill_count"] == 2
    assert result["skill_coverage_ratio"] == 0.0


def test_compute_skill_gap_ordering():
    """matched_skills and missing_skills follow job order; extra_skills follows resume order."""
    resume = [_skill("C++"), _skill("Python"), _skill("SQL"), _skill("Ruby")]
    job = [_skill("Python"), _skill("SQL"), _skill("Go"), _skill("C++")]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == ["Python", "SQL", "C++"]
    assert result["missing_skills"] == ["Go"]
    assert result["extra_skills"] == ["Ruby"]


def test_compute_skill_gap_canonical_names():
    """Canonical skill names are compared exactly, so case variants do not match."""
    resume = [_skill("React.js"), _skill("Node.js")]
    job = [_skill("react"), _skill("node")]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == []
    assert result["missing_skills"] == ["react", "node"]
    assert result["extra_skills"] == ["React.js", "Node.js"]
    assert result["skill_coverage_ratio"] == 0.0


def test_compute_skill_gap_malformed_entries():
    """Malformed list entries are skipped safely without raising."""
    resume = [
        "not a dict",
        {"skill": None},
        {"category": "backend"},
        {"skill": ""},
        {"skill": "   "},
        {"skill": 123},
        {"skill": "Python", "category": "programming_languages"},
    ]
    job = [_skill("Python"), "garbage"]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == ["Python"]
    assert result["missing_skills"] == []
    assert result["extra_skills"] == []
    assert result["required_skill_count"] == 1
    assert result["matched_skill_count"] == 1
    assert result["skill_coverage_ratio"] == 1.0


def test_compute_skill_gap_invalid_input_types():
    """Non-list, non-None inputs raise TypeError."""
    with pytest.raises(TypeError):
        compute_skill_gap("not a list", [_skill("Python")])
    with pytest.raises(TypeError):
        compute_skill_gap([_skill("Python")], "not a list")
    with pytest.raises(TypeError):
        compute_skill_gap(123, None)
    with pytest.raises(TypeError):
        compute_skill_gap(None, 3.14)


def test_compute_skill_gap_whitespace_around_skill_names():
    """Surrounding whitespace in skill names is stripped before comparison."""
    resume = [_skill("  Python  "), _skill(" React.js ")]
    job = [_skill("Python"), _skill("React.js")]
    result = compute_skill_gap(resume, job)

    assert result["matched_skills"] == ["Python", "React.js"]
    assert result["missing_skills"] == []
    assert result["extra_skills"] == []
    assert result["required_skill_count"] == 2
    assert result["matched_skill_count"] == 2
    assert result["skill_coverage_ratio"] == 1.0


def test_compute_skill_gap_coverage_ratio_zero_required():
    """Zero required skills yields a coverage ratio of 0.0."""
    resume = [_skill("Python"), _skill("React.js")]
    job = []
    result = compute_skill_gap(resume, job)

    assert result["required_skill_count"] == 0
    assert result["matched_skill_count"] == 0
    assert result["skill_coverage_ratio"] == 0.0


def test_compute_skill_gap_coverage_ratio_all_missing():
    """All job skills missing yields zero coverage with correct counts."""
    resume = [_skill("Go")]
    job = [_skill("Python"), _skill("React.js"), _skill("Go")]
    result = compute_skill_gap(resume, job)

    assert result["required_skill_count"] == 3
    assert result["matched_skill_count"] == 1
    assert result["missing_skill_count"] == 2
    assert result["skill_coverage_ratio"] == 1 / 3
