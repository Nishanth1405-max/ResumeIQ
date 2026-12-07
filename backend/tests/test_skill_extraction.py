"""Unit tests for the technical skill extraction module."""

from app.ml.skill_extraction import extract_skills


def test_extract_skills_normal_text():
    """Normal text returns skills with correct names, categories, and order."""
    text = "Built with Python, React.js, and PostgreSQL"
    result = extract_skills(text)

    assert result == [
        {"skill": "Python", "category": "programming_languages"},
        {"skill": "React.js", "category": "frontend"},
        {"skill": "PostgreSQL", "category": "databases"},
    ]


def test_extract_skills_case_insensitive():
    """Case variations of the same skill produce one canonical entry."""
    result = extract_skills("PYTHON python Python")

    assert result == [
        {"skill": "Python", "category": "programming_languages"},
    ]


def test_extract_skills_duplicate_mentions():
    """Repeated mentions of the same skill are deduplicated."""
    result = extract_skills("Java and Java again")

    assert result == [
        {"skill": "Java", "category": "programming_languages"},
    ]


def test_extract_skills_no_partial_word_matches():
    """Skills must not match inside larger words.

    SQL inside PostgreSQL/NoSQL, Java inside JavaScript, and Go inside
    Golang/Going/Google must all be rejected.
    """
    text = "PostgreSQL NoSQL JavaScript Golang Going Google"
    result = extract_skills(text)

    assert result == [
        {"skill": "PostgreSQL", "category": "databases"},
        {"skill": "JavaScript", "category": "programming_languages"},
    ]


def test_extract_skills_multiple_categories():
    """Skills across multiple categories are all found with correct categories."""
    text = (
        "We use Python and Java for programming, React.js and HTML5 for "
        "frontend, Node.js and Django for backend, PostgreSQL and Redis for "
        "databases, AWS and Docker for cloud, Git for tools, Jenkins for DevOps, "
        "TensorFlow and scikit-learn for machine learning."
    )
    result = extract_skills(text)

    expected = [
        {"skill": "Python", "category": "programming_languages"},
        {"skill": "Java", "category": "programming_languages"},
        {"skill": "React.js", "category": "frontend"},
        {"skill": "HTML5", "category": "frontend"},
        {"skill": "Node.js", "category": "backend"},
        {"skill": "Django", "category": "backend"},
        {"skill": "PostgreSQL", "category": "databases"},
        {"skill": "Redis", "category": "databases"},
        {"skill": "AWS", "category": "cloud_devops"},
        {"skill": "Docker", "category": "cloud_devops"},
        {"skill": "Git", "category": "tools"},
        {"skill": "Jenkins", "category": "cloud_devops"},
        {"skill": "TensorFlow", "category": "machine_learning"},
        {"skill": "scikit-learn", "category": "machine_learning"},
        {"skill": "Machine Learning", "category": "machine_learning"},
    ]
    assert result == expected


def test_extract_skills_empty_input():
    """Empty string, None, and whitespace-only input return an empty list."""
    assert extract_skills("") == []
    assert extract_skills(None) == []
    assert extract_skills("   \n\t   ") == []


def test_extract_skills_aliases_canonical():
    """Aliases resolve to a single canonical skill name without duplicates."""
    assert extract_skills("React and React.js") == [
        {"skill": "React.js", "category": "frontend"},
    ]
    assert extract_skills("Node and Node.js") == [
        {"skill": "Node.js", "category": "backend"},
    ]


def test_extract_skills_duplicate_aliases():
    """ML and Machine Learning aliases produce one canonical result."""
    assert extract_skills("ML and Machine Learning") == [
        {"skill": "Machine Learning", "category": "machine_learning"},
    ]


def test_extract_skills_ambiguous_go():
    """Standalone Go is extracted; Go inside Golang/Going/Google is not."""
    assert extract_skills("Proficient in Go") == [
        {"skill": "Go", "category": "programming_languages"},
    ]
    assert extract_skills("Golang, Going, Google") == []


def test_extract_skills_first_appearance_ordering():
    """Results are ordered by first appearance in the text."""
    text = "MySQL then Python then MySQL again"
    result = extract_skills(text)

    assert result == [
        {"skill": "MySQL", "category": "databases"},
        {"skill": "Python", "category": "programming_languages"},
    ]


def test_extract_skills_special_character_skills():
    """Skills with special characters are matched exactly."""
    text = "C++, C#, .NET, Node.js, CI/CD, REST API"
    result = extract_skills(text)

    assert result == [
        {"skill": "C++", "category": "programming_languages"},
        {"skill": "C#", "category": "programming_languages"},
        {"skill": ".NET", "category": "backend"},
        {"skill": "Node.js", "category": "backend"},
        {"skill": "CI/CD", "category": "cloud_devops"},
        {"skill": "REST API", "category": "backend"},
    ]


def test_extract_skills_category_accuracy():
    """Test exact returned skill names and categories including HTML5 and CSS3."""
    text = "HTML5 CSS3 SQL AWS Linux Python Kubernetes"
    result = extract_skills(text)

    expected = [
        {"skill": "HTML5", "category": "frontend"},
        {"skill": "CSS3", "category": "frontend"},
        {"skill": "SQL", "category": "databases"},
        {"skill": "AWS", "category": "cloud_devops"},
        {"skill": "Linux", "category": "tools"},
        {"skill": "Python", "category": "programming_languages"},
        {"skill": "Kubernetes", "category": "cloud_devops"},
    ]
    assert result == expected
