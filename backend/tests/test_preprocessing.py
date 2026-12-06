"""Unit tests for the text preprocessing module."""

from app.ml.preprocessing import preprocess_text


def test_preprocess_normal_text():
    """Normal text should be returned with whitespace cleaned."""
    raw = "John Doe\nSoftware Engineer"
    result = preprocess_text(raw)

    assert result["original"] == "John Doe\nSoftware Engineer"
    assert result["preprocessed"] == "John Doe\nSoftware Engineer"
    assert result["is_empty"] is False


def test_preprocess_messy_formatting():
    """Repeated spaces, tabs, and extra newlines should be collapsed."""
    raw = "Hello    World\n\n\n\tFoo\tBar"
    result = preprocess_text(raw)

    assert result["original"] == "Hello    World\n\n\n\tFoo\tBar"
    assert result["preprocessed"] == "Hello World\nFoo Bar"
    assert result["is_empty"] is False


def test_preprocess_technical_terms_preserved():
    """All listed technical terms must survive exactly, standalone."""
    raw = (
        "Skills: C++, C#, .NET, Node.js, CI/CD, REST API, SQL, HTML5, CSS3"
    )
    result = preprocess_text(raw)

    assert result["preprocessed"] == (
        "Skills: C++, C#, .NET, Node.js, CI/CD, REST API, SQL, HTML5, CSS3"
    )
    assert result["is_empty"] is False


def test_preprocess_sql_not_inside_nosql():
    """SQL must not match inside NoSQL, but standalone SQL must be preserved."""
    raw = "Skills: NoSQL, SQL, PostgreSQL"
    result = preprocess_text(raw)

    # Standalone SQL is preserved; SQL inside NoSQL and PostgreSQL is untouched.
    assert result["preprocessed"] == "Skills: NoSQL, SQL, PostgreSQL"
    assert result["is_empty"] is False


def test_preprocess_unicode():
    """Unicode letters and symbols must be preserved."""
    raw = "Café résumé naïve ☺"
    result = preprocess_text(raw)

    assert result["preprocessed"] == "Café résumé naïve ☺"
    assert result["is_empty"] is False


def test_preprocess_preserves_urls_and_emails():
    """URLs and email addresses must be preserved exactly, including terms inside."""
    raw = "Contact: user.SQL@example.com or https://example.com/SQL"
    result = preprocess_text(raw)

    assert result["preprocessed"] == (
        "Contact: user.SQL@example.com or https://example.com/SQL"
    )
    # Standalone SQL elsewhere should still be preserved
    raw2 = "SQL and https://example.com/SQL"
    result2 = preprocess_text(raw2)
    assert result2["preprocessed"] == "SQL and https://example.com/SQL"
    assert result["is_empty"] is False
    assert result2["is_empty"] is False


def test_preprocess_preserves_numbers_and_dates():
    """Numbers and date formats must be preserved exactly."""
    raw = "2024-01-15 to 03/2025, version 2.0"
    result = preprocess_text(raw)

    assert result["preprocessed"] == "2024-01-15 to 03/2025, version 2.0"
    assert result["is_empty"] is False


def test_preprocess_empty_input():
    """Empty string returns empty preprocessed output and is_empty=True."""
    result = preprocess_text("")

    assert result["original"] == ""
    assert result["preprocessed"] == ""
    assert result["is_empty"] is True


def test_preprocess_whitespace_only_input():
    """Whitespace-only input preserves original and returns empty preprocessed."""
    raw = "   \n\t   "
    result = preprocess_text(raw)

    assert result["original"] == raw
    assert result["preprocessed"] == ""
    assert result["is_empty"] is True
