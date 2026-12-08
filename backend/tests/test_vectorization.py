"""Unit tests for the TF-IDF vectorization module."""

import pytest

from app.ml.vectorization import vectorize_texts, vectorize_resume_job_pair


def test_vectorize_normal_resume_job_pair():
    """Normal resume and job description produce non-empty shared vectors."""
    resume = "Python developer with C++ experience"
    job = "Senior Python engineer with AWS skills"
    result = vectorize_resume_job_pair(resume, job)

    assert result["shared_vocabulary"] is True
    assert result["vocabulary_size"] > 0
    assert result["shape"] == (2, result["vocabulary_size"])
    assert result["resume_vector"].shape == (1, result["vocabulary_size"])
    assert result["job_vector"].shape == (1, result["vocabulary_size"])
    assert result["resume_vector"].nnz > 0
    assert result["job_vector"].nnz > 0
    assert result["resume_is_empty"] is False
    assert result["job_is_empty"] is False


def test_vectorize_shared_vocabulary():
    """Both documents share the same vocabulary and feature alignment."""
    texts = ["Python developer", "Java engineer"]
    result = vectorize_texts(texts)

    feature_names_from_vectorizer = (
result["vectorizer"].get_feature_names_out().tolist()
)
    assert result["feature_names"] == feature_names_from_vectorizer
    assert result["vectors"].shape == (2, len(result["feature_names"]))
    assert result["vectors"][0:1].shape[1] == result["vectors"][1:2].shape[1]
    assert result["vocabulary_size"] == len(result["feature_names"])


def test_vectorize_case_insensitivity():
    """Python and python map to the same feature."""
    result = vectorize_texts(["Python", "python"])

    assert result["vocabulary_size"] == 1
    assert "python" in result["feature_names"]
    assert result["vectors"].shape == (2, 1)
    assert result["vectors"][0, 0] > 0
    assert result["vectors"][1, 0] > 0


def test_vectorize_technical_terms_preserved():
    """Basic technical terms appear as features."""
    result = vectorize_texts(["Python Java SQL"])

    assert "python" in result["feature_names"]
    assert "java" in result["feature_names"]
    assert "sql" in result["feature_names"]
    assert result["vectors"].shape == (1, 5)


def test_vectorize_empty_resume():
    """Empty resume produces a zero vector when paired with a job description."""
    result = vectorize_resume_job_pair("", "Python developer")

    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is False
    assert result["job_vector"].nnz > 0
    assert result["resume_vector"].nnz == 0
    assert result["resume_vector"].shape == (1, result["vocabulary_size"])


def test_vectorize_empty_job_description():
    """Empty job description produces a zero vector when paired with a resume."""
    result = vectorize_resume_job_pair("Python developer", "")

    assert result["resume_is_empty"] is False
    assert result["job_is_empty"] is True
    assert result["resume_vector"].nnz > 0
    assert result["job_vector"].nnz == 0
    assert result["job_vector"].shape == (1, result["vocabulary_size"])


def test_vectorize_both_empty():
    """Both documents empty returns correctly shaped zero vectors with no vocabulary."""
    result = vectorize_resume_job_pair("", "")

    assert result["vocabulary_size"] == 0
    assert result["feature_names"] == []
    assert result["shape"] == (2, 0)
    assert result["resume_vector"].shape == (1, 0)
    assert result["job_vector"].shape == (1, 0)
    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is True


def test_vectorize_none_input():
    """None inputs are treated as empty documents without crashing."""
    result = vectorize_resume_job_pair(None, "Python developer")

    assert result["resume_is_empty"] is True
    assert result["job_is_empty"] is False
    assert result["resume_vector"].nnz == 0
    assert result["job_vector"].nnz > 0
    assert result["shape"] == (2, result["vocabulary_size"])


def test_vectorize_vectorizer_reusable():
    """Fitted vectorizer can transform new documents using the same vocabulary."""
    result = vectorize_texts(["Python developer", "Java engineer"])
    vectorizer = result["vectorizer"]
    vocab = result["feature_names"]

    new_vector = vectorizer.transform(["Python developer"])
    assert new_vector.shape == (1, len(vocab))
    assert new_vector.nnz > 0


def test_vectorize_invalid_input_type():
    """Non-list input and non-str items raise TypeError."""
    with pytest.raises(TypeError):
        vectorize_texts("not a list")

    with pytest.raises(TypeError):
        vectorize_texts([123])


def test_vectorize_invalid_ngram_range_raises_value_error():
    """An invalid ngram_range (min_n > max_n) raises ValueError rather than being swallowed."""
    with pytest.raises(ValueError):
        vectorize_texts(["Python developer"], ngram_range=(2, 1))


def test_vectorize_bigram_phrase_preservation():
    """Multi-word phrase REST API is preserved as a bigram feature."""
    result = vectorize_texts(["REST API experience"])

    assert "rest api" in result["feature_names"]
    assert result["vectors"].shape == (1, len(result["feature_names"]))


def test_vectorize_technical_term_punctuation_preserved():
    """Punctuation-containing terms survive as single tokens."""
    text = "C++ C# .NET Node.js CI/CD HTML5 CSS3"
    result = vectorize_texts([text])

    for term in ["c++", "c#", ".net", "node.js", "ci/cd", "html5", "css3"]:
        assert term in result["feature_names"], f"Missing term: {term}"

    assert result["vocabulary_size"] == 13
    assert result["vectors"].shape == (1, 13)


def test_vectorize_stop_words_only_document():
    """Stop-words-only document gets a zero vector in shared vocabulary space."""
    result = vectorize_resume_job_pair(
        "the and or", "Python developer", stop_words="english"
    )

    assert result["job_is_empty"] is False
    assert result["resume_is_empty"] is False
    assert result["vocabulary_size"] > 0
    assert result["resume_vector"].nnz == 0
    assert result["job_vector"].nnz > 0
    assert result["resume_vector"].shape == (1, result["vocabulary_size"])


def test_vectorize_zero_vocabulary():
    """Documents containing only English stop words yield empty vocabulary with correctly shaped zero vectors."""
    result = vectorize_texts(["the and or", "is the"], stop_words="english")

    assert result["vocabulary_size"] == 0
    assert result["feature_names"] == []
    assert result["shape"] == (2, 0)
    assert result["vectors"].shape == (2, 0)
    assert result["is_empty"] == [False, False]
