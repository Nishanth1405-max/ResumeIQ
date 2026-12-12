"""Unit tests for semantic embedding generation.

All tests mock SentenceTransformer; no model is downloaded and no
internet access is required.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from app.ml.semantic_embedding import (
    EMBEDDING_DIMENSION,
    encode_pair,
    encode_text,
    get_embedding_model,
    is_model_loaded,
    reset_model_for_testing,
)


# --- Fixtures ---


@pytest.fixture(autouse=True)
def _reset_model():
    """Ensure the model singleton is reset before and after each test."""
    reset_model_for_testing()
    yield
    reset_model_for_testing()


@pytest.fixture
def mock_model(monkeypatch):
    """Provide a mocked SentenceTransformer and patch the module reference.

    The mock's encode() returns a deterministic 384-dimensional embedding.
    """
    import app.ml.semantic_embedding as se

    mock = Mock()
    mock.encode.return_value = np.full(EMBEDDING_DIMENSION, 0.5, dtype=np.float32)
    monkeypatch.setattr(se, "SentenceTransformer", Mock(return_value=mock))
    # Clear the singleton so the patched constructor is used on next load.
    reset_model_for_testing()
    return mock


# --- Lazy loading ---


def test_model_not_loaded_at_import():
    """The model singleton must be None until first encode call."""
    assert is_model_loaded() is False


def test_get_embedding_model_loads_once(mock_model):
    """get_embedding_model() returns the same instance on repeated calls."""
    model1 = get_embedding_model()
    model2 = get_embedding_model()
    assert model1 is model2
    # SentenceTransformer constructor called exactly once (lazy singleton).
    import app.ml.semantic_embedding as se

    se.SentenceTransformer.assert_called_once()


# --- encode_text: empty/invalid inputs ---


def test_encode_text_none_returns_none(mock_model):
    """None input returns None without encoding."""
    result = encode_text(None)
    assert result is None
    mock_model.encode.assert_not_called()


def test_encode_text_empty_string_returns_none(mock_model):
    """Empty string returns None without encoding."""
    result = encode_text("")
    assert result is None
    mock_model.encode.assert_not_called()


def test_encode_text_whitespace_returns_none(mock_model):
    """Whitespace-only string returns None without encoding."""
    result = encode_text("   \n\t  ")
    assert result is None
    mock_model.encode.assert_not_called()


def test_encode_text_invalid_type_raises_type_error(mock_model):
    """Non-str/non-None input raises TypeError without loading model."""
    with pytest.raises(TypeError):
        encode_text(123)
    with pytest.raises(TypeError):
        encode_text(["text"])
    mock_model.encode.assert_not_called()


# --- encode_text: valid input ---


def test_encode_text_returns_384_dimensional(mock_model):
    """Valid text returns a 1-D float32 array of shape (384,)."""
    result = encode_text("Python developer")
    assert isinstance(result, np.ndarray)
    assert result.shape == (EMBEDDING_DIMENSION,)
    assert result.dtype == np.float32


def test_encode_text_normalizes_2d_embedding(mock_model):
    """A (1, 384) embedding from encode() is normalized to (384,)."""
    mock_model.encode.return_value = np.full(
        (1, EMBEDDING_DIMENSION), 0.5, dtype=np.float32
    )
    reset_model_for_testing()
    result = encode_text("Python developer")
    assert result.shape == (EMBEDDING_DIMENSION,)


# --- encode_text: embedding validation ---


def test_encode_text_invalid_shape_raises_value_error(mock_model):
    """Embedding with wrong shape raises ValueError."""
    mock_model.encode.return_value = np.zeros(128, dtype=np.float32)
    reset_model_for_testing()
    with pytest.raises(ValueError):
        encode_text("Python developer")


def test_encode_text_nan_raises_value_error(mock_model):
    """Embedding containing NaN raises ValueError."""
    emb = np.full(EMBEDDING_DIMENSION, np.nan, dtype=np.float32)
    mock_model.encode.return_value = emb
    reset_model_for_testing()
    with pytest.raises(ValueError):
        encode_text("Python developer")


def test_encode_text_infinity_raises_value_error(mock_model):
    """Embedding containing infinity raises ValueError."""
    emb = np.full(EMBEDDING_DIMENSION, np.inf, dtype=np.float32)
    mock_model.encode.return_value = emb
    reset_model_for_testing()
    with pytest.raises(ValueError):
        encode_text("Python developer")


# --- encode_pair ---


def test_encode_pair_validates_both_inputs_before_model(mock_model):
    """Invalid resume_text raises TypeError without loading or encoding."""
    with pytest.raises(TypeError):
        encode_pair(123, "job description")
    mock_model.encode.assert_not_called()


def test_encode_pair_validates_job_before_model(mock_model):
    """Invalid job_description_text raises TypeError without loading or encoding."""
    with pytest.raises(TypeError):
        encode_pair("resume", 456)
    mock_model.encode.assert_not_called()


def test_encode_pair_returns_none_for_empty(mock_model):
    """Empty inputs yield None for that side without encoding."""
    resume_emb, job_emb = encode_pair("", "   ")
    assert resume_emb is None
    assert job_emb is None
    mock_model.encode.assert_not_called()


def test_encode_pair_returns_embeddings(mock_model):
    """Valid inputs return both embeddings."""
    resume_emb, job_emb = encode_pair("Python developer", "Java engineer")
    assert resume_emb.shape == (EMBEDDING_DIMENSION,)
    assert job_emb.shape == (EMBEDDING_DIMENSION,)


# --- reset_model_for_testing ---


def test_reset_model_for_testing_clears_cache(mock_model):
    """reset_model_for_testing() clears the singleton so reload occurs."""
    get_embedding_model()  # load once
    assert is_model_loaded() is True
    reset_model_for_testing()
    assert is_model_loaded() is False
