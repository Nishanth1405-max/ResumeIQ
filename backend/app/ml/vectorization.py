"""TF-IDF vectorization for resume and job-description text.

Converts resume text and job-description text into numerical TF-IDF
representations using scikit-learn's TfidfVectorizer. A single fitted
vectorizer is shared across all documents in a batch, so all vectors
live in the same feature space -- a prerequisite for cosine similarity
(Day 79).

Technical terms such as C++, C#, .NET, Node.js, CI/CD, HTML5, CSS3 and
multi-word phrases such as REST API are preserved by using a whitespace
tokenizer (token_pattern=None) and ngram_range=(1, 2) by default, so
punctuation is not stripped and adjacent word pairs are treated as
single features.

Stop-word filtering is configurable and defaults to None (no filtering)
so that short technical terms such as Go, C, SQL and AWS are never
blindly removed. Stop-word filtering happens inside TfidfVectorizer
after tokenization; if every document loses all tokens, an empty
vocabulary is reported and correctly shaped zero vectors are returned.

Only the preprocessed "preprocessed" field is used when preprocess=True,
leveraging app.ml.preprocessing without duplicating its logic. That
module and skill_extraction.py are not modified.
"""

from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

from app.ml.preprocessing import preprocess_text


def _whitespace_tokenizer(text: str) -> list[str]:
    """Split text into tokens on whitespace, preserving punctuation.

    Unlike scikit-learn's default token_pattern, this does not strip
    punctuation, so terms such as C++, C#, .NET, Node.js, CI/CD, HTML5
    and CSS3 survive as single tokens. Required to be used with
    token_pattern=None in TfidfVectorizer.
    """
    return text.split()


def vectorize_texts(
    texts: list[str | None],
    *,
    preprocess: bool = True,
    max_features: Optional[int] = None,
    ngram_range: tuple[int, int] = (1, 2),
    stop_words: Optional[str | list[str]] = None,
) -> dict:
    """Vectorize a list of texts using a shared TF-IDF vocabulary.

    Args:
        texts: List of text strings. None, "", or whitespace-only entries
            are treated as empty documents.
        preprocess: If True, each text is cleaned via preprocess_text()
            before vectorization. If False, texts are used as-is.
        max_features: Maximum number of features (vocabulary terms) to
            keep. Passed through to TfidfVectorizer.
        ngram_range: Lower and upper boundary of the range of n-values
            for different word n-grams. Default (1, 2) preserves
            single terms and bigram phrases such as "rest api".
        stop_words: Stop-word list to use. Defaults to None so that no
            technical terms are removed. Pass "english" or a custom
            list to enable filtering.

    Returns:
        A dict with:
            vectors: csr_matrix of shape (n_texts, n_features) using a
                shared vocabulary. Empty vocabulary yields (n_texts, 0).
            feature_names: list of vocabulary terms aligned with columns.
            vectorizer: fitted TfidfVectorizer (unfitted if empty vocab).
            shape: (n_texts, n_features).
            is_empty: per-input bool; True for None / "" / whitespace.
            vocabulary_size: number of features in the vocabulary.

    Raises:
        TypeError: if texts is not a list or contains non-str/None items.
        ValueError: if vectorizer.fit() fails for a reason other than
            an empty vocabulary (e.g. invalid ngram_range).
    """
    # --- Input validation ---
    if not isinstance(texts, list):
        raise TypeError(
            f"texts must be a list, got {type(texts).__name__}"
        )
    for i, text in enumerate(texts):
        if text is not None and not isinstance(text, str):
            raise TypeError(
                f"texts[{i}] must be str or None, got {type(text).__name__}"
            )

    n_texts = len(texts)

    # --- Preprocess each input, track original emptiness ---
    processed_texts: list[str] = []
    is_empty: list[bool] = []

    for text in texts:
        if text is None:
            processed_texts.append("")
            is_empty.append(True)
        elif preprocess:
            result = preprocess_text(text)
            processed_texts.append(result["preprocessed"])
            is_empty.append(result["is_empty"])
        else:
            processed_texts.append(text)
            is_empty.append(not text.strip())

    # --- Build vectorizer with whitespace tokenizer ---
    # token_pattern=None is required when a custom tokenizer is supplied;
    # otherwise scikit-learn ignores the tokenizer and uses token_pattern.
    vectorizer = TfidfVectorizer(
        tokenizer=_whitespace_tokenizer,
        token_pattern=None,
        lowercase=True,
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words=stop_words,
    )

    # --- Fit only on documents that still have content after preprocessing ---
    # Documents that were originally empty or became whitespace-only after
    # preprocessing contribute nothing to the vocabulary.
    candidate_texts = [
        t for t, empty in zip(processed_texts, is_empty) if t.strip()
    ]

    if candidate_texts:
        try:
            vectorizer.fit(candidate_texts)
        except ValueError as exc:
            if "empty vocabulary" in str(exc).lower():
                # All candidate texts lost every token (e.g. stop-word-only).
                # Treat as empty vocabulary; return correctly shaped zero vectors.
                vectors = csr_matrix((n_texts, 0))
                feature_names: list[str] = []
            else:
                # Unrelated ValueError (e.g. invalid ngram_range): re-raise.
                raise
        else:
            # transform() on all processed texts yields zero vectors for
            # originally-empty inputs and for docs whose tokens were all
            # removed by stop-word filtering.
            vectors = vectorizer.transform(processed_texts)
            feature_names = vectorizer.get_feature_names_out().tolist()
    else:
        # No candidate texts at all: all inputs were empty/whitespace.
        vectors = csr_matrix((n_texts, 0))
        feature_names = []

    return {
        "vectors": vectors,
        "feature_names": feature_names,
        "vectorizer": vectorizer,
        "shape": vectors.shape,
        "is_empty": is_empty,
        "vocabulary_size": len(feature_names),
    }


def vectorize_resume_job_pair(
    resume_text: str | None,
    job_description_text: str | None,
    *,
    preprocess: bool = True,
    max_features: Optional[int] = None,
    ngram_range: tuple[int, int] = (1, 2),
    stop_words: Optional[str | list[str]] = None,
) -> dict:
    """Vectorize a resume and job description with a shared vocabulary.

    Convenience wrapper around vectorize_texts(). Both documents are
    vectorized by a single fitted TfidfVectorizer, guaranteeing identical
    feature order -- required for cosine similarity (Day 79).

    Args:
        resume_text: Resume text (or None).
        job_description_text: Job description text (or None).
        preprocess: If True, clean each text via preprocess_text().
        max_features: Maximum number of features to keep.
        ngram_range: (min_n, max_n) for n-grams. Default (1, 2).
        stop_words: Stop-word list; None disables filtering.

    Returns:
        A dict with:
            resume_vector: csr_matrix of shape (1, n_features).
            job_vector: csr_matrix of shape (1, n_features).
            feature_names: shared vocabulary terms.
            vectorizer: fitted TfidfVectorizer (reusable for Day 79).
            shape: (2, n_features) -- combined matrix shape.
            resume_is_empty: bool, True if resume was None/empty/whitespace.
            job_is_empty: bool, True if job description was None/empty/whitespace.
            shared_vocabulary: always True.
            vocabulary_size: number of features.
    """
    result = vectorize_texts(
        [resume_text, job_description_text],
        preprocess=preprocess,
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words=stop_words,
    )

    vectors = result["vectors"]

    return {
        "resume_vector": vectors[0:1],
        "job_vector": vectors[1:2],
        "feature_names": result["feature_names"],
        "vectorizer": result["vectorizer"],
        "shape": result["shape"],
        "resume_is_empty": result["is_empty"][0],
        "job_is_empty": result["is_empty"][1],
        "shared_vocabulary": True,
        "vocabulary_size": result["vocabulary_size"],
    }
