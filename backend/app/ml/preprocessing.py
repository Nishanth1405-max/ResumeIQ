"""Text preprocessing for resumes.

Cleans raw extracted text while preserving technical terms, meaningful
punctuation, numbers, dates, email addresses, and URLs. The original
input is kept separate from the preprocessed output.

Only Python standard library modules are used (re, unicodedata).
"""

import re
import unicodedata

# Curated list of technical terms that must survive cleaning unchanged.
# Characters such as +, #, ., / inside these terms would otherwise be
# altered by generic whitespace/control-character cleaning.
TECHNICAL_TERMS = [
    "C++",
    "C#",
    ".NET",
    "Node.js",
    "CI/CD",
    "REST API",
    "SQL",
    "HTML5",
    "CSS3",
]


def _protect_technical_terms(text: str) -> tuple[str, dict[str, str]]:
    """Replace each standalone technical-term occurrence with a unique placeholder.

    Returns a tuple of (protected_text, mapping) where mapping maps each
    placeholder back to the original term. Terms are matched with word
    boundaries so that, for example, "SQL" does not match inside "NoSQL".

    Technical terms that appear inside URLs or email addresses are left
    untouched (e.g. "https://example.com/SQL" and "user.SQL@example.com"
    are preserved exactly).

    Placeholders are chosen to be collision-safe: if a placeholder already
    appears in the original text or was already assigned to another term,
    extra underscores are appended until it is unique.
    """

    sorted_terms = sorted(TECHNICAL_TERMS, key=len, reverse=True)
    term_pattern = "|".join(
        r"(?<!\w)" + re.escape(term) + r"(?!\w)" for term in sorted_terms
    )
    # Match URLs and emails first so technical terms inside them are not
    # replaced. Term alternatives come last.
    pattern = "|".join(
        [r"https?://[^\s]+", r"[^\s@]+@[^\s@]+\.[^\s@]+", term_pattern]
    )
    mapping: dict[str, str] = {}
    used_placeholders: set[str] = set()

    def replace_match(match: re.Match[str]) -> str:
        matched = match.group(0)
        # URLs and emails are returned unchanged so terms inside them stay intact.
        if matched.startswith("http://") or matched.startswith("https://"):
            return matched
        if "@" in matched:
            return matched
        # Otherwise it is a standalone technical term.
        term = matched
        placeholder = f"__RESUMEIQ_TECH_{len(mapping)}__"
        # Collision safety against both the original text and every
        # placeholder already assigned to a previous term.
        while placeholder in text or placeholder in used_placeholders:
            placeholder += "_"
        used_placeholders.add(placeholder)
        mapping[placeholder] = term
        return placeholder

    protected = re.sub(pattern, replace_match, text)
    return protected, mapping


def _restore_technical_terms(text: str, mapping: dict[str, str]) -> str:
    """Swap each placeholder back to its original technical term."""
    for placeholder, term in mapping.items():
        text = text.replace(placeholder, term)
    return text


def _clean_protected_text(text: str) -> str:
    """Clean text that already has technical terms protected by placeholders.

    Steps:
      1. Normalize Windows (\r\n) and classic Mac (\r) line endings to \n.
      2. Convert tabs to single spaces.
      3. Remove Unicode control characters (category Cc), except \n.
      4. Trim leading/trailing spaces on each line individually.
      5. Collapse repeated spaces within each line to one space.
      6. Collapse repeated newlines (2+) to a single newline.
      7. Strip leading/trailing whitespace from the whole result.
    """
    # 1. Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Convert tabs to spaces
    text = text.replace("\t", " ")

    # 3. Remove control characters except newline
    cleaned_chars = []
    for ch in text:
        if ch == "\n":
            cleaned_chars.append(ch)
        elif unicodedata.category(ch) == "Cc":
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    text = "".join(cleaned_chars)

    # 4. Trim each line individually, preserving line breaks
    lines = text.split("\n")
    trimmed_lines = [line.strip() for line in lines]
    text = "\n".join(trimmed_lines)

    # 5. Collapse repeated spaces within each line
    lines = text.split("\n")
    collapsed_lines = [re.sub(r" {2,}", " ", line) for line in lines]
    text = "\n".join(collapsed_lines)

    # 6. Collapse repeated newlines
    text = re.sub(r"\n{2,}", "\n", text)

    # 7. Strip the whole result
    text = text.strip()

    return text


def preprocess_text(raw_text: str) -> dict:
    """Preprocess raw resume text.

    Args:
        raw_text: The text extracted from a PDF (or any string). None is
            normalized to an empty string. Every other value is preserved
            exactly in the returned "original" field.

    Returns:
        A dict with:
            original: str   — the input text unchanged (None -> "")
            preprocessed: str — cleaned text
            is_empty: bool  — True if input was empty or whitespace-only
    """
    # Normalize None to empty string; preserve everything else exactly.
    original = "" if raw_text is None else raw_text

    # Empty or whitespace-only input: preserve original, return empty result.
    if not original.strip():
        return {
            "original": original,
            "preprocessed": "",
            "is_empty": True,
        }

    # Protect technical terms before any cleaning touches the text.
    protected, mapping = _protect_technical_terms(original)

    # Clean whitespace and control characters.
    cleaned = _clean_protected_text(protected)

    # Restore technical terms exactly.
    restored = _restore_technical_terms(cleaned, mapping)

    return {
        "original": original,
        "preprocessed": restored,
        "is_empty": False,
    }