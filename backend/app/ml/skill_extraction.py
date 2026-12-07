"""Technical skill extraction using a curated dictionary.

Identifies technical skills from preprocessed resume text via
case-insensitive, whole-word dictionary matching. Only the Python
standard library (``re``) is used; no TF-IDF, cosine similarity, or
machine learning models are involved.

The pipeline is expected to receive preprocessed text (see
``app.ml.preprocessing``), so whitespace is already normalized to single
spaces and technical terms such as ``C++`` and ``SQL`` are preserved.
"""

import re


def _validate_categories(entries: list[tuple[str, str, str]]) -> None:
    """Ensure every canonical skill maps to exactly one category.

    Raises:
        ValueError: if a canonical skill appears with more than one
            distinct category.
    """
    canonical_to_categories: dict[str, set[str]] = {}
    for _alias, canonical, category in entries:
        canonical_to_categories.setdefault(canonical, set()).add(category)

    conflicts = {
        canonical: categories
        for canonical, categories in canonical_to_categories.items()
        if len(categories) > 1
    }
    if conflicts:
        detail = "; ".join(
            f"{canonical!r}: {sorted(categories)}"
            for canonical, categories in sorted(conflicts.items())
        )
        raise ValueError(
            "Conflicting categories for canonical skills: " + detail
        )


# Each entry: (alias, canonical_name, category).
#
# The lowercase alias is what gets matched against the text; the
# canonical name (with proper casing) and category are what get
# returned. Aliases let variants such as "react" / "react.js" or "ml" /
# "machine learning" resolve to a single canonical skill, so aliases and
# repeated mentions produce only one canonical result. Every alias for a
# given canonical skill shares that skill's single category, which is
# enforced by _validate_categories at import time.
#
# Aliases are ordered by _build_pattern so that longer, more specific
# aliases are tried before shorter aliases that are prefixes of them
# (e.g. "node.js" before "node", "machine learning" before "ml",
# "apache spark" before "spark").
#
# NOTE on ambiguous skills: pure dictionary matching cannot fully
# disambiguate homonyms. "Go" also matches the English verb (e.g. "to go
# home"), single-letter "C" matches any standalone "c" word, and "spark"
# matches the standalone word "spark" in any context. These are
# documented limitations of the dictionary approach; no NLP context is
# used (per scope, no ML models).
SKILL_ENTRIES: list[tuple[str, str, str]] = [
    # Programming languages
    ("c++", "C++", "programming_languages"),
    ("c#", "C#", "programming_languages"),
    ("c", "C", "programming_languages"),
    ("go", "Go", "programming_languages"),
    ("java", "Java", "programming_languages"),
    ("javascript", "JavaScript", "programming_languages"),
    ("typescript", "TypeScript", "programming_languages"),
    ("python", "Python", "programming_languages"),
    ("ruby", "Ruby", "programming_languages"),
    ("php", "PHP", "programming_languages"),
    ("swift", "Swift", "programming_languages"),
    ("kotlin", "Kotlin", "programming_languages"),
    ("scala", "Scala", "programming_languages"),
    ("matlab", "MATLAB", "programming_languages"),
    ("perl", "Perl", "programming_languages"),
    # Frontend
    ("html5", "HTML5", "frontend"),
    ("html", "HTML", "frontend"),
    ("css3", "CSS3", "frontend"),
    ("css", "CSS", "frontend"),
    ("react.js", "React.js", "frontend"),
    ("react", "React.js", "frontend"),
    ("angular", "Angular", "frontend"),
    ("vue.js", "Vue.js", "frontend"),
    ("vue", "Vue.js", "frontend"),
    ("svelte", "Svelte", "frontend"),
    ("jquery", "jQuery", "frontend"),
    ("next.js", "Next.js", "frontend"),
    ("bootstrap", "Bootstrap", "frontend"),
    ("tailwind css", "Tailwind CSS", "frontend"),
    # Backend
    ("node.js", "Node.js", "backend"),
    ("node", "Node.js", "backend"),
    ("django", "Django", "backend"),
    ("flask", "Flask", "backend"),
    ("fastapi", "FastAPI", "backend"),
    ("express.js", "Express.js", "backend"),
    ("express", "Express.js", "backend"),
    ("spring boot", "Spring Boot", "backend"),
    ("laravel", "Laravel", "backend"),
    (".net", ".NET", "backend"),
    ("asp.net", "ASP.NET", "backend"),
    ("rest api", "REST API", "backend"),
    ("graphql", "GraphQL", "backend"),
    # Databases
    ("sql", "SQL", "databases"),
    ("postgresql", "PostgreSQL", "databases"),
    ("mysql", "MySQL", "databases"),
    ("sql server", "SQL Server", "databases"),
    ("mongodb", "MongoDB", "databases"),
    ("redis", "Redis", "databases"),
    ("elasticsearch", "Elasticsearch", "databases"),
    ("sqlite", "SQLite", "databases"),
    ("dynamodb", "DynamoDB", "databases"),
    ("oracle", "Oracle", "databases"),
    # Cloud / DevOps
    ("aws", "AWS", "cloud_devops"),
    ("azure", "Azure", "cloud_devops"),
    ("gcp", "GCP", "cloud_devops"),
    ("google cloud", "GCP", "cloud_devops"),
    ("docker", "Docker", "cloud_devops"),
    ("kubernetes", "Kubernetes", "cloud_devops"),
    ("k8s", "Kubernetes", "cloud_devops"),
    ("terraform", "Terraform", "cloud_devops"),
    ("ansible", "Ansible", "cloud_devops"),
    ("jenkins", "Jenkins", "cloud_devops"),
    ("ci/cd", "CI/CD", "cloud_devops"),
    ("github actions", "GitHub Actions", "cloud_devops"),
    # Tools
    ("git", "Git", "tools"),
    ("linux", "Linux", "tools"),
    ("unix", "Unix", "tools"),
    ("jira", "Jira", "tools"),
    ("vs code", "VS Code", "tools"),
    ("bash", "Bash", "tools"),
    # Machine Learning
    ("machine learning", "Machine Learning", "machine_learning"),
    ("ml", "Machine Learning", "machine_learning"),
    ("deep learning", "Deep Learning", "machine_learning"),
    ("tensorflow", "TensorFlow", "machine_learning"),
    ("pytorch", "PyTorch", "machine_learning"),
    ("scikit-learn", "scikit-learn", "machine_learning"),
    ("keras", "Keras", "machine_learning"),
    ("nlp", "NLP", "machine_learning"),
    ("generative ai", "Generative AI", "machine_learning"),
    ("llms", "LLMs", "machine_learning"),
    # Data Analytics
    ("pandas", "pandas", "data_analytics"),
    ("numpy", "NumPy", "data_analytics"),
    ("tableau", "Tableau", "data_analytics"),
    ("matplotlib", "Matplotlib", "data_analytics"),
    ("seaborn", "Seaborn", "data_analytics"),
    # Big Data
    ("apache spark", "Apache Spark", "big_data"),
    ("spark", "Apache Spark", "big_data"),
    ("hadoop", "Hadoop", "big_data"),
]


# Validate the taxonomy at import time: every canonical skill must map
# to exactly one category.
_validate_categories(SKILL_ENTRIES)


def _build_pattern() -> "re.Pattern[str]":
    """Compile a single alternation regex over all aliases.

    Aliases are sorted by length descending so that, at any given position,
    the longest (most specific) alias is tried first and wins over shorter
    aliases that are prefixes of it (e.g. "react.js" over "react",
    "node.js" over "node", "machine learning" over "ml",
    "apache spark" over "spark").

    Each alias is ``re.escape``d and wrapped in non-word boundaries
    (``(?<!\w) ... (?!\w)``) so partial-word matches are rejected:
    "sql" does not match inside "PostgreSQL", "java" does not match inside
    "JavaScript", and "go" does not match inside "Golang", "Going", or
    "Google". These boundaries mirror the approach used in
    ``app.ml.preprocessing`` and avoid ``\\b`` misbehaving on non-word
    characters such as those in "c++", ".net", or "node.js".
    """
    sorted_aliases = sorted(
        {alias for alias, _, _ in SKILL_ENTRIES}, key=len, reverse=True
    )
    term_pattern = "|".join(
        r"(?<!\w)" + re.escape(alias) + r"(?!\w)" for alias in sorted_aliases
    )
    return re.compile(term_pattern, re.IGNORECASE)


# Compiled once at import time.
_PATTERN = _build_pattern()

# alias (lowercase) -> canonical skill name
_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical for alias, canonical, _ in SKILL_ENTRIES
}

# canonical skill name -> category
_CANONICAL_TO_CATEGORY: dict[str, str] = {
    canonical: category for _, canonical, category in SKILL_ENTRIES
}


def extract_skills(text: str | None) -> list[dict[str, str]]:
    """Extract unique technical skills from preprocessed resume text.

    Args:
        text: Preprocessed resume text. None, "", or whitespace-only input
            returns an empty list.

    Returns:
        A list of {"skill": <canonical name>, "category": <category>}
        dicts, in order of first appearance in the text. Each canonical
        skill appears at most once regardless of how many aliases or
        repeated mentions occur. Matching is case-insensitive and uses
        whole-word boundaries, so partial-word matches (e.g. "sql" inside
        "PostgreSQL") are rejected.

    Only the Python standard library (re) is used.
    """
    if text is None or not text.strip():
        return []

    found: list[dict[str, str]] = []
    seen: set[str] = set()

    for match in _PATTERN.finditer(text):
        alias = match.group(0).lower()
        canonical = _ALIAS_TO_CANONICAL.get(alias)
        if canonical is None:
            # Defensive: the pattern only matches known aliases.
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        found.append(
            {
                "skill": canonical,
                "category": _CANONICAL_TO_CATEGORY[canonical],
            }
        )

    return found
