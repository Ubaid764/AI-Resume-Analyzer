"""
skill_matcher.py
----------------
NLP-powered skill extraction and matching engine.

Pipeline:
    1. Preprocess text with spaCy (lemmatisation, stopword removal)
    2. Extract skills from resume and job description using the skills_db
    3. Compute TF-IDF vectors and cosine similarity between documents
    4. Return a structured SkillMatchResult dataclass

Public API:
    match_skills(resume_text, job_description) -> SkillMatchResult

Author: AI Resume Analyzer
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import List, Set, Dict

import numpy as np

# spaCy
try:
    import spacy
except ImportError:
    raise ImportError("spaCy is required. Install via: pip install spacy")

# scikit-learn
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    raise ImportError(
        "scikit-learn is required. Install via: pip install scikit-learn"
    )

# Internal skills database
from utils.skills_db import ALL_SKILLS, SKILLS_BY_CATEGORY

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ---------------------------------------------------------------------------
# Load spaCy model (lazy singleton pattern)
# ---------------------------------------------------------------------------
_NLP_MODEL = None

def _get_nlp():
    """
    Lazy-load the spaCy model.
    Falls back to 'en_core_web_sm' if the larger model is unavailable.
    """
    global _NLP_MODEL
    if _NLP_MODEL is None:
        for model_name in ("en_core_web_md", "en_core_web_sm"):
            try:
                _NLP_MODEL = spacy.load(model_name)
                logger.info("Loaded spaCy model: %s", model_name)
                break
            except OSError:
                continue
        if _NLP_MODEL is None:
            raise RuntimeError(
                "No spaCy English model found. Run:\n"
                "  python -m spacy download en_core_web_sm"
            )
    return _NLP_MODEL


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class SkillMatchResult:
    """
    Holds the full output of a skill-matching operation.

    Attributes:
        resume_skills:     Skills detected in the resume.
        job_skills:        Skills detected in the job description.
        matching_skills:   Skills present in both documents.
        missing_skills:    Skills in the JD but absent from the resume.
        extra_skills:      Skills in the resume not mentioned in the JD.
        similarity_score:  TF-IDF cosine similarity (0.0 – 1.0).
        similarity_pct:    similarity_score expressed as a percentage.
        skills_by_category: resume skills grouped by category.
    """
    resume_skills:      List[str] = field(default_factory=list)
    job_skills:         List[str] = field(default_factory=list)
    matching_skills:    List[str] = field(default_factory=list)
    missing_skills:     List[str] = field(default_factory=list)
    extra_skills:       List[str] = field(default_factory=list)
    similarity_score:   float = 0.0
    similarity_pct:     float = 0.0
    skills_by_category: Dict[str, List[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def _preprocess(text: str) -> str:
    """
    Tokenise, lemmatise, and remove stopwords / punctuation using spaCy.

    Args:
        text: Raw input string.

    Returns:
        A single string of space-separated, lemmatised tokens.
    """
    nlp = _get_nlp()

    # Truncate to spaCy's max_length limit (1 M chars default)
    text = text[:1_000_000]

    doc = nlp(text.lower())
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
        and len(token.text) > 1
    ]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Skill extraction
# ---------------------------------------------------------------------------

def _extract_skills_from_text(text: str) -> Set[str]:
    """
    Scan text for known skills using a combination of:
        - Exact n-gram matching (up to trigrams) against ALL_SKILLS
        - Token-level matching after lowercasing

    Args:
        text: The raw (uncleaned) resume or JD text.

    Returns:
        A set of matched skill strings (lowercase).
    """
    lower_text = text.lower()
    found: Set[str] = set()

    # Build a deduplicated list sorted by token length (longest first)
    # so multi-word phrases match before their substrings
    sorted_skills = sorted(ALL_SKILLS, key=lambda s: len(s.split()), reverse=True)

    for skill in sorted_skills:
        # Use word-boundary-aware regex to avoid partial matches
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, lower_text):
            found.add(skill)

    return found


def _categorise_skills(skills: Set[str]) -> Dict[str, List[str]]:
    """
    Group a flat set of extracted skills into the skills_db categories.

    Args:
        skills: Set of skill strings.

    Returns:
        Dict mapping category name → sorted list of found skills.
    """
    result: Dict[str, List[str]] = {}
    for category, skill_list in SKILLS_BY_CATEGORY.items():
        matched = sorted(s for s in skills if s in skill_list)
        if matched:
            result[category] = matched
    return result


# ---------------------------------------------------------------------------
# Similarity scoring
# ---------------------------------------------------------------------------

def _compute_tfidf_similarity(text_a: str, text_b: str) -> float:
    """
    Compute the cosine similarity between two documents using TF-IDF vectors.

    Args:
        text_a: First document (resume).
        text_b: Second document (job description).

    Returns:
        Float in [0.0, 1.0]; 0 = completely dissimilar, 1 = identical.
    """
    if not text_a.strip() or not text_b.strip():
        return 0.0

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams
            min_df=1,
            sublinear_tf=True,    # apply log normalisation to term freq
        )
        tfidf_matrix = vectorizer.fit_transform([text_a, text_b])
        score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(np.clip(score, 0.0, 1.0))
    except Exception as e:
        logger.warning("TF-IDF similarity computation failed: %s", e)
        return 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def match_skills(resume_text: str, job_description: str) -> SkillMatchResult:
    """
    Full skill-matching pipeline: extract → compare → score.

    Args:
        resume_text:     Cleaned text from the candidate's resume.
        job_description: Raw job description text.

    Returns:
        A :class:`SkillMatchResult` with all matching metrics populated.

    Example::

        from skill_matcher import match_skills

        result = match_skills(resume_text, job_text)
        print(f"Similarity: {result.similarity_pct:.1f}%")
        print("Missing skills:", result.missing_skills)
    """
    if not resume_text or not job_description:
        logger.warning("One or both inputs are empty — returning empty result.")
        return SkillMatchResult()

    logger.info("Extracting skills from resume...")
    resume_skills = _extract_skills_from_text(resume_text)

    logger.info("Extracting skills from job description...")
    job_skills = _extract_skills_from_text(job_description)

    # Set operations
    matching_skills = resume_skills & job_skills
    missing_skills  = job_skills  - resume_skills
    extra_skills    = resume_skills - job_skills

    logger.info(
        "Skills → Resume: %d | JD: %d | Match: %d | Missing: %d",
        len(resume_skills), len(job_skills), len(matching_skills), len(missing_skills)
    )

    # TF-IDF similarity on preprocessed text
    logger.info("Computing TF-IDF cosine similarity...")
    preprocessed_resume = _preprocess(resume_text)
    preprocessed_jd     = _preprocess(job_description)
    similarity_score    = _compute_tfidf_similarity(preprocessed_resume, preprocessed_jd)
    similarity_pct      = round(similarity_score * 100, 2)

    # Categorise resume skills
    skills_by_category = _categorise_skills(resume_skills)

    return SkillMatchResult(
        resume_skills     = sorted(resume_skills),
        job_skills        = sorted(job_skills),
        matching_skills   = sorted(matching_skills),
        missing_skills    = sorted(missing_skills),
        extra_skills      = sorted(extra_skills),
        similarity_score  = round(similarity_score, 4),
        similarity_pct    = similarity_pct,
        skills_by_category= skills_by_category,
    )


def extract_skills_only(text: str) -> List[str]:
    """
    Lightweight helper — extract skills from a single text block.

    Args:
        text: Any text (resume or JD).

    Returns:
        Sorted list of detected skill strings.
    """
    return sorted(_extract_skills_from_text(text))
