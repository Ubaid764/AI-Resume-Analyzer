"""
ats_scorer.py
-------------
ATS (Applicant Tracking System) compatibility scorer.

Scoring dimensions (total = 100 pts):
    ┌───────────────────────────────────┬────────┐
    │ Dimension                         │ Weight │
    ├───────────────────────────────────┼────────┤
    │ Keyword / skill matching          │  35 pts│
    │ Skill alignment (missing skills)  │  25 pts│
    │ Resume length & density           │  15 pts│
    │ Key sections present              │  25 pts│
    └───────────────────────────────────┴────────┘

Returns:
    ATSResult dataclass with numeric score, breakdown, grade, and
    a prioritised list of actionable improvement suggestions.

Author: AI Resume Analyzer
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

from skill_matcher import SkillMatchResult

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# Expected resume sections (case-insensitive header patterns)
REQUIRED_SECTIONS: Dict[str, List[str]] = {
    "Contact":    [r"contact", r"email", r"phone", r"linkedin", r"github"],
    "Summary":    [r"summary", r"objective", r"profile", r"about me", r"overview"],
    "Experience": [r"experience", r"work history", r"employment", r"career"],
    "Education":  [r"education", r"academic", r"degree", r"university", r"college"],
    "Skills":     [r"skills", r"technical skills", r"competenc", r"expertise"],
    "Projects":   [r"projects", r"portfolio", r"personal projects"],
}

# Ideal word count range for a single-page resume
MIN_WORDS = 300
MAX_WORDS = 800
IDEAL_MIN = 400
IDEAL_MAX = 700

# Grade thresholds
GRADE_THRESHOLDS: List[Tuple[int, str, str]] = [
    (90, "A+", "Excellent"),
    (80, "A",  "Very Good"),
    (70, "B",  "Good"),
    (60, "C",  "Fair"),
    (50, "D",  "Needs Work"),
    ( 0, "F",  "Poor"),
]


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class ATSResult:
    """
    Full ATS scoring output.

    Attributes:
        total_score:        Composite score out of 100.
        grade:              Letter grade (A+ … F).
        grade_label:        Human-readable label (e.g. 'Very Good').
        keyword_score:      Sub-score for keyword matching (max 35).
        skill_align_score:  Sub-score for skill alignment   (max 25).
        length_score:       Sub-score for resume length     (max 15).
        section_score:      Sub-score for section presence  (max 25).
        detected_sections:  Which required sections were found.
        missing_sections:   Required sections not detected.
        suggestions:        Ordered list of actionable improvements.
        score_breakdown:    Dict for charting (dimension → score).
    """
    total_score:       float = 0.0
    grade:             str   = "F"
    grade_label:       str   = "Poor"
    keyword_score:     float = 0.0
    skill_align_score: float = 0.0
    length_score:      float = 0.0
    section_score:     float = 0.0
    detected_sections: List[str] = field(default_factory=list)
    missing_sections:  List[str] = field(default_factory=list)
    suggestions:       List[str] = field(default_factory=list)
    score_breakdown:   Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scoring components
# ---------------------------------------------------------------------------

def _score_keywords(match_result: SkillMatchResult) -> Tuple[float, List[str]]:
    """
    Award up to 35 pts based on the TF-IDF cosine similarity score.

    Returns:
        (score, suggestions)
    """
    suggestions = []
    raw_sim = match_result.similarity_score  # 0.0 – 1.0
    score   = round(raw_sim * 35, 2)

    if raw_sim < 0.30:
        suggestions.append(
            "📝 Your resume text has low keyword overlap with the job description. "
            "Incorporate more job-specific terminology from the posting."
        )
    elif raw_sim < 0.55:
        suggestions.append(
            "🔍 Moderate keyword match. Review the job description and mirror its "
            "language more closely (e.g. exact tool names, role titles)."
        )

    return score, suggestions


def _score_skill_alignment(match_result: SkillMatchResult) -> Tuple[float, List[str]]:
    """
    Award up to 25 pts based on what fraction of required JD skills appear
    in the resume.

    Returns:
        (score, suggestions)
    """
    suggestions = []
    n_job    = len(match_result.job_skills)
    n_match  = len(match_result.matching_skills)
    n_miss   = len(match_result.missing_skills)

    if n_job == 0:
        return 25.0, []  # No skills in JD — full marks by default

    alignment_ratio = n_match / n_job
    score = round(alignment_ratio * 25, 2)

    if n_miss > 0:
        top_missing = match_result.missing_skills[:8]
        suggestions.append(
            f"⚠️  {n_miss} skill(s) from the job description are absent from your resume. "
            f"Consider adding: {', '.join(top_missing)}."
        )
    if alignment_ratio >= 0.80:
        suggestions.append(
            "✅ Strong skill alignment — you match most of the required skills."
        )
    elif alignment_ratio < 0.40:
        suggestions.append(
            "❌ Low skill alignment. If you have these skills, add them explicitly "
            "in your Skills section rather than embedding them in descriptions."
        )

    return score, suggestions


def _score_length(resume_text: str) -> Tuple[float, List[str]]:
    """
    Award up to 15 pts for resume word count falling in the ideal range.

    Returns:
        (score, suggestions)
    """
    suggestions = []
    word_count  = len(resume_text.split())
    score       = 0.0

    if IDEAL_MIN <= word_count <= IDEAL_MAX:
        score = 15.0
    elif MIN_WORDS <= word_count < IDEAL_MIN:
        # Proportional score for slightly short resumes
        score = 10.0
        suggestions.append(
            f"📋 Your resume is a bit short ({word_count} words). "
            f"Aim for {IDEAL_MIN}–{IDEAL_MAX} words to provide enough detail."
        )
    elif word_count < MIN_WORDS:
        score = 5.0
        suggestions.append(
            f"⚠️  Very short resume ({word_count} words). "
            "Expand your experience bullets, add a summary, and detail your projects."
        )
    elif IDEAL_MAX < word_count <= MAX_WORDS:
        score = 12.0
        suggestions.append(
            f"📋 Resume is slightly long ({word_count} words). "
            "Tighten your bullet points and remove outdated experience if needed."
        )
    else:
        score = 8.0
        suggestions.append(
            f"⚠️  Resume is too long ({word_count} words). "
            f"ATS systems prefer concise resumes under {MAX_WORDS} words."
        )

    return score, suggestions


def _score_sections(resume_text: str) -> Tuple[float, List[str], List[str], List[str]]:
    """
    Award up to 25 pts for having standard resume sections.

    Each detected section earns proportional points (25 / n_sections each).

    Returns:
        (score, detected_sections, missing_sections, suggestions)
    """
    suggestions      = []
    detected         = []
    missing          = []
    lower_text       = resume_text.lower()

    n_sections       = len(REQUIRED_SECTIONS)
    pts_per_section  = 25.0 / n_sections

    for section, patterns in REQUIRED_SECTIONS.items():
        found = any(re.search(pat, lower_text) for pat in patterns)
        if found:
            detected.append(section)
        else:
            missing.append(section)

    score = round(len(detected) * pts_per_section, 2)

    # Prioritise critical missing sections
    critical = {"Experience", "Education", "Skills"}
    missing_critical = [s for s in missing if s in critical]
    missing_optional = [s for s in missing if s not in critical]

    if missing_critical:
        suggestions.append(
            f"🚨 Critical section(s) missing: {', '.join(missing_critical)}. "
            "ATS systems heavily penalise missing standard headings."
        )
    if missing_optional:
        suggestions.append(
            f"💡 Consider adding: {', '.join(missing_optional)} section(s) "
            "to give recruiters a clearer overview."
        )
    if len(detected) == n_sections:
        suggestions.append("✅ All standard resume sections detected — great structure!")

    return score, detected, missing, suggestions


# ---------------------------------------------------------------------------
# Grade assignment
# ---------------------------------------------------------------------------

def _assign_grade(score: float) -> Tuple[str, str]:
    """Return (letter_grade, label) for a given numeric score."""
    for threshold, grade, label in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade, label
    return "F", "Poor"


# ---------------------------------------------------------------------------
# General formatting suggestions
# ---------------------------------------------------------------------------

def _general_suggestions(match_result: SkillMatchResult, total_score: float) -> List[str]:
    """
    Append generic improvement tips based on overall score and results.
    """
    tips = []

    if total_score < 60:
        tips.append(
            "🔄 Tailor your resume specifically for this role — avoid using a "
            "generic resume for all applications."
        )

    if len(match_result.resume_skills) < 5:
        tips.append(
            "🛠️  Very few skills detected. Create a dedicated 'Skills' section "
            "with clearly listed technical and soft skills."
        )

    if match_result.similarity_pct < 40:
        tips.append(
            "📌 Use the exact phrases from the job description where applicable. "
            "ATS systems do literal keyword scanning before human review."
        )

    tips.append(
        "📐 Ensure consistent formatting: uniform fonts, no tables/columns for "
        "core content (they confuse many ATS parsers), and standard section headings."
    )
    tips.append(
        "🔗 Include your LinkedIn URL and GitHub (if technical role) in the header."
    )

    return tips


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_ats_score(
    resume_text: str,
    match_result: SkillMatchResult,
) -> ATSResult:
    """
    Calculate the full ATS compatibility score.

    Args:
        resume_text:   Cleaned resume text (from ``resume_parser.extract_text``).
        match_result:  A :class:`~skill_matcher.SkillMatchResult` instance.

    Returns:
        An :class:`ATSResult` with score, breakdown, grade, and suggestions.

    Example::

        from resume_parser import extract_text
        from skill_matcher import match_skills
        from ats_scorer   import calculate_ats_score

        text         = extract_text("resume.pdf")
        match        = match_skills(text, job_description)
        result       = calculate_ats_score(text, match)

        print(f"ATS Score : {result.total_score}/100 ({result.grade})")
        for tip in result.suggestions:
            print(" •", tip)
    """
    all_suggestions: List[str] = []

    # ── Component 1: Keyword matching (max 35) ─────────────────────────────
    keyword_score, kw_suggestions = _score_keywords(match_result)
    all_suggestions.extend(kw_suggestions)

    # ── Component 2: Skill alignment (max 25) ──────────────────────────────
    align_score, align_suggestions = _score_skill_alignment(match_result)
    all_suggestions.extend(align_suggestions)

    # ── Component 3: Resume length (max 15) ────────────────────────────────
    length_score, len_suggestions = _score_length(resume_text)
    all_suggestions.extend(len_suggestions)

    # ── Component 4: Sections present (max 25) ─────────────────────────────
    section_score, detected, missing, sec_suggestions = _score_sections(resume_text)
    all_suggestions.extend(sec_suggestions)

    # ── Total ──────────────────────────────────────────────────────────────
    total = round(keyword_score + align_score + length_score + section_score, 2)
    total = min(total, 100.0)  # cap at 100

    # ── Grade ──────────────────────────────────────────────────────────────
    grade, grade_label = _assign_grade(total)

    # ── General tips ───────────────────────────────────────────────────────
    all_suggestions.extend(_general_suggestions(match_result, total))

    # Deduplicate while preserving order
    seen = set()
    unique_suggestions = []
    for s in all_suggestions:
        if s not in seen:
            seen.add(s)
            unique_suggestions.append(s)

    score_breakdown = {
        "Keyword Matching":  keyword_score,
        "Skill Alignment":   align_score,
        "Resume Length":     length_score,
        "Section Structure": section_score,
    }

    logger.info(
        "ATS Score: %.1f/100 (%s — %s) | KW:%.1f SA:%.1f LN:%.1f SC:%.1f",
        total, grade, grade_label,
        keyword_score, align_score, length_score, section_score,
    )

    return ATSResult(
        total_score       = total,
        grade             = grade,
        grade_label       = grade_label,
        keyword_score     = keyword_score,
        skill_align_score = align_score,
        length_score      = length_score,
        section_score     = section_score,
        detected_sections = detected,
        missing_sections  = missing,
        suggestions       = unique_suggestions,
        score_breakdown   = score_breakdown,
    )
