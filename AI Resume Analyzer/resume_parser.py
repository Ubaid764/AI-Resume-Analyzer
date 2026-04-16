"""
resume_parser.py
----------------
Handles text extraction from PDF and DOCX resume files.
Supports automatic file-type detection, text cleaning, and preprocessing.

Author: AI Resume Analyzer
"""

import os
import re
import logging
from pathlib import Path
from typing import Union

# PDF extraction
try:
    import PyPDF2
except ImportError:
    raise ImportError("PyPDF2 is required. Install via: pip install PyPDF2")

# DOCX extraction
try:
    from docx import Document
except ImportError:
    raise ImportError("python-docx is required. Install via: pip install python-docx")

# Configure module-level logger
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _detect_file_type(file) -> str:
    """
    Detect file type from the file object or its name attribute.

    Supports:
        - File-like objects with a `.name` attribute (e.g. Streamlit UploadedFile)
        - File paths as strings or Path objects

    Returns:
        'pdf' | 'docx'

    Raises:
        ValueError: If the extension is not supported.
    """
    # Resolve the filename string
    if hasattr(file, "name"):
        filename = file.name
    elif isinstance(file, (str, Path)):
        filename = str(file)
    else:
        raise ValueError(
            "Cannot determine file type: provide a file path or a file-like "
            "object with a `.name` attribute."
        )

    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return "pdf"
    elif ext in (".docx", ".doc"):
        return "docx"
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Only PDF and DOCX files are accepted."
        )


def _extract_from_pdf(file) -> str:
    """
    Extract raw text from a PDF file.

    Args:
        file: A file path (str/Path) or a file-like object opened in binary mode.

    Returns:
        Concatenated text from all pages.

    Raises:
        RuntimeError: If the PDF cannot be read or is encrypted.
    """
    try:
        reader = PyPDF2.PdfReader(file)

        # Guard against encrypted PDFs
        if reader.is_encrypted:
            raise RuntimeError(
                "The PDF is encrypted/password-protected and cannot be parsed."
            )

        pages_text = []
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
                pages_text.append(page_text)
            except Exception as e:
                logger.warning("Could not extract text from page %d: %s", page_num, e)

        if not any(pages_text):
            logger.warning(
                "No text extracted from PDF — the document may be image-based. "
                "Consider adding OCR support (e.g. pytesseract)."
            )

        return "\n".join(pages_text)

    except PyPDF2.errors.PdfReadError as e:
        raise RuntimeError(f"Failed to read PDF: {e}") from e
    except Exception as e:
        raise RuntimeError(f"Unexpected error while parsing PDF: {e}") from e


def _extract_from_docx(file) -> str:
    """
    Extract raw text from a DOCX file.

    Args:
        file: A file path (str/Path) or a file-like object.

    Returns:
        Text with each paragraph on its own line.

    Raises:
        RuntimeError: If the DOCX cannot be read.
    """
    try:
        doc = Document(file)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]

        # Also capture text inside tables (common in resume layouts)
        table_texts = []
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        table_texts.append(cell_text)

        all_text = paragraphs + table_texts
        return "\n".join(all_text)

    except Exception as e:
        raise RuntimeError(f"Failed to read DOCX file: {e}") from e


def _clean_text(raw_text: str) -> str:
    """
    Clean and normalise extracted resume text.

    Steps applied:
        1. Collapse excessive whitespace / blank lines
        2. Remove non-printable / control characters
        3. Normalise unicode dashes and bullets to ASCII equivalents
        4. Strip leading/trailing whitespace per line
        5. Remove lines that contain only punctuation or whitespace

    Args:
        raw_text: The unprocessed string from a PDF/DOCX extractor.

    Returns:
        A clean, normalised string.
    """
    if not raw_text:
        return ""

    # Replace Windows line endings
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalise fancy Unicode characters
    replacements = {
        "\u2019": "'",   # right single quotation mark
        "\u2018": "'",   # left single quotation mark
        "\u201c": '"',   # left double quotation mark
        "\u201d": '"',   # right double quotation mark
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2022": "-",   # bullet
        "\u00b7": "-",   # middle dot
        "\u2026": "...", # ellipsis
        "\xa0": " ",     # non-breaking space
    }
    for unicode_char, ascii_char in replacements.items():
        text = text.replace(unicode_char, ascii_char)

    # Remove non-printable control characters (keep newlines and tabs)
    text = re.sub(r"[^\S\n\t ]+", " ", text)          # collapse weird whitespace
    text = re.sub(r"[^\x20-\x7E\n\t]", "", text)      # strip truly non-printable chars

    # Clean up each line
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        # Drop lines that are purely punctuation/whitespace or very short noise
        if line and not re.fullmatch(r"[\W_]+", line):
            cleaned_lines.append(line)

    # Collapse 3+ consecutive blank lines into 2
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text(file) -> str:
    """
    Extract and return cleaned text from a PDF or DOCX resume.

    This is the primary public interface of the module.

    Args:
        file: One of:
            - A file path as a ``str`` or ``pathlib.Path``
            - A binary file-like object with a ``.name`` attribute
              (e.g. Streamlit's ``UploadedFile``)

    Returns:
        A cleaned, normalised string containing the resume content.

    Raises:
        ValueError:  Unsupported file type or undetectable extension.
        RuntimeError: Extraction failure (corrupt file, encrypted PDF, etc.).

    Example::

        # From a local path
        text = extract_text("path/to/resume.pdf")

        # From a Streamlit upload
        uploaded = st.file_uploader("Upload Resume", type=["pdf", "docx"])
        if uploaded:
            text = extract_text(uploaded)
    """
    logger.info("Starting text extraction...")

    # Step 1 — Detect file type
    file_type = _detect_file_type(file)
    logger.info("Detected file type: %s", file_type.upper())

    # Step 2 — Extract raw text
    if file_type == "pdf":
        raw_text = _extract_from_pdf(file)
    else:
        raw_text = _extract_from_docx(file)

    logger.info("Raw text extracted (%d characters).", len(raw_text))

    # Step 3 — Clean text
    clean = _clean_text(raw_text)
    logger.info("Text cleaned (%d characters after preprocessing).", len(clean))

    if not clean:
        logger.warning(
            "Extraction returned an empty string. The file may be image-based "
            "or contain no machine-readable text."
        )

    return clean


def get_word_count(text: str) -> int:
    """Return the number of words in the provided text string."""
    return len(text.split())


def get_char_count(text: str) -> int:
    """Return the number of non-whitespace characters in the provided text."""
    return len(re.sub(r"\s+", "", text))
