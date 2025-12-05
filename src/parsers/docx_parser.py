"""
DOCX parser using python-docx.

Extracts text from Word documents and splits into clauses based on paragraphs.
"""
from typing import List
from docx import Document


def parse_docx(file_path: str, min_clause_length: int = 50) -> List[str]:
    """
    Parse DOCX file and extract clauses.

    Args:
        file_path: Path to DOCX file
        min_clause_length: Minimum character length for a clause

    Returns:
        List of clause strings
    """
    doc = Document(file_path)
    clauses = []

    for para in doc.paragraphs:
        text = para.text.strip()
        # Filter out very short paragraphs (likely headers/footers)
        if len(text) >= min_clause_length:
            clauses.append(text)

    return clauses


def parse_docx_from_bytes(file_bytes: bytes, min_clause_length: int = 50) -> List[str]:
    """
    Parse DOCX from bytes and extract clauses.

    Useful for Gradio file uploads.

    Args:
        file_bytes: DOCX file content as bytes
        min_clause_length: Minimum character length for a clause

    Returns:
        List of clause strings
    """
    import io
    doc = Document(io.BytesIO(file_bytes))
    clauses = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if len(text) >= min_clause_length:
            clauses.append(text)

    return clauses
