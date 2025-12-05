"""
Simple PDF parser using pdfplumber.

Extracts text from PDF files and splits into clauses based on paragraph breaks.
"""
from typing import List
import pdfplumber


def parse_pdf(file_path: str, min_clause_length: int = 50) -> List[str]:
    """
    Parse PDF file and extract clauses.

    Args:
        file_path: Path to PDF file
        min_clause_length: Minimum character length for a clause (filters out headers/footers)

    Returns:
        List of clause strings
    """
    clauses = []

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                # Split by double newlines (paragraph breaks)
                paragraphs = text.split('\n\n')
                for para in paragraphs:
                    # Clean up the paragraph
                    para = para.strip()
                    # Filter out very short paragraphs (likely headers/footers)
                    if len(para) >= min_clause_length:
                        clauses.append(para)

    return clauses


def parse_pdf_from_bytes(file_bytes: bytes, min_clause_length: int = 50) -> List[str]:
    """
    Parse PDF from bytes and extract clauses.

    Args:
        file_bytes: PDF file content as bytes
        min_clause_length: Minimum character length for a clause

    Returns:
        List of clause strings
    """
    import io
    clauses = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                # Split by double newlines (paragraph breaks)
                paragraphs = text.split('\n\n')
                for para in paragraphs:
                    # Clean up the paragraph
                    para = para.strip()
                    # Filter out very short paragraphs
                    if len(para) >= min_clause_length:
                        clauses.append(para)

    return clauses
