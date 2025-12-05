"""
BERT embedding generation and similarity calculations.

Provides caching and cosine similarity computation for clause embeddings.
"""
from typing import Dict, Optional
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingCache:
    """Cache for BERT embeddings to improve performance."""

    def __init__(self):
        self._cache: Dict[str, np.ndarray] = {}

    def get(self, text: str) -> Optional[np.ndarray]:
        """Get cached embedding for text."""
        return self._cache.get(text)

    def set(self, text: str, embedding: np.ndarray) -> None:
        """Cache embedding for text."""
        self._cache[text] = embedding

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()

    def __contains__(self, text: str) -> bool:
        """Check if text is in cache."""
        return text in self._cache


def embed_text(
    text: str,
    model: SentenceTransformer,
    cache: Optional[EmbeddingCache] = None
) -> np.ndarray:
    """
    Generate BERT embedding for text with optional caching.

    Args:
        text: Text to embed
        model: SentenceTransformer model instance
        cache: Optional embedding cache

    Returns:
        NumPy array containing the text embedding
    """
    if cache is not None and text in cache:
        return cache.get(text)

    vec = model.encode(text)

    if cache is not None:
        cache.set(text, vec)

    return vec


def cosine_similarity(
    text_a: str,
    text_b: str,
    model: SentenceTransformer,
    cache: Optional[EmbeddingCache] = None
) -> float:
    """
    Calculate cosine similarity between two text strings.

    Args:
        text_a: First text string
        text_b: Second text string
        model: SentenceTransformer model instance
        cache: Optional embedding cache

    Returns:
        Cosine similarity score between 0 and 1
    """
    vec_a = embed_text(text_a, model, cache)
    vec_b = embed_text(text_b, model, cache)

    return float(
        np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    )