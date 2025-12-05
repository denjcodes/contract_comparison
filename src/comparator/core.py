"""
Core contract comparison logic

Uses LegalBERT embeddings and semantic similarity for contract change detection.
"""
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
from sentence_transformers import SentenceTransformer

from .embeddings import EmbeddingCache, cosine_similarity
from .llm import explain_changes_batch, recommend_clauses_batch, LLMExplanationCache

# Suppress tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _get_device() -> str:
    """
    Detect best available device for model inference.

    Returns:
        Device string: "cuda" if GPU available, otherwise "cpu"
    """
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU detected: {gpu_name}")
        return device
    else:
        print("No GPU detected, using CPU")
        return "cpu"


class ContractComparator:
    """
    Main class for comparing legal contracts using BERT embeddings and LLM.

    Simplified version without file loading - operates directly on text clauses.

    Example usage:
        comparator = ContractComparator(llm_model="llama3.1:8b")
        results = comparator.compare_clauses(clauses_original, clauses_revised)
    """

    def __init__(self, llm_model: str = "llama3.1:8b"):
        """
        Initialize the comparator with BERT model and LLM.

        Args:
            llm_model: Ollama model name to use for explanations
        """
        print("Initializing Contract Comparator...")
        print("Loading LegalBERT model...")

        # Set environment variable to suppress tokenizers warnings
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        # Detect best available device (GPU if available, otherwise CPU)
        device = _get_device()

        # Use HuggingFace LegalBERT model directly
        self.bert = SentenceTransformer("nlpaueb/legal-bert-base-uncased", device=device)

        print(f"LegalBERT loaded on {device.upper()} - Max sequence length: {self.bert.max_seq_length}")
        print(f"Embedding dimension: {self.bert.get_sentence_embedding_dimension()}")

        self.llm_model = llm_model
        self._emb_cache = EmbeddingCache()
        self._llm_cache = LLMExplanationCache()
        print("Caching enabled for embeddings and LLM explanations")

    def _extract_heading(self, clause: str) -> Optional[str]:
        """
        Extract heading text from a clause.

        Tries two strategies:
        1. Extract from numbered clause pattern at start of text
        2. Extract from [HEADING] markers (if present)

        Args:
            clause: Clause text that may contain heading

        Returns:
            Heading text without markers/numbers, or None if no heading found
        """
        # Strategy 1: Extract from numbered clause pattern at start of text
        # Matches: "10. Insurance." or "14. Publication" at the beginning
        # Pattern: number + period/paren + space + capitalized words + optional period/colon
        match = re.match(r'^(\d+[\.)]\s+)([A-Z][a-zA-Z\s,/\-]+?)[\.\:]?\s', clause)
        if match:
            heading = match.group(2).strip()
            return heading.lower()

        # Strategy 2: Extract from [HEADING] markers (if using PDF TOC or Docling)
        match = re.search(r'\[HEADING\](.*?)\[/HEADING\]', clause)
        if match:
            heading = match.group(1).strip()
            # Remove clause numbers to get just the title
            heading = re.sub(r'^\d+[\.)]\s*', '', heading)
            return heading.lower()

        return None

    def _headings_match(self, heading_a: Optional[str], heading_b: Optional[str]) -> bool:
        """
        Check if two headings are similar enough to match clauses.

        Args:
            heading_a: Heading from clause A (lowercase, no numbers)
            heading_b: Heading from clause B (lowercase, no numbers)

        Returns:
            True if headings match or are very similar
        """
        # If either has no heading, can't use heading for matching
        if not heading_a or not heading_b:
            return True  # Allow semantic matching to decide

        # Exact match
        if heading_a == heading_b:
            return True

        # Check if one heading is substring of the other
        if heading_a in heading_b or heading_b in heading_a:
            return True

        # Check word overlap
        words_a = set(heading_a.split())
        words_b = set(heading_b.split())
        # Require at least 50% word overlap
        if len(words_a) > 0 and len(words_b) > 0:
            overlap = len(words_a & words_b) / min(len(words_a), len(words_b))
            if overlap >= 0.5:
                return True

        return False

    def _get_match_threshold(self, heading_a: Optional[str], heading_b: Optional[str]) -> float:
        """
        Determine similarity threshold for matching two clauses based on their headings.

        Args:
            heading_a: Heading from clause A
            heading_b: Heading from clause B

        Returns:
            Minimum similarity threshold required for these clauses to match
        """
        # Thresholds
        MIN_MATCH_SAME_HEADING = 0.70
        MIN_MATCH_DIFF_HEADING = 0.92
        MIN_MATCH_NO_HEADING = 0.88

        # Check if both clauses have headings
        if heading_a and heading_b:
            # Check if headings are compatible
            if self._headings_match(heading_a, heading_b):
                return MIN_MATCH_SAME_HEADING  # Lower threshold for same heading
            else:
                return MIN_MATCH_DIFF_HEADING  # Higher threshold for different headings
        else:
            # At least one clause has no heading
            return MIN_MATCH_NO_HEADING

    def _batch_embed(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts in one batch (optimized).

        Uses cache for individual texts if available, otherwise batch encodes
        all non-cached texts together for performance.

        Args:
            texts: List of text strings to embed

        Returns:
            NumPy array of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])

        embeddings = []
        texts_to_encode = []
        indices_to_encode = []

        # Check cache first
        for i, text in enumerate(texts):
            if text in self._emb_cache:
                embeddings.append((i, self._emb_cache.get(text)))
            else:
                texts_to_encode.append(text)
                indices_to_encode.append(i)

        # Batch encode uncached texts
        if texts_to_encode:
            batch_embeddings = self.bert.encode(
                texts_to_encode,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True
            )

            # Cache the new embeddings
            for text, embedding in zip(texts_to_encode, batch_embeddings):
                self._emb_cache.set(text, embedding)

            # Add to results with correct indices
            for idx, embedding in zip(indices_to_encode, batch_embeddings):
                embeddings.append((idx, embedding))

        # Sort by original index and extract embeddings
        embeddings.sort(key=lambda x: x[0])
        return np.array([emb for _, emb in embeddings])

    def _compute_similarity_matrix(
        self,
        embeddings_a: np.ndarray,
        embeddings_b: np.ndarray
    ) -> np.ndarray:
        """
        Compute pairwise cosine similarity matrix between two embedding sets.

        Args:
            embeddings_a: Array of shape (n, embedding_dim)
            embeddings_b: Array of shape (m, embedding_dim)

        Returns:
            Similarity matrix of shape (n, m)
        """
        if embeddings_a.size == 0 or embeddings_b.size == 0:
            return np.array([])

        return sklearn_cosine_similarity(embeddings_a, embeddings_b)

    def detect_changes(
        self,
        a: List[str],
        b: List[str],
        threshold: float = 0.999
    ) -> List[Dict]:
        """
        Detect semantic changes between two lists of clauses using pure semantic matching.

        Args:
            a: List of clauses from original contract
            b: List of clauses from modified contract
            threshold: Similarity threshold (clauses below this are considered changed)

        Returns:
            List of change dictionaries with type, clause numbers, and similarity
        """
        print(f"Comparing {len(a)} clauses vs {len(b)} clauses...")

        # Handle edge cases
        if len(a) == 0 and len(b) == 0:
            return []
        if len(a) == 0:
            return [{
                "type": "added",
                "clause_num_a": None,
                "clause_num_b": j + 1,
                "clause_a": "[new clause]",
                "clause_b": b[j],
                "similarity": 0.0
            } for j in range(len(b))]
        if len(b) == 0:
            return [{
                "type": "deleted",
                "clause_num_a": i + 1,
                "clause_num_b": None,
                "clause_a": a[i],
                "clause_b": "[deleted]",
                "similarity": 0.0
            } for i in range(len(a))]

        # Extract headings
        headings_a = [self._extract_heading(clause) for clause in a]
        headings_b = [self._extract_heading(clause) for clause in b]

        # Batch embed all clauses
        embeddings_a = self._batch_embed(a)
        embeddings_b = self._batch_embed(b)

        # Compute similarity matrix
        sim_matrix = self._compute_similarity_matrix(embeddings_a, embeddings_b)

        # Prepare cost matrix for optimal assignment matching
        cost_matrix = 1 - sim_matrix

        # Apply heading-based cost penalties
        for i in range(len(a)):
            for j in range(len(b)):
                required_threshold = self._get_match_threshold(headings_a[i], headings_b[j])
                if sim_matrix[i, j] < required_threshold:
                    cost_matrix[i, j] += 10.0  # Heavy penalty

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Filter matches based on thresholds
        matches: List[Tuple[int, int, float]] = []
        for i, j in zip(row_ind, col_ind):
            i_int = int(i)
            j_int = int(j)
            similarity = float(sim_matrix[i_int, j_int])
            required_threshold = self._get_match_threshold(headings_a[i_int], headings_b[j_int])

            if similarity >= required_threshold:
                matches.append((i_int, j_int, similarity))

        # Identify unmatched clauses
        matched_a = set(i for i, j, sim in matches)
        matched_b = set(j for i, j, sim in matches)

        deleted_indices = [i for i in range(len(a)) if i not in matched_a]
        added_indices = [j for j in range(len(b)) if j not in matched_b]

        # Generate change reports
        changes: List[Dict] = []

        # Add modified clauses
        for i, j, similarity in matches:
            if similarity < threshold:
                changes.append({
                    "type": "modified",
                    "clause_num_a": i + 1,
                    "clause_num_b": j + 1,
                    "clause_a": a[i],
                    "clause_b": b[j],
                    "similarity": similarity
                })

        # Add deleted clauses
        for i in deleted_indices:
            changes.append({
                "type": "deleted",
                "clause_num_a": i + 1,
                "clause_num_b": None,
                "clause_a": a[i],
                "clause_b": "[deleted]",
                "similarity": 0.0
            })

        # Add added clauses
        for j in added_indices:
            changes.append({
                "type": "added",
                "clause_num_a": None,
                "clause_num_b": j + 1,
                "clause_a": "[new clause]",
                "clause_b": b[j],
                "similarity": 0.0
            })

        print(f"Found {len(changes)} total changes")
        return changes

    def compare_clauses(
        self,
        clauses_a: List[str],
        clauses_b: List[str],
        explain_threshold: float = 0.90,
        max_explanations: int = 10,
        max_recommendations: int = 5
    ) -> Dict:
        """
        Compare two lists of clauses directly.

        Args:
            clauses_a: List of clauses from original contract
            clauses_b: List of clauses from modified contract
            explain_threshold: Similarity threshold for generating explanations
            max_explanations: Maximum number of explanations to generate (0 = no limit)
            max_recommendations: Maximum number of recommendations to generate (0 = no limit)

        Returns:
            Dictionary containing summary, changes, explanations, and recommendations
        """
        print(f"\nComparing {len(clauses_a)} vs {len(clauses_b)} clauses...")

        changes = self.detect_changes(clauses_a, clauses_b)

        summary = {
            "total_clauses_a": len(clauses_a),
            "total_clauses_b": len(clauses_b),
            "changed_clauses": len(changes),
            "change_rate": f"{(len(changes) / max(len(clauses_a), len(clauses_b)) * 100):.1f}%"
        }

        type_counts = {"deleted": 0, "added": 0, "modified": 0}
        for c in changes:
            type_counts[c["type"]] += 1

        print(f"- Deleted: {type_counts['deleted']}")
        print(f"- Added: {type_counts['added']}")
        print(f"- Modified: {type_counts['modified']}")

        # Generate explanations for significant changes
        sig = [c for c in changes if c.get("similarity", 1.0) < explain_threshold]
        explanations = []
        if sig:
            # Limit explanations to prevent timeout
            if max_explanations > 0 and len(sig) > max_explanations:
                print(f"Limiting explanations to {max_explanations} (found {len(sig)} changes)")
                sig_sorted = sorted(sig, key=lambda x: x.get("similarity", 1.0))
                sig = sig_sorted[:max_explanations]
            else:
                print(f"Generating {len(sig)} explanations...")

            batch_explanations = explain_changes_batch(sig, self.llm_model, self._llm_cache)
            for i, c in enumerate(sig):
                explanations.append({
                    "type": c["type"],
                    "clause_num_a": c["clause_num_a"],
                    "clause_num_b": c["clause_num_b"],
                    "similarity": c.get("similarity", 0.0),
                    "explanation": batch_explanations[i] if i < len(batch_explanations) else "Change detected."
                })

        # Generate recommendations for significant changes
        recommendations = []
        if changes and max_recommendations != 0:
            recommendations = recommend_clauses_batch(
                changes,
                self.llm_model,
                self._llm_cache,
                max_recommendations
            )

        return {
            "summary": summary,
            "changes": changes,
            "explanations": explanations,
            "recommendations": recommendations
        }
