"""
LLM integration for generating contract change explanations.

Supports local Ollama for generating natural language explanations.
"""
import hashlib
from typing import List, Dict, Optional

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Concise system prompt - keep model in context, minimize token overhead
SYSTEM_PROMPT = """Legal contract analyst. Explain changes in 2-3 sentences focusing on legal/business implications.
Highlight shifts in liability, obligations, or rights."""

RECOMMENDATION_PROMPT = """You are a contract-drafting assistant. Propose a recommended clause that harmonizes or improves the difference.
Maintain legal clarity and keep it concise."""

# Keep model loaded for 10 minutes to avoid reload overhead between calls
OLLAMA_KEEP_ALIVE = "10m"


class LLMExplanationCache:
    """Cache for LLM-generated explanations to reduce redundant API calls."""

    def __init__(self):
        self._cache: Dict[str, str] = {}

    def _make_key(self, clause_a: str, clause_b: str, model: str) -> str:
        """Create cache key from clause pair and model."""
        content = f"{clause_a}||{clause_b}||{model}"
        return hashlib.md5(content.encode()).hexdigest()

    def get(self, clause_a: str, clause_b: str, model: str) -> Optional[str]:
        """Get cached explanation for clause pair."""
        key = self._make_key(clause_a, clause_b, model)
        return self._cache.get(key)

    def set(self, clause_a: str, clause_b: str, model: str, explanation: str) -> None:
        """Cache explanation for clause pair."""
        key = self._make_key(clause_a, clause_b, model)
        self._cache[key] = explanation

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()

    def __len__(self) -> int:
        """Return number of cached explanations."""
        return len(self._cache)


def _call_ollama(prompt: str, model: str = "llama3.1:8b") -> str:
    """Call local Ollama instance."""
    r = ollama.generate(
        model=model,
        system=SYSTEM_PROMPT,
        prompt=prompt,
        keep_alive=OLLAMA_KEEP_ALIVE
    )
    return r.get("response", "").strip()


def explain_change(
    clause_a: str,
    clause_b: str,
    llm_model: str = "llama3.1:8b",
    cache: Optional[LLMExplanationCache] = None
) -> str:
    """
    Generate LLM explanation for a contract change.

    Args:
        clause_a: Original clause text
        clause_b: Revised clause text
        llm_model: Ollama model to use
        cache: Optional LLM explanation cache

    Returns:
        Natural language explanation of the change
    """
    # Check cache first
    if cache is not None:
        cached = cache.get(clause_a, clause_b, llm_model)
        if cached is not None:
            return cached

    try:
        prompt = (
            "Briefly explain this contract change in 2–3 sentences.\n\n"
            f"original: {clause_a[:500]}\n"
            f"revised: {clause_b[:500]}"
        )

        if OLLAMA_AVAILABLE:
            explanation = _call_ollama(prompt, llm_model)
        else:
            raise Exception("Ollama not available")

        # Cache the result
        if cache is not None:
            cache.set(clause_a, clause_b, llm_model, explanation)

        return explanation
    except Exception as e:
        # Fallback if LLM is not available
        if clause_a == "[new clause]":
            return "New clause added to the contract."
        elif clause_b == "[deleted]":
            return "Clause removed from the original contract."
        else:
            return "Clause modified - manual review recommended."


def explain_changes_batch(
    changes: List[Dict],
    llm_model: str = "llama3.1:8b",
    cache: Optional[LLMExplanationCache] = None,
    batch_size: int = 5
) -> List[str]:
    """
    Generate LLM explanations for multiple changes in batched calls.

    Batching reduces overhead by making fewer LLM calls with multiple changes per call.

    Args:
        changes: List of change dicts with 'clause_a' and 'clause_b' keys
        llm_model: Ollama model to use
        cache: Optional LLM explanation cache
        batch_size: Number of changes to explain per LLM call (default 5)

    Returns:
        List of explanations in the same order as input changes
    """
    if not changes:
        return []

    explanations = []
    uncached_indices = []
    uncached_changes = []

    # Check cache for each change first
    for i, change in enumerate(changes):
        clause_a = change.get("clause_a", "[new clause]")
        clause_b = change.get("clause_b", "[deleted]")

        if cache is not None:
            cached = cache.get(clause_a, clause_b, llm_model)
            if cached is not None:
                explanations.append((i, cached))
                continue

        uncached_indices.append(i)
        uncached_changes.append(change)

    # Process uncached changes in batches
    for batch_start in range(0, len(uncached_changes), batch_size):
        batch = uncached_changes[batch_start:batch_start + batch_size]
        batch_indices = uncached_indices[batch_start:batch_start + batch_size]

        if len(batch) == 1:
            # Single change - use regular function
            change = batch[0]
            explanation = explain_change(
                change.get("clause_a", "[new clause]"),
                change.get("clause_b", "[deleted]"),
                llm_model,
                cache
            )
            explanations.append((batch_indices[0], explanation))
        else:
            # Multiple changes - batch them
            prompt_parts = ["Explain each contract change below in 2-3 sentences. Number your responses.\n"]
            for j, change in enumerate(batch, 1):
                clause_a = change.get("clause_a", "[new clause]")[:300]
                clause_b = change.get("clause_b", "[deleted]")[:300]
                prompt_parts.append(f"\n{j}. Original: {clause_a}\n   Revised: {clause_b}")

            prompt = "\n".join(prompt_parts)

            try:
                if OLLAMA_AVAILABLE:
                    response = _call_ollama(prompt, llm_model)
                else:
                    raise Exception("No LLM backend available")

                # Parse numbered responses
                batch_explanations = _parse_batch_response(response, len(batch))

                for j, (idx, change) in enumerate(zip(batch_indices, batch)):
                    explanation = batch_explanations[j] if j < len(batch_explanations) else "Change detected - review recommended."
                    explanations.append((idx, explanation))

                    # Cache individual results
                    if cache is not None:
                        cache.set(
                            change.get("clause_a", "[new clause]"),
                            change.get("clause_b", "[deleted]"),
                            llm_model,
                            explanation
                        )

            except Exception as e:
                for idx, change in zip(batch_indices, batch):
                    explanation = explain_change(
                        change.get("clause_a", "[new clause]"),
                        change.get("clause_b", "[deleted]"),
                        llm_model,
                        cache
                    )
                    explanations.append((idx, explanation))

    # Sort by original index and return just the explanations
    explanations.sort(key=lambda x: x[0])
    return [exp for _, exp in explanations]


def _parse_batch_response(response: str, expected_count: int) -> List[str]:
    """
    Parse numbered responses from batch LLM output.

    Handles formats like:
    1. First explanation here.
    2. Second explanation here.
    """
    import re

    # Try to split by numbered patterns (1., 2., etc.)
    parts = re.split(r'\n\s*\d+[\.\)]\s*', response)

    # Remove empty first element if present (before first number)
    if parts and not parts[0].strip():
        parts = parts[1:]

    # Clean up each part
    explanations = [p.strip() for p in parts if p.strip()]

    # If parsing failed, try alternative approach
    if len(explanations) < expected_count:
        # Fall back to splitting by double newlines
        alt_parts = response.split('\n\n')
        alt_explanations = [p.strip() for p in alt_parts if p.strip()]
        if len(alt_explanations) >= expected_count:
            explanations = alt_explanations[:expected_count]

    # Pad with generic message if still short
    while len(explanations) < expected_count:
        explanations.append("Change detected - review recommended.")

    return explanations[:expected_count]


def recommend_clause(
    clause_a: str,
    clause_b: str,
    change_type: str,
    llm_model: str = "llama3.1:8b",
    cache: Optional[LLMExplanationCache] = None
) -> str:
    """
    Generate a recommended clause that harmonizes between original and revised versions.

    Args:
        clause_a: Original clause text
        clause_b: Revised clause text
        change_type: Type of change (modified, added, deleted)
        llm_model: Ollama model to use
        cache: Optional LLM explanation cache

    Returns:
        Recommended clause text
    """
    # For recommendations, use a different cache key pattern
    cache_key_a = f"RECOMMEND:{clause_a}"
    cache_key_b = f"RECOMMEND:{clause_b}"

    if cache is not None:
        cached = cache.get(cache_key_a, cache_key_b, llm_model)
        if cached is not None:
            return cached

    try:
        prompt = f"""Change type: {change_type}

Clause A (original):
{clause_a[:500]}

Clause B (revised):
{clause_b[:500]}

Write one recommended clause that harmonizes or reasonably chooses between them."""

        if OLLAMA_AVAILABLE:
            recommendation = ollama.generate(
                model=llm_model,
                system=RECOMMENDATION_PROMPT,
                prompt=prompt,
                keep_alive=OLLAMA_KEEP_ALIVE
            ).get("response", "").strip()
        else:
            raise Exception("Ollama not available")

        # Cache the result
        if cache is not None:
            cache.set(cache_key_a, cache_key_b, llm_model, recommendation)

        return recommendation
    except Exception as e:
        # Fallback recommendations
        if change_type == "added":
            return f"Review and approve the new clause: {clause_b[:200]}..."
        elif change_type == "deleted":
            return "Consider if this clause should be restored or remains unnecessary."
        else:
            return "Review both versions and select the most appropriate wording for your agreement."


def recommend_clauses_batch(
    changes: List[Dict],
    llm_model: str = "llama3.1:8b",
    cache: Optional[LLMExplanationCache] = None,
    max_recommendations: int = 10
) -> List[Dict]:
    """
    Generate LLM recommendations for multiple changes.

    Args:
        changes: List of change dicts with 'clause_a', 'clause_b', and 'type' keys
        llm_model: Ollama model to use
        cache: Optional LLM explanation cache
        max_recommendations: Maximum number of recommendations to generate (0 = no limit)

    Returns:
        List of recommendation dicts with change info and recommended clause
    """
    if not changes:
        return []

    # Limit recommendations if requested
    changes_to_process = changes
    if max_recommendations > 0 and len(changes) > max_recommendations:
        # Sort by similarity (lowest first = most changed)
        changes_sorted = sorted(changes, key=lambda x: x.get("similarity", 1.0))
        changes_to_process = changes_sorted[:max_recommendations]

    recommendations = []
    print(f"Generating {len(changes_to_process)} recommendations...")

    for i, change in enumerate(changes_to_process):
        clause_a = change.get("clause_a", "[new clause]")
        clause_b = change.get("clause_b", "[deleted]")
        change_type = change.get("type", "modified")

        recommended = recommend_clause(clause_a, clause_b, change_type, llm_model, cache)

        recommendations.append({
            "change_type": change_type,
            "clause_num_a": change.get("clause_num_a"),
            "clause_num_b": change.get("clause_num_b"),
            "clause_a": clause_a,
            "clause_b": clause_b,
            "recommended": recommended,
            "similarity": change.get("similarity", 0.0),
            "user_choice": None  # User can fill with "A", "B", or "R"
        })

    return recommendations
