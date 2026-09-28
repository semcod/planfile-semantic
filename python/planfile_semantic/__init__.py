"""Ultra-fast text similarity, n-grams, Jaccard and duplicate detection with Rust acceleration."""

from __future__ import annotations

from typing import Any

try:
    from .planfile_semantic_rs import (
        similarity_matrix as _rs_similarity_matrix,
        lexical_similarity as _rs_lexical_similarity,
        find_duplicate_pairs as _rs_find_duplicate_pairs,
    )
    HAS_RUST_SEMANTIC = True
except ImportError:
    try:
        from planfile_semantic_rs import (
            similarity_matrix as _rs_similarity_matrix,
            lexical_similarity as _rs_lexical_similarity,
            find_duplicate_pairs as _rs_find_duplicate_pairs,
        )
        HAS_RUST_SEMANTIC = True
    except ImportError:
        HAS_RUST_SEMANTIC = False


def similarity_matrix(texts: list[str]) -> list[list[float]]:
    """Compute pairwise similarity matrix for a list of texts."""
    if HAS_RUST_SEMANTIC:
        return _rs_similarity_matrix(texts)
    # Pure Python fallback
    n = len(texts)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 1.0
            elif j > i:
                score = lexical_similarity(texts[i], texts[j])
                matrix[i][j] = matrix[j][i] = score
    return matrix


def lexical_similarity(a: str, b: str) -> float:
    """Compute lexical similarity score (0.0 to 1.0) between two strings."""
    if HAS_RUST_SEMANTIC:
        return _rs_lexical_similarity(a, b)
    # Pure Python fallback
    from planfile.core.semantic import lexical_similarity as _py_lex
    return _py_lex(a, b)


def find_duplicate_pairs(
    ids: list[str],
    texts: list[str],
    threshold: float = 0.85,
) -> list[tuple[str, str, float]]:
    """Find pairs of documents whose similarity exceeds threshold."""
    if HAS_RUST_SEMANTIC:
        return _rs_find_duplicate_pairs(ids, texts, threshold)
    matrix = similarity_matrix(texts)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            score = matrix[i][j]
            if score >= threshold:
                pairs.append((ids[i], ids[j], score))
    pairs.sort(key=lambda p: p[2], reverse=True)
    return pairs


__all__ = [
    "similarity_matrix",
    "lexical_similarity",
    "find_duplicate_pairs",
    "HAS_RUST_SEMANTIC",
]
