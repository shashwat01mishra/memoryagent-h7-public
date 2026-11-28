import numpy as np
from h7.scorer import cosine_similarity


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    """
    Row-normalize an embedding matrix.
    Prevent division-by-zero for zero vectors.
    """
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-8, norms)
    return mat / norms


__all__ = ["cosine_similarity", "_normalize_matrix"]

