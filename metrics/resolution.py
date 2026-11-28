from __future__ import annotations

import numpy as np

from metrics.utils import _normalize_matrix


def cosine_distance_matrix(embeddings: list[np.ndarray]) -> np.ndarray:
    """
    Compute the full pairwise cosine distance matrix.

    Returns:
        NxN matrix where:
            dist[i, j] = 1 - cosine(e_i, e_j)
    """
    if len(embeddings) == 0:
        return np.empty((0, 0))

    mat = np.stack(embeddings)
    mat = _normalize_matrix(mat)

    sim = mat @ mat.T
    dist = 1.0 - sim

    return dist


def resolution_score(chunk_embeddings: list[np.ndarray]) -> float:
    """
    Mean pairwise cosine distance between chunk embeddings.

    Interpretation:
        High score:
            chunks occupy distinct semantic regions.

        Low score:
            chunks are semantically compressed or collapsed.

    Returns:
        np.nan if fewer than 2 chunks exist.
    """
    n = len(chunk_embeddings)

    if n < 2:
        return np.nan

    dist = cosine_distance_matrix(chunk_embeddings)

    # ignore diagonal
    np.fill_diagonal(dist, 0.0)

    return float(dist.sum() / (n * (n - 1)))


def chunk_centroids(
    chunk_sentence_embeddings: list[list[np.ndarray]],
) -> list[np.ndarray]:
    """
    Compute one centroid per chunk.

    Args:
        chunk_sentence_embeddings:
            outer list = chunks
            inner list = sentence embeddings inside each chunk

    Returns:
        list of chunk centroid vectors.
    """
    centroids: list[np.ndarray] = []

    for chunk in chunk_sentence_embeddings:
        if len(chunk) == 0:
            continue

        mat = np.stack(chunk)
        centroid = np.mean(mat, axis=0)

        centroids.append(centroid)

    return centroids


# ---------------------------------------------------------------------------
# Stage 1: Resolution(all) vs Resolution(valid) + GeometryDistortion
# ---------------------------------------------------------------------------

def resolution_all(chunk_embeddings: list[np.ndarray]) -> float:
    """
    Resolution(all) — mean pairwise cosine distance between ALL chunk embeddings,
    including embeddings of fragment-only chunks (chunks with zero valid sentences).

    Alias for `resolution_score` kept separate so callers can be explicit about
    which definition they are using.

    Returns np.nan if fewer than 2 chunk embeddings are provided.
    """
    return resolution_score(chunk_embeddings)


def resolution_valid(
    chunk_sentence_embeddings: list[list[np.ndarray]],
) -> float:
    """
    Resolution(valid) — mean pairwise cosine distance between chunk centroids,
    computed only for chunks that have AT LEAST ONE valid sentence embedding.

    Fragment-only chunks (empty inner lists) are excluded entirely.

    Returns np.nan if fewer than 2 valid chunks remain after filtering.
    """
    valid_centroids = chunk_centroids(
        [c for c in chunk_sentence_embeddings if len(c) >= 1]
    )
    return resolution_score(valid_centroids)


def geometry_distortion(
    chunk_embeddings_all: list[np.ndarray],
    chunk_sentence_embeddings_valid: list[list[np.ndarray]],
) -> float:
    """
    GeometryDistortion = |Resolution(all) - Resolution(valid)|.

    Measures how much the inclusion of fragment-only chunks inflates or deflates
    the apparent resolution of the chunking scheme.

    Returns np.nan if either resolution is np.nan.
    """
    r_all = resolution_all(chunk_embeddings_all)
    r_valid = resolution_valid(chunk_sentence_embeddings_valid)

    if np.isnan(r_all) or np.isnan(r_valid):
        return np.nan

    return float(abs(r_all - r_valid))

