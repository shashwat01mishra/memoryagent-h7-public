from __future__ import annotations

import numpy as np

from metrics.resolution import (
    resolution_score,
    chunk_centroids,
)


def chunk_coherence(
    chunk_sentence_embeddings: list[list[np.ndarray]],
) -> float:
    """
    Compute mean pairwise cosine similarity within each chunk,
    averaged across chunks.

    Returns np.nan if no chunk contains at least two sentences.
    """
    valid_scores = []

    for chunk in chunk_sentence_embeddings:
        if len(chunk) < 2:
            continue

        mat = np.stack(chunk)

        from metrics.utils import _normalize_matrix
        mat = _normalize_matrix(mat)

        sim = mat @ mat.T

        n = len(chunk)

        np.fill_diagonal(sim, 0.0)

        mean_sim = sim.sum() / (n * (n - 1))
        valid_scores.append(float(mean_sim))

    if not valid_scores:
        return np.nan

    return float(np.mean(valid_scores))


def semantic_fisher_score(
    chunk_sentence_embeddings: list[list[np.ndarray]],
) -> dict:
    """
    Compute a Fisher-like discriminability score:

        SFS =
            ResolutionScore
            -------------------------
            1 - ChunkCoherence

    Returns:
        dict containing:
            resolution
            coherence
            within_dispersion
            sfs
            reason
    """
    centroids = chunk_centroids(
        chunk_sentence_embeddings
    )

    resolution = resolution_score(centroids)
    coherence = chunk_coherence(
        chunk_sentence_embeddings
    )

    if np.isnan(resolution):
        return {
            "resolution": np.nan,
            "coherence": coherence,
            "within_dispersion": np.nan,
            "sfs": np.nan,
            "reason": "insufficient_chunks",
        }

    if np.isnan(coherence):
        return {
            "resolution": resolution,
            "coherence": np.nan,
            "within_dispersion": np.nan,
            "sfs": np.nan,
            "reason": "no_valid_chunks_for_coherence",
        }

    within_dispersion = 1.0 - coherence

    sfs = resolution / (within_dispersion + 1e-8)

    return {
        "resolution": resolution,
        "coherence": coherence,
        "within_dispersion": within_dispersion,
        "sfs": float(sfs),
        "reason": None,
    }

