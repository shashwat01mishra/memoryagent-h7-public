"""
tests/test_resolution_geometry.py
-----------------------------------
Tests for resolution_all, resolution_valid, geometry_distortion in metrics/resolution.py

Can be run standalone: python tests/test_resolution_geometry.py
No embedder required — uses synthetic numpy vectors.
"""

import sys
sys.path.append(".")

import numpy as np
from metrics.resolution import (
    resolution_score,
    resolution_all,
    resolution_valid,
    geometry_distortion,
)


def _vec(*values) -> np.ndarray:
    return np.array(values, dtype=float)


# ── basic sanity checks on existing resolution_score ─────────────────────────

def test_resolution_score_nan_for_zero_chunks():
    result = resolution_score([])
    assert np.isnan(result), f"Expected nan for 0 chunks, got {result}"


def test_resolution_score_nan_for_one_chunk():
    result = resolution_score([_vec(1, 0, 0)])
    assert np.isnan(result), f"Expected nan for 1 chunk, got {result}"


def test_resolution_score_finite_for_two_chunks():
    result = resolution_score([_vec(1, 0, 0), _vec(0, 1, 0)])
    assert np.isfinite(result), f"Expected finite value for 2 orthogonal chunks, got {result}"
    # Orthogonal vectors: cosine distance = 1
    assert abs(result - 1.0) < 1e-6, f"Expected ~1.0 for orthogonal, got {result}"


def test_resolution_score_zero_for_identical_chunks():
    v = _vec(1, 0, 0)
    result = resolution_score([v, v])
    assert abs(result - 0.0) < 1e-6, f"Expected ~0.0 for identical chunks, got {result}"


# ── resolution_all ────────────────────────────────────────────────────────────

def test_resolution_all_matches_resolution_score():
    """resolution_all is just an explicit alias for resolution_score."""
    vecs = [_vec(1, 0, 0), _vec(0, 1, 0), _vec(0, 0, 1)]
    assert resolution_all(vecs) == resolution_score(vecs)


def test_resolution_all_nan_for_insufficient():
    assert np.isnan(resolution_all([]))
    assert np.isnan(resolution_all([_vec(1, 0)]))


# ── resolution_valid ──────────────────────────────────────────────────────────

def test_resolution_valid_excludes_fragment_chunks():
    """
    Chunks with zero sentence embeddings (fragments) must be excluded.
    resolution_valid should only use the two valid chunks, not all three.
    """
    # Two semantically distinct chunks with sentences
    chunk_A = [_vec(1, 0, 0), _vec(0.9, 0.1, 0)]
    chunk_B = [_vec(0, 1, 0), _vec(0.1, 0.9, 0)]
    # One fragment chunk (no sentences)
    chunk_fragment: list = []

    result = resolution_valid([chunk_A, chunk_B, chunk_fragment])
    assert np.isfinite(result), f"Expected finite result when 2 valid chunks exist, got {result}"


def test_resolution_valid_nan_when_only_one_valid_chunk():
    chunk_A = [_vec(1, 0, 0)]
    chunk_fragment: list = []
    result = resolution_valid([chunk_A, chunk_fragment])
    assert np.isnan(result), (
        f"Expected nan when only 1 valid chunk, got {result}"
    )


def test_resolution_valid_nan_for_all_fragments():
    result = resolution_valid([[], [], []])
    assert np.isnan(result), f"Expected nan for all-fragment input, got {result}"


def test_resolution_valid_equals_resolution_all_when_no_fragments():
    """When no fragment chunks exist, Resolution(valid) == Resolution(all)."""
    chunk_A = [_vec(1, 0, 0)]
    chunk_B = [_vec(0, 1, 0)]
    chunk_C = [_vec(0, 0, 1)]

    # resolution_valid uses centroids of single-sentence chunks = the sentence vectors
    r_valid = resolution_valid([chunk_A, chunk_B, chunk_C])
    # For resolution_all we need flat embeddings (the centroids)
    centroids = [_vec(1, 0, 0), _vec(0, 1, 0), _vec(0, 0, 1)]
    r_all = resolution_all(centroids)

    assert abs(r_valid - r_all) < 1e-6, (
        f"Expected valid == all when no fragments: valid={r_valid}, all={r_all}"
    )


# ── geometry_distortion ───────────────────────────────────────────────────────

def test_geometry_distortion_zero_when_no_fragments():
    """If no fragment chunks exist, distortion should be ~0."""
    chunk_A = [_vec(1, 0, 0)]
    chunk_B = [_vec(0, 1, 0)]
    # Flat embeddings for resolution_all
    all_embeddings = [_vec(1, 0, 0), _vec(0, 1, 0)]
    valid_embeddings = [chunk_A, chunk_B]

    distortion = geometry_distortion(all_embeddings, valid_embeddings)
    assert abs(distortion) < 1e-6, (
        f"Expected ~0 distortion when no fragments: {distortion}"
    )


def test_geometry_distortion_nonzero_with_fragments():
    """
    When fragment chunks are present, resolution_all includes their embeddings
    while resolution_valid does not. The two values should differ.
    """
    # Three semantically distinct vectors
    v_a = _vec(1, 0, 0)
    v_b = _vec(0, 1, 0)
    v_frag = _vec(0.5, 0.5, 0)  # a fragment somewhere in between

    # resolution_all: all three chunk embeddings
    all_embeddings = [v_a, v_b, v_frag]

    # resolution_valid: only chunks with >= 1 sentence; fragment has none
    chunk_A = [v_a]
    chunk_B = [v_b]
    chunk_frag: list = []
    valid_embeddings = [chunk_A, chunk_B, chunk_frag]

    distortion = geometry_distortion(all_embeddings, valid_embeddings)
    assert np.isfinite(distortion), f"Expected finite distortion, got {distortion}"
    assert distortion >= 0.0, f"Distortion must be non-negative, got {distortion}"
    # Fragment at (0.5, 0.5, 0) is between v_a and v_b, so including it
    # reduces apparent mean pairwise distance → distortion > 0
    assert distortion > 0.0, (
        f"Expected nonzero distortion when fragment included in all but not valid: {distortion}"
    )


def test_geometry_distortion_nan_when_resolution_nan():
    """If either resolution is nan, distortion must also be nan."""
    # resolution_all will be nan (only 1 embedding)
    d1 = geometry_distortion([_vec(1, 0)], [[_vec(1, 0)], [_vec(0, 1)]])
    assert np.isnan(d1), f"Expected nan when resolution_all is nan, got {d1}"

    # resolution_valid will be nan (only 1 valid chunk)
    d2 = geometry_distortion(
        [_vec(1, 0), _vec(0, 1)],
        [[_vec(1, 0)], []],
    )
    assert np.isnan(d2), f"Expected nan when resolution_valid is nan, got {d2}"


if __name__ == "__main__":
    tests = [
        test_resolution_score_nan_for_zero_chunks,
        test_resolution_score_nan_for_one_chunk,
        test_resolution_score_finite_for_two_chunks,
        test_resolution_score_zero_for_identical_chunks,
        test_resolution_all_matches_resolution_score,
        test_resolution_all_nan_for_insufficient,
        test_resolution_valid_excludes_fragment_chunks,
        test_resolution_valid_nan_when_only_one_valid_chunk,
        test_resolution_valid_nan_for_all_fragments,
        test_resolution_valid_equals_resolution_all_when_no_fragments,
        test_geometry_distortion_zero_when_no_fragments,
        test_geometry_distortion_nonzero_with_fragments,
        test_geometry_distortion_nan_when_resolution_nan,
    ]

    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1

    print()
    if failed:
        print(f"{failed}/{len(tests)} tests FAILED")
        sys.exit(1)
    else:
        print(f"All {len(tests)} resolution/geometry tests passed.")
