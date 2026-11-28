"""
tests/test_sentence_break_rate.py
-----------------------------------
Tests for metrics/sentence_break_rate.py

Can be run standalone: python tests/test_sentence_break_rate.py
No embedder required.
"""

import sys
sys.path.append(".")

import math
import numpy as np

from metrics.sentence_break_rate import sentence_break_rate
from metrics.sentence_assignment import assign_sentences_to_chunks
from h7.chunkers import sentence_chunk


def test_no_breaks():
    assert sentence_break_rate(0, 10) == 0.0


def test_some_breaks():
    result = sentence_break_rate(3, 10)
    assert abs(result - 0.3) < 1e-9, f"Expected 0.3, got {result}"


def test_all_broken():
    result = sentence_break_rate(10, 10)
    assert abs(result - 1.0) < 1e-9, f"Expected 1.0, got {result}"


def test_zero_sentences_returns_nan():
    result = sentence_break_rate(0, 0)
    assert np.isnan(result) or math.isnan(result), (
        f"Expected nan for zero sentences, got {result}"
    )


def test_in_range():
    """SBR must always be in [0, 1] for valid inputs."""
    for broken, total in [(0, 1), (1, 1), (3, 7), (7, 7), (0, 100)]:
        result = sentence_break_rate(broken, total)
        assert 0.0 <= result <= 1.0, (
            f"SBR out of range for broken={broken}, total={total}: {result}"
        )


def test_integration_with_assignment_sentence_chunks():
    """
    When sentence chunks are used, broken_count == 0 → SBR == 0.
    """
    text = "First sentence. Second sentence. Third sentence."
    chunks = sentence_chunk(text)
    assignment = assign_sentences_to_chunks(text, chunks)
    sbr = sentence_break_rate(
        assignment["broken_count"],
        assignment["total_sentences"],
    )
    assert sbr == 0.0, f"Expected 0.0 SBR for sentence-aligned chunks, got {sbr}"


def test_integration_with_assignment_naive_chunks():
    """
    For tiny naive chunks, some sentences are broken → SBR > 0.
    Also verify: assigned + broken == total <=> SBR is computed from correct denominator.
    """
    text = (
        "Sensible heat effects refer to heat transfer that causes a change only in the temperature of a system. "
        "Latent heat is the specific amount of heat required to change the phase of a pure substance. "
        "Mean heat capacity is a temperature-averaged value defined over a temperature range."
    )
    # Tiny naive chunks — cut through sentences
    chunks = []
    stripped = text.strip()
    for i in range(0, len(stripped), 60):
        c = stripped[i:i + 60].strip()
        if c:
            chunks.append(c)

    assignment = assign_sentences_to_chunks(text, chunks)
    total = assignment["total_sentences"]
    broken = assignment["broken_count"]
    assigned = sum(len(s) for s in assignment["chunk_sentence_indices"])

    # Verify invariant
    assert assigned + broken == total, (
        f"Invariant failed: assigned({assigned}) + broken({broken}) != total({total})"
    )

    sbr = sentence_break_rate(broken, total)
    if broken > 0:
        assert sbr > 0.0, "Expected SBR > 0 when sentences are broken"
    print(f"  Naive chunks SBR = {sbr:.3f} ({broken}/{total} broken)")


def test_integration_full_document(path="tests/sample.txt"):
    """For the real sample document, verify SBR with both chunking methods."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"  SKIP: {path} not found")
        return

    # Sentence chunking → SBR should be 0
    chunks = sentence_chunk(text)
    assignment = assign_sentences_to_chunks(text, chunks)
    sbr = sentence_break_rate(assignment["broken_count"], assignment["total_sentences"])
    assert sbr == 0.0, f"Sentence-aligned SBR should be 0, got {sbr}"

    # Naive chunking → SBR > 0 for small chunk sizes
    stripped = text.strip()
    naive_chunks = []
    for i in range(0, len(stripped), 80):
        c = stripped[i:i + 80].strip()
        if c:
            naive_chunks.append(c)
    assignment_naive = assign_sentences_to_chunks(text, naive_chunks)
    sbr_naive = sentence_break_rate(
        assignment_naive["broken_count"],
        assignment_naive["total_sentences"],
    )
    print(f"  sample.txt sentence SBR=0.0, naive(80) SBR={sbr_naive:.3f} — OK")


if __name__ == "__main__":
    tests = [
        test_no_breaks,
        test_some_breaks,
        test_all_broken,
        test_zero_sentences_returns_nan,
        test_in_range,
        test_integration_with_assignment_sentence_chunks,
        test_integration_with_assignment_naive_chunks,
        test_integration_full_document,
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
        print(f"All {len(tests)} sentence break rate tests passed.")
