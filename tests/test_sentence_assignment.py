"""
tests/test_sentence_assignment.py
-----------------------------------
Tests for metrics/sentence_assignment.py

Can be run standalone: python tests/test_sentence_assignment.py
No embedder required.

Key invariant tested: assigned_count + broken_count == total_sentences
"""

import sys
sys.path.append(".")

from h7.chunkers import sentence_chunk, sentence_spans
from metrics.sentence_assignment import assign_sentences_to_chunks


# ── helpers ──────────────────────────────────────────────────────────────────

def _check_invariant(result: dict, label: str = "") -> None:
    """Assert assigned + broken == total for every result dict."""
    assigned = sum(len(s) for s in result["chunk_sentence_indices"])
    broken = result["broken_count"]
    total = result["total_sentences"]
    tag = f"[{label}] " if label else ""
    assert assigned + broken == total, (
        f"{tag}invariant violated: assigned({assigned}) + broken({broken}) != total({total})"
    )


# ── tests ─────────────────────────────────────────────────────────────────────

def test_sentence_chunks_fully_assigned():
    """
    When chunks == sentences, every sentence should be fully assigned.
    zero broken sentences expected.
    """
    text = "Hello world! This is a test. And a third sentence."
    chunks = sentence_chunk(text)

    result = assign_sentences_to_chunks(text, chunks)
    _check_invariant(result, "sentence-aligned")

    assert result["broken_count"] == 0, (
        f"Expected 0 broken for sentence-aligned chunks, got {result['broken_count']}: "
        f"{result['broken_indices']}"
    )
    assert result["total_sentences"] == len(chunks)
    # Each chunk should contain exactly one sentence
    for i, idxs in enumerate(result["chunk_sentence_indices"]):
        assert len(idxs) == 1, f"Chunk {i} has {len(idxs)} sentences, expected 1"


def test_naive_chunks_break_sentences():
    """
    Naive character chunking cuts through sentence boundaries.
    We expect some broken sentences.
    """
    text = (
        "Sensible heat effects refer to heat transfer that causes a change only in the temperature of a system. "
        "Latent heat is the specific amount of heat required to change the phase of a pure substance. "
        "Mean heat capacity is a temperature-averaged value defined over a temperature range."
    )
    # Tiny chunk size forces mid-sentence cuts
    chunk_size = 60
    chunks = []
    stripped = text.strip()
    for i in range(0, len(stripped), chunk_size):
        c = stripped[i:i + chunk_size].strip()
        if c:
            chunks.append(c)

    result = assign_sentences_to_chunks(text, chunks)
    _check_invariant(result, "naive-60")

    assert result["broken_count"] > 0, (
        "Expected some broken sentences for tiny naive chunks, got 0"
    )


def test_single_chunk_full_document():
    """One chunk = entire document. All sentences assigned, 0 broken."""
    text = "First sentence. Second sentence. Third sentence."
    result = assign_sentences_to_chunks(text, [text.strip()])
    _check_invariant(result, "single-chunk")
    assert result["broken_count"] == 0
    assert result["total_sentences"] == len(sentence_chunk(text))


def test_empty_chunk_list():
    """No chunks → all sentences are broken."""
    text = "First sentence. Second sentence."
    result = assign_sentences_to_chunks(text, [])
    _check_invariant(result, "empty-chunks")
    assert result["broken_count"] == result["total_sentences"]
    assert result["chunk_sentence_indices"] == []


def test_empty_document():
    """Empty document → 0 sentences, 0 broken."""
    result = assign_sentences_to_chunks("", ["some chunk"])
    _check_invariant(result, "empty-doc")
    assert result["total_sentences"] == 0
    assert result["broken_count"] == 0


def test_whitespace_document():
    """Whitespace-only document → 0 sentences, 0 broken."""
    result = assign_sentences_to_chunks("   ", ["  "])
    _check_invariant(result, "whitespace-doc")
    assert result["total_sentences"] == 0


def test_duplicate_sentences_are_unambiguous():
    """
    Duplicate sentence strings must be assigned using character offsets,
    not string matching — each occurrence is a distinct span.
    """
    text = "The cat sat. The cat sat. The dog ran."
    chunks = sentence_chunk(text)

    result = assign_sentences_to_chunks(text, chunks)
    _check_invariant(result, "duplicates")

    assert result["broken_count"] == 0, (
        f"Duplicates caused unexpected broken count: {result['broken_count']}"
    )
    # Every chunk should have exactly one sentence
    for i, idxs in enumerate(result["chunk_sentence_indices"]):
        assert len(idxs) == 1, (
            f"Chunk {i} ({chunks[i]!r}) has {len(idxs)} sentences — duplicate confusion?"
        )


def test_real_document(path="tests/sample.txt"):
    """Real document: sentence chunks → 0 broken."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"  SKIP: {path} not found")
        return

    chunks = sentence_chunk(text)
    result = assign_sentences_to_chunks(text, chunks)
    _check_invariant(result, "sample.txt sentence-aligned")

    assert result["broken_count"] == 0, (
        f"sample.txt sentence chunks broke {result['broken_count']} sentences"
    )
    print(f"  sample.txt: {result['total_sentences']} sentences, 0 broken — OK")


def test_broken_count_plus_assigned_equals_total_always(path="tests/sample.txt"):
    """
    For every chunking method, invariant must hold.
    Uses sample.txt with a naive small chunk size.
    """
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"  SKIP: {path} not found")
        return

    stripped = text.strip()
    for chunk_size in [50, 100, 200, 500]:
        chunks = []
        for i in range(0, len(stripped), chunk_size):
            c = stripped[i:i + chunk_size].strip()
            if c:
                chunks.append(c)
        result = assign_sentences_to_chunks(text, chunks)
        _check_invariant(result, f"naive-{chunk_size}")


if __name__ == "__main__":
    tests = [
        test_sentence_chunks_fully_assigned,
        test_naive_chunks_break_sentences,
        test_single_chunk_full_document,
        test_empty_chunk_list,
        test_empty_document,
        test_whitespace_document,
        test_duplicate_sentences_are_unambiguous,
        test_real_document,
        test_broken_count_plus_assigned_equals_total_always,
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
        print(f"All {len(tests)} sentence assignment tests passed.")
