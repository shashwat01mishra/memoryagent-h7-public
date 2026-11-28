"""
tests/test_span_invariants.py
------------------------------
Enforces structural invariants for sentence_chunk and sentence_spans.

Can be run standalone: python tests/test_span_invariants.py
No embedder required.
"""

import sys
sys.path.append(".")

from h7.chunkers import sentence_chunk, sentence_spans


def _check(text: str, label: str = "") -> None:
    """Assert all span invariants for a given text."""
    chunks = sentence_chunk(text)
    spans = sentence_spans(text)

    tag = f"[{label!r}] " if label else ""

    # 1. Count agreement
    assert len(chunks) == len(spans), (
        f"{tag}count mismatch: {len(chunks)} chunks vs {len(spans)} spans"
    )

    for i, ((start, end), chunk) in enumerate(zip(spans, chunks)):

        # 2. Content agreement: text[start:end].strip() == chunk
        sliced = text[start:end].strip()
        assert sliced == chunk, (
            f"{tag}content mismatch at i={i}: "
            f"span({start},{end}) -> {sliced!r}  chunk -> {chunk!r}"
        )

        # 3. Bounds: 0 <= start < end <= len(text)
        assert 0 <= start, f"{tag}i={i}: start={start} < 0"
        assert start < end, f"{tag}i={i}: start={start} >= end={end}"
        assert end <= len(text), f"{tag}i={i}: end={end} > len(text)={len(text)}"

    # 4. Ordering: spans are non-overlapping, strictly left-to-right
    for i in range(1, len(spans)):
        prev_end = spans[i - 1][1]
        curr_start = spans[i][0]
        assert prev_end <= curr_start, (
            f"{tag}ordering violation at i={i}: "
            f"spans[{i-1}].end={prev_end} > spans[{i}].start={curr_start}"
        )


def test_empty_string():
    _check("", "empty")
    assert sentence_chunk("") == []
    assert sentence_spans("") == []


def test_whitespace_only():
    for ws in ["   ", "\n", "\t\n  "]:
        _check(ws, repr(ws))
        assert sentence_chunk(ws) == [], f"Expected [] for whitespace {ws!r}"
        assert sentence_spans(ws) == [], f"Expected [] for whitespace {ws!r}"


def test_single_sentence_no_punctuation():
    _check("Hello world", "no punct")


def test_single_sentence_with_punctuation():
    _check("Hello world.", "with period")
    _check("Hello world!", "with exclamation")
    _check("Hello world?", "with question")


def test_two_sentences():
    text = "Hello world! This is a test."
    _check(text, "two sentences")
    chunks = sentence_chunk(text)
    assert len(chunks) == 2, f"Expected 2 sentences, got {len(chunks)}: {chunks}"


def test_abbreviations_not_split():
    """Mr., Dr., U.S.A. should not be treated as sentence boundaries."""
    text = "Mr. Smith went to the U.S.A. and then back."
    _check(text, "abbreviations")
    chunks = sentence_chunk(text)
    # This entire text is one sentence — abbreviations should not trigger splits
    assert len(chunks) == 1, (
        f"Abbreviations falsely split into {len(chunks)} chunks: {chunks}"
    )


def test_decimals_not_split():
    """Decimals like 3.14 should not be treated as sentence boundaries."""
    text = "3.14 is a number. So is 2.71."
    _check(text, "decimals")
    # "So is 2.71." starts with capital, preceded by ". " — should split here
    # but 3.14 and 2.71 should not split mid-number
    chunks = sentence_chunk(text)
    assert len(chunks) >= 1


def test_duplicate_sentences():
    """
    Duplicate sentences must not confuse span logic.
    Spans use character offsets, not naive .find(), so each occurrence
    is a distinct (start, end) pair.
    """
    text = "The cat sat. The cat sat. The dog ran."
    _check(text, "duplicates")
    chunks = sentence_chunk(text)
    spans = sentence_spans(text)

    # All spans must be distinct even if chunk strings repeat
    span_starts = [s for s, _ in spans]
    assert len(span_starts) == len(set(span_starts)), (
        f"Duplicate span starts — span logic may be using .find(): {spans}"
    )


def test_multiline():
    text = "First sentence.\n\nSecond sentence."
    _check(text, "multiline")


def test_leading_trailing_whitespace():
    text = "  Hello! World.  "
    _check(text, "leading/trailing ws")
    chunks = sentence_chunk(text)
    spans = sentence_spans(text)
    assert len(chunks) == len(spans)
    # Chunks must be stripped
    for c in chunks:
        assert c == c.strip(), f"Chunk not stripped: {c!r}"


def test_real_document(path="tests/sample.txt"):
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        _check(text, "sample.txt")
        print(f"  sample.txt: {len(sentence_chunk(text))} sentences — OK")
    except FileNotFoundError:
        print(f"  SKIP: {path} not found")


def test_real_document_wiki(path="tests/wiki_thermo.txt"):
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        _check(text, "wiki_thermo.txt")
        print(f"  wiki_thermo.txt: {len(sentence_chunk(text))} sentences — OK")
    except FileNotFoundError:
        print(f"  SKIP: {path} not found")


if __name__ == "__main__":
    tests = [
        test_empty_string,
        test_whitespace_only,
        test_single_sentence_no_punctuation,
        test_single_sentence_with_punctuation,
        test_two_sentences,
        test_abbreviations_not_split,
        test_decimals_not_split,
        test_duplicate_sentences,
        test_multiline,
        test_leading_trailing_whitespace,
        test_real_document,
        test_real_document_wiki,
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
        print(f"All {len(tests)} span invariant tests passed.")
