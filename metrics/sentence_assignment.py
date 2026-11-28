"""
metrics/sentence_assignment.py
-------------------------------
Assign sentences to chunks using character spans — the only unambiguous method.

Rules
-----
- A sentence is "fully contained" in a chunk if its character span [sent_start, sent_end)
  lies entirely within the chunk's character span [chunk_start, chunk_end).
- A sentence that is not fully contained in any single chunk is "broken".
- Broken sentences are excluded from ChunkCoherence and SFS, but counted in SentenceBreakRate.
- Assignment is performed using character offsets only — never naive string matching
  (which would misassign duplicate sentences).

Public API
----------
assign_sentences_to_chunks(doc_text, chunk_texts)
    -> dict with keys:
        chunk_sentence_indices : list[list[int]]  — per-chunk lists of sentence indices
        broken_indices         : list[int]         — sentence indices that are broken
        broken_count           : int
        total_sentences        : int

Invariant (must always hold):
    sum(len(s) for s in chunk_sentence_indices) + broken_count == total_sentences
"""

from __future__ import annotations

from h7.chunkers import sentence_spans as _sentence_spans


def _find_chunk_spans(doc_text: str, chunk_texts: list[str]) -> list[tuple[int, int] | None]:
    """
    Locate each chunk inside doc_text using a sequential forward search.

    Sequential search avoids mismatches when the same substring appears
    multiple times in the document — chunks are consumed left-to-right.

    Returns a list of (start, end) offsets, or None for chunks not found.
    """
    spans: list[tuple[int, int] | None] = []
    search_from = 0
    for chunk in chunk_texts:
        if not chunk:
            spans.append(None)
            continue
        idx = doc_text.find(chunk, search_from)
        if idx == -1:
            spans.append(None)
        else:
            end = idx + len(chunk)
            spans.append((idx, end))
            search_from = end  # advance past this chunk so next search finds the NEXT occurrence
    return spans


def assign_sentences_to_chunks(
    doc_text: str,
    chunk_texts: list[str],
) -> dict:
    """
    Assign each sentence in doc_text to at most one chunk.

    Parameters
    ----------
    doc_text : str
        The original full document text.
    chunk_texts : list[str]
        The chunk strings (as returned by any chunker).

    Returns
    -------
    dict:
        chunk_sentence_indices : list[list[int]]
            For each chunk, the list of sentence indices (into sentence_spans(doc_text))
            that are fully contained within that chunk.
        broken_indices : list[int]
            Sentence indices that are not fully contained in any single chunk.
        broken_count : int
        total_sentences : int

    Invariant
    ---------
    sum(len(s) for s in chunk_sentence_indices) + broken_count == total_sentences
    """
    sent_spans = _sentence_spans(doc_text)
    total_sentences = len(sent_spans)

    chunk_sentence_indices: list[list[int]] = [[] for _ in chunk_texts]
    assigned: set[int] = set()

    if chunk_texts:
        chunk_spans = _find_chunk_spans(doc_text, chunk_texts)

        for sent_idx, (sent_start, sent_end) in enumerate(sent_spans):
            for chunk_idx, chunk_span in enumerate(chunk_spans):
                if chunk_span is None:
                    continue
                chunk_start, chunk_end = chunk_span
                # Sentence is fully contained if its entire span lies within the chunk span
                if chunk_start <= sent_start and sent_end <= chunk_end:
                    chunk_sentence_indices[chunk_idx].append(sent_idx)
                    assigned.add(sent_idx)
                    break  # assign to first (leftmost) containing chunk only

    broken_indices = [i for i in range(total_sentences) if i not in assigned]
    broken_count = len(broken_indices)

    # Enforce invariant explicitly
    assert sum(len(s) for s in chunk_sentence_indices) + broken_count == total_sentences, (
        "BUG: sentence assignment invariant violated — "
        f"assigned + broken ({sum(len(s) for s in chunk_sentence_indices)} + {broken_count}) "
        f"!= total_sentences ({total_sentences})"
    )

    return {
        "chunk_sentence_indices": chunk_sentence_indices,
        "broken_indices": broken_indices,
        "broken_count": broken_count,
        "total_sentences": total_sentences,
    }
