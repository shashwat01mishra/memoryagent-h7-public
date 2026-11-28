"""
metrics/sentence_break_rate.py
-------------------------------
SentenceBreakRate — structural integrity metric for Stage 1.

Definition
----------
SentenceBreakRate = broken_sentences / total_sentences

A broken sentence is one whose character span is not fully contained
within any single chunk (i.e., a chunker cut through it).

High SBR means the chunker is structurally damaging — it frequently
splits sentences across chunk boundaries. This is distinct from
retrieval quality (H7) and does not measure whether answers are found.

Public API
----------
sentence_break_rate(broken_count: int, total_sentences: int) -> float
    Returns np.nan if total_sentences == 0.
"""

from __future__ import annotations

import numpy as np


def sentence_break_rate(broken_count: int, total_sentences: int) -> float:
    """
    Compute SentenceBreakRate = broken_count / total_sentences.

    Parameters
    ----------
    broken_count : int
        Number of sentences not fully contained in any single chunk.
    total_sentences : int
        Total number of sentences in the document.

    Returns
    -------
    float in [0, 1], or np.nan if total_sentences == 0.
    """
    if total_sentences == 0:
        return np.nan

    return float(broken_count / total_sentences)
