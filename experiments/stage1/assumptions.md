# Stage 1 Experimental Assumptions

This file documents the explicit design assumptions underlying all Stage 1 metrics
and experimental results. Any change to these assumptions requires a new stage or
explicit annotation in the findings.

---

## 1. Sentence Definition

**Assumption:** A sentence is defined by the regex in `h7/chunkers.py`:

```python
_SENTENCE_BOUNDARY_RE = re.compile(
    r'(?<!\w\.\w.)'          # not abbreviations like U.S.A.
    r'(?<![A-Z][a-z]\.)'     # not titles like Mr. Dr.
    r'(?<=\.|\?|!)'          # must end with . ? or !
    r'\s+'                   # followed by whitespace
    r'(?=[A-Z])',            # followed by capital letter
    re.MULTILINE
)
```

This is the **single source of truth** for all of Stage 1. No other sentence
splitter is used anywhere in the metrics or test suite.

**Consequences:**
- Abbreviations (`U.S.A.`, `Mr.`, `Dr.`) do not trigger splits.
- Decimal numbers (`3.14`, `2.71`) do not trigger splits.
- A sentence must end with `.`, `?`, or `!` followed by whitespace and a capital letter.
- Fragments (text that does not match this definition) are treated as belonging to
  whatever chunk contains them.

---

## 2. Sentence as the Atomic Semantic Unit

**Assumption:** The sentence (as defined above) is the atomic unit of meaning for
Stage 1 structural metrics (coherence, resolution, SFS, SentenceBreakRate).

This means:
- A chunk's structural quality is measured by the sentences it contains, not
  by its raw character content.
- A chunk with zero valid sentences is a **fragment chunk** — it may appear in
  Resolution(all) but is excluded from Resolution(valid).

---

## 3. Sentence Assignment Rules

**Assumption:** Sentence-to-chunk assignment uses character offsets only.

Rules (in order of priority):

| Condition | Assignment |
|---|---|
| Sentence span `[s, e)` is fully within one chunk span `[c_start, c_end)` | Assigned to that chunk |
| Sentence span overlaps multiple chunks, or is not found in any chunk | **Broken** |
| Chunk contains zero valid sentences | Fragment chunk |

A sentence is **never split** across multiple chunks for analysis purposes.
A broken sentence is simply excluded from structural metrics.

**Invariant (always holds):**
```
assigned_sentences + broken_sentences == total_sentences
```

This is enforced by an assertion inside `assign_sentences_to_chunks()`.

---

## 4. Broken Sentences

**Assumption:** A broken sentence is one whose character span `[s, e)` is not
fully contained within any single chunk.

- Broken sentences are **excluded from ChunkCoherence and SFS**.
- Broken sentences are **excluded from Resolution(valid)**.
- Broken sentences are **counted in SentenceBreakRate**.
- Fragment chunks (containing only broken-sentence fragments) **appear in
  Resolution(all)** but not in Resolution(valid).

---

## 5. Singleton Chunks

**Assumption:** A chunk containing exactly one valid sentence is a **singleton
chunk**. It is:

- Included in Resolution(valid) (contributes one centroid).
- **Excluded from ChunkCoherence** (requires ≥ 2 sentences for within-chunk similarity).
- Included in SFS computation (via its centroid), but does not contribute a
  coherence score of its own.

---

## 6. Geometry Metrics

### Resolution(all)
Mean pairwise cosine distance between **all** chunk embeddings, including
fragment-only chunks. This is the raw geometric spread of the chunking scheme.

### Resolution(valid)
Mean pairwise cosine distance between centroids of **valid chunks only** (chunks
with ≥ 1 complete sentence). Fragment chunks are excluded.

### GeometryDistortion
```
GeometryDistortion = |Resolution(all) - Resolution(valid)|
```
Measures how much fragment chunks distort the apparent geometry of the chunking scheme.
High distortion means the raw resolution metric is misleading.

---

## 7. SentenceBreakRate (SBR)

```
SentenceBreakRate = broken_sentences / total_sentences
```

- Returns `np.nan` if `total_sentences == 0`.
- Measures **structural damage** caused by the chunking strategy.
- Is NOT a retrieval quality metric. High SBR does not directly mean low H7.
- Baseline expectation: SBR = 0 for sentence-aligned chunking.

---

## 8. Semantic Fisher Score (SFS)

```
SFS = Resolution(valid) / (1 - ChunkCoherence)
```

- Computed only from valid chunks (≥ 1 sentence each).
- Returns `np.nan` with explicit reason codes for degenerate cases:
  - `"insufficient_chunks"` — fewer than 2 valid chunk centroids
  - `"no_valid_chunks_for_coherence"` — no chunk has ≥ 2 sentences
- Fragment-only chunks are never mixed into coherence or resolution_valid.

---

## 9. What Stage 1 Does NOT Cover

- Ground-truth answer quality (no gold labels)
- Retrieval recall (we only measure H7, not recall@k)
- Cross-encoder reranking
- Dynamic threshold selection for semantic chunking
- Any Stage 2 architecture

---

## 10. Environment

See `experiments/stage1/environment.txt` for the exact library versions used
to produce Stage 1 results.
