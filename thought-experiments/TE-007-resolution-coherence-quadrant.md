# TE-007: Resolution × Coherence Quadrant — Representation Geometry Map

> **Status:** Reference diagram. Companion to TE-004 (Semantic Fisher Score).
> **Date:** June 2026
> **Origin:** Observation that ResolutionScore alone (Fisher S_b) is insufficient without a within-chunk tightness axis (Fisher S_w) → two-dimensional model quality map

---

## The Two Axes

| Axis | Metric | What It Measures |
|------|--------|-----------------|
| X | ChunkCoherence | Within-cluster tightness — are sentences inside each chunk semantically similar? |
| Y | ResolutionScore | Between-cluster spread — are chunks far apart in embedding space? |

Neither axis alone is sufficient. Both together form a complete picture of representation quality.

---

## The Quadrant Diagram

![Resolution vs ChunkCoherence quadrant](resolution-coherence-quadrant.svg)

---

## Quadrant Interpretations

### Q-I — High Resolution, High Coherence
**Good abstraction.**

Chunks are well separated in embedding space *and* internally tight. The model found the right boundaries. Each chunk is a coherent semantic unit, and distinct chunks are genuinely distinct.

- SFS is high (large numerator, small denominator)
- This is what a domain-adapted model on a well-matched query type looks like
- Definition and comparison queries on structured documents land here

### Q-II — High Resolution, Low Coherence
**Good separation, bad organisation.**

Chunks are spread apart — the model sees *some* structure — but each chunk contains sentences that don't belong together. The boundary was drawn in the wrong place.

- High between-chunk spread masks poor within-chunk quality
- ResolutionScore alone would incorrectly rate this model as good
- SFS catches it: low ChunkCoherence inflates the denominator, suppressing the score
- Symptom: retrieval returns a chunk where half the content is irrelevant to the query

### Q-III — Low Resolution, High Coherence
**Tight groups, no topic separation.**

Each chunk is internally coherent — the model understands individual units — but all chunks are clustered near each other in embedding space. The model cannot distinguish between topics.

- The model understands chunks but not distinctions between them
- Retrieval degrades because similarity search cannot discriminate
- Common with generic embedding models on domain-specific text
- SCR may be low (aggressive merging) but for the wrong reason

### Q-IV — Low Resolution, Low Coherence
**Pure chaos.**

No separation, no coherence. The embedding model has failed to find any meaningful structure. Chunks are scattered randomly and internally incoherent.

- Both Fisher S_b and S_w are bad
- SFS is undefined or near zero
- Typical of a severely mismatched embedding model

---

## Connection to Semantic Fisher Score (SFS)

```
SFS = ResolutionScore / (ε + WithinDispersion)
    where WithinDispersion = 1 − ChunkCoherence
```

| Quadrant | ResolutionScore | ChunkCoherence | WithinDispersion | SFS |
|----------|----------------|---------------|-----------------|-----|
| Q-I      | High           | High          | Low             | High ✓ |
| Q-II     | High           | Low           | High            | Low (correctly penalised) |
| Q-III    | Low            | High          | Low             | Low (correctly penalised) |
| Q-IV     | Low            | Low           | High            | Near zero |

SFS only rewards Q-I. The other three quadrants are penalised for different reasons, which is the correct behaviour.

---

## Query Type → Target Quadrant

Different query types need different quadrants:

| Query Type | Target Quadrant | Reason |
|------------|----------------|--------|
| Definition | Q-I | Compressed units, distinctions preserved |
| Comparison | Q-I | Semantic units that hold contrast intact |
| Procedure  | Q-I or Q-III | Fine granularity; sequential order matters more than compression |
| Concept    | Q-I | Depends on document structure |

Procedure queries are the exception: Q-III (tight groups not well separated) may still support retrieval if the query is precise enough to land in the right cluster. Q-I remains ideal.

---

## What Causes Each Quadrant

| Quadrant | Likely Cause |
|----------|-------------|
| Q-I | Domain-adapted model + correct chunking strategy for query type |
| Q-II | Chunker drew boundaries in wrong places (merged unrelated sentences) |
| Q-III | Generic model collapsing domain-specific distinctions |
| Q-IV | Severely mismatched model or degenerate chunker |

---

## Implementation Note

ChunkCoherence requires sentence-level embeddings *within* each chunk — not just chunk-level embeddings. Chunks with fewer than 2 sentences must be excluded from the ChunkCoherence computation (degenerate case: one sentence has no within-chunk pairs, coherence is undefined).

See `metrics/resolution.py` for implementation.

---

*Last updated: June 2026*
*Author: Shashwat*
*Repository: memoryagent-h7 / thought-experiments / TE-007*
