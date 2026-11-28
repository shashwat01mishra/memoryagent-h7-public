# TE-004: Query-Aware Retrieval Geometry & The Semantic Fisher Score

> **Status:** Thought experiment. Do not build before MemoryAgent-H7 ships.
> **Date:** June 2026
> **Origin:** Stage 1 H7 experiments → query-type dependency observation → metric family derivation

---

## 0. Why This Document Exists

This thought experiment collects four interrelated ideas that emerged from Stage 1 of MemoryAgent-H7:

1. Retrieval quality depends on the *query type*, not just the document or model.
2. Embedding model quality has two dimensions — compression and discrimination — that must be measured together.
3. The relationship between compression and discrimination is a specific instance of rate-distortion theory.
4. Fisher's discriminant criterion can be reconstructed without labels, using chunk boundaries as pseudo-classes.

Each insight is small. Together they form the conceptual basis for a future system: **RetrievalAgent-H9**, a retrieval architecture that adapts representation geometry to query intent.

This document is not a system spec. It is a record of the reasoning chain, so the chain survives.

---

## 1. The Empirical Anomaly That Started This

H7 was designed to measure chunking quality through three-way cosine alignment between query, retrieved chunks, and response. The Stage 1 experiments produced clean numbers — but the rankings were not consistent across query types:

| Query Type   | Best Chunking Strategy        |
| ------------ | ----------------------------- |
| Definition   | Semantic                      |
| Comparison   | Semantic                      |
| Procedure    | Sentence or Recursive         |
| Concept      | Sentence (on structured docs) |

The intuition shifted from "one chunking method is best" to:

> *The best representation depends on what the query is asking for.*

This is the seed observation. Everything else follows from taking it seriously.

---

## 2. Semantic Compressibility (SCR) — and Why It's Not Enough

### The Metric

```
SCR(D, M)  =  N_semantic_chunks  /  N_sentences
```

- `D` = document
- `M` = embedding model
- `SCR ≈ 1` → sentence and semantic boundaries align
- `SCR → 0` → many sentences merge into larger coherent units

### Kolmogorov Analogy

| Concept               | Depends On         |
| --------------------- | ------------------ |
| Kolmogorov complexity | Description language `L` |
| SCR                   | Embedding model `M`      |

SCR is not a property of the document alone. It is a property of the document *under a particular model's geometry*. A domain-adapted model sees more latent structure and produces more compressed chunks. A generic model smears things together.

### The Problem with SCR Alone

Lower SCR is **not automatically better**. A bad model can collapse semantically distinct concepts:

```
cat, dog, horse, cow  →  "animals"
```

Low SCR. Terrible model. This is not abstraction — it is **information destruction**.

Newton compressed many observations into few equations. Good compression. Predicting "stuff moves somehow" is also compression. Worthless. The difference is not the compression ratio. It is whether useful distinctions survived.

> SCR measures compression. It does not measure whether compression destroyed what mattered.

---

## 3. ResolutionScore — The Second Axis

### The Metric

```
ResolutionScore(D, M)  =  (1 / N²) Σᵢⱼ (1 − cos(eᵢ, eⱼ))
```

Mean pairwise cosine distance between all chunk embeddings of a document.

- High ResolutionScore → chunks spread apart in embedding space → model preserves distinctions
- Low ResolutionScore → chunks clustered together → model has collapsed distinctions

### The Quadrant Diagram

|                          | **Low SCR**                                                    | **High SCR**                                                              |
| ------------------------ | -------------------------------------------------------------- | ------------------------------------------------------------------------- |
| **High Resolution**      | **Q-I — Good Abstraction**<br>Compressed, distinctions intact. | **Q-III — Fine-Grained Understanding**<br>Distinctions preserved, sequential. |
| **Low Resolution**       | **Q-II — Collapse**<br>Merged into noise.                      | **Q-IV — Fragmentation**<br>Split into incoherent shards.                 |

Model quality stops being abstract — it becomes a coordinate on a 2D map.

---

## 4. Query Type → Preferred Quadrant

The three-way dependency:

```
SemanticGain  =  f(SCR, QueryType, EmbeddingModel)
```

Different queries want different quadrants:

| Query Type   | Target Quadrant                        | Why                                                |
| ------------ | -------------------------------------- | -------------------------------------------------- |
| Definition   | Q-I (Low SCR, High Res)                | Compressed units, distinct terms                   |
| Comparison   | Q-I (Low SCR, High Res)                | Larger units that hold contrasts                   |
| Procedure    | Q-III (High SCR, High Res)             | Fine granularity, sequential order preserved      |
| Concept      | Intermediate                           | Depends on document structure                      |

**Why procedural queries lose on semantic chunking:** sequential meaning depends on step order. Semantic chunking merges sentences with low cosine distance — but adjacent procedural steps are not necessarily semantically similar in the model's geometry. The model wasn't trained to care about sequence. It collapses what matters.

This is the embedding model's latent space being **mismatched to the retrieval task** for certain query types.

---

## 5. Rate-Distortion — The Formal Connection

The SCR vs. ResolutionScore tradeoff is a specific instance of rate-distortion theory.

| Information Theory     | This Framework                            |
| ---------------------- | ----------------------------------------- |
| Rate                   | SCR (compression)                         |
| Distortion             | 1 − ResolutionScore (loss of distinction) |
| Rate-distortion curve  | The 2D quadrant diagram                   |
| Minimum description    | Kolmogorov complexity (the limit case)    |

What ResolutionScore adds is **the constraint side**: minimize description length *subject to preserving what matters*.

What "matters" is domain-specific:

| Domain         | Distortion Constraint              |
| -------------- | ---------------------------------- |
| Physics        | Predictive power                   |
| Memory         | Behavioral usefulness              |
| Embeddings     | Semantic discrimination            |
| Retrieval      | Coherence at the right granularity |

**Same optimization. Different loss function.** The loss function encodes the domain's values.

### What This Might Mean for Intelligence

> Intelligence is not compression. Intelligence is the ability to compress reality while preserving the distinctions that matter.

If that is true, then SCR and ResolutionScore are not arbitrary metrics. They are coordinates on a map of representation quality. The quadrant a system occupies — for a given domain — is a characterization of how intelligently it compresses that domain.

The brain may do this continuously. The hippocampus preserves episode detail (high SCR, high resolution). The neocortex builds schemas (low SCR, selective resolution). The MemoryAgent-H7 consolidation pass implements a deliberate shift along the rate-distortion curve.

---

## 6. ChunkCoherence and The Semantic Fisher Score

This is the sharpest addition to the framework. It came from observing that ResolutionScore alone measures only between-chunk spread, not within-chunk quality.

### The Fisher Analogy

Fisher's Linear Discriminant maximizes between-class separation relative to within-class spread:

```
J  =  S_b  /  S_w
```

Fisher requires class labels. ResolutionScore captures only the numerator — between-chunk spread. Two embedding models could have identical ResolutionScore but very different internal coherence per chunk.

### Example

**Model A:** chunks are tight internally, well-separated externally → good model
**Model B:** chunks are diffuse internally, well-separated externally → bad model

Same ResolutionScore. Very different retrieval performance. ResolutionScore can't tell them apart.

### ChunkCoherence

For each chunk with ≥ 2 sentences, compute mean pairwise cosine *similarity* between sentence embeddings. Average across chunks:

```
ChunkCoherence(D, M)  =  mean over chunks of [ mean pairwise cos(sentenceᵢ, sentenceⱼ) ]
```

- `ChunkCoherence → 1` → sentences within each chunk are highly similar
- `ChunkCoherence → 0` → chunks are internally noisy

### Within-Chunk Dispersion

```
WithinDispersion  =  1 − ChunkCoherence
```

### Semantic Fisher Score (SFS)

```
SFS  =  ResolutionScore  /  (ε + WithinDispersion)
```

Between-chunk spread over within-chunk spread. **This is Fisher's criterion, unsupervised, applied to embedding geometry.**

### Why It's Self-Supervised

Fisher's criterion normally needs class labels. SFS doesn't. The chunking algorithm itself produces pseudo-labels — every chunk boundary defines a pseudo-class.

```
representation → defines chunks → defines pseudo-classes → defines metric
```

This is a closed feedback loop. No human annotation required.

### Numerical Caveat (Be Honest About This)

The `ε` term handles division-by-zero but buries instability. Better practice:

- If `WithinDispersion < τ` for some threshold `τ`, flag the result as unreliable.
- Do not silently return a large number when the denominator is meaningless.

### Gaming Problem

A degenerate chunker can game SFS:

```
every sentence = one chunk
→ ChunkCoherence = 1 (each chunk has only itself)
→ WithinDispersion = 0
→ SFS = ∞
```

This is nonsense. The fix has two parts:

1. **Only compute ChunkCoherence on chunks with ≥ 2 sentences.**
2. **Penalize degenerate chunk counts.** A chunker producing N chunks on an N-sentence document is degenerate. Add a normalization term — e.g., penalize when `mean_chunk_size < 2 sentences`.

This caveat must be documented or a reviewer will point it out before they read the rest.

---

## 7. The Metric Family

The framework now includes four metrics, each measuring a distinct property:

| Property         | Metric           | Captures                                  | Lineage                  |
| ---------------- | ---------------- | ----------------------------------------- | ------------------------ |
| Compression      | SCR              | How much sentence-level structure collapses | Kolmogorov, MDL         |
| Separation       | ResolutionScore  | How spread chunks are in embedding space   | Fisher S_b               |
| Cohesion         | ChunkCoherence   | How tight each chunk is internally         | Fisher S_w (inverse)     |
| Discriminability | SFS              | Between-spread / within-spread             | Full Fisher criterion    |

This is no longer "one metric for H7." It is a **representation geometry toolkit**.

```
RepresentationQuality(D, M)  =  f( Compression, Separation, Cohesion )
```

---

## 8. Chunk Quality Decomposition

The metric family has a natural taxonomy with a causal interpretation:

```
Chunk Quality
│
├── Compression
│     └── SCR
│
├── Geometry
│     ├── Resolution(all)       ← all chunks including fragment-only
│     ├── Resolution(valid)     ← chunks with ≥1 complete sentence
│     └── GeometryDistortion = |Resolution(all) − Resolution(valid)|
│
├── Discriminability
│     └── SFS                   ← computed on valid chunks only
│
└── Structural Integrity
      └── SentenceBreakRate     ← broken sentences / total sentences
```

### Sentence Assignment Rules

When a chunker cuts through sentence boundaries:

- Sentence fully contained in one chunk → assign to that chunk
- Sentence overlapping multiple chunks → mark broken, assign nowhere, increment broken count
- Chunks with zero valid sentences → remain empty, excluded from coherence, still contribute to Resolution(all)
- Singleton chunks (one valid sentence) → excluded from coherence computation

### GeometryDistortion

```
GeometryDistortion = |Resolution(all) − Resolution(valid)|
```

Absolute value because both inflation and collapse are distortions — sign is reported separately. Inflation occurs when broken fragments are pulled apart artificially. Collapse occurs when fragments cluster near unrelated chunks.

### The Causal Chain

```
Structural damage (SentenceBreakRate)
↓
Geometric distortion (GeometryDistortion)
↓
Retrieval behavior (H7)
```

This is the causal chain, not just a taxonomy. A chunker that eliminates structural damage (sentence-aware splitting) may still have poor geometry if the embedding model is mismatched. The decomposition identifies where quality is lost, not just that it was lost. Analogous to bias-variance decomposition — each term is independently interpretable and jointly they tell the full story.

### Full Stage 1 Metrics Table

| Category        | Metric               | What It Measures                                              |
| --------------- | -------------------- | ------------------------------------------------------------- |
| Retrieval       | H7                   | Three-way cosine alignment — retrieval coherence              |
| Compression     | SCR                  | Semantic compressibility relative to embedding model          |
| Geometry        | Resolution(all)      | Between-chunk spread including fragment chunks                |
| Geometry        | Resolution(valid)    | Between-chunk spread on structurally intact chunks            |
| Geometry        | GeometryDistortion   | Geometric cost of structural damage                           |
| Discriminability| SFS                  | Fisher-criterion unsupervised — between/within ratio          |
| Structural      | SentenceBreakRate    | Fraction of sentences destroyed by chunker                    |

---

## 9. What This Recovers From Classical Theory

These metrics were not designed top-down. They emerged from chunking experiments and analogies. Yet they map cleanly onto three classical principles:

| Principle               | Field             | Recovered By           |
| ----------------------- | ----------------- | ---------------------- |
| Minimum Description Length | Information theory | SCR                    |
| Fisher Criterion        | Statistics        | SFS                    |
| Rate-Distortion         | Information theory | SCR × ResolutionScore  |

That three classical principles emerge from one retrieval framework is either a coincidence, or evidence that retrieval quality is governed by the same constraints as representation learning in general. The latter is more interesting and worth investigating.

---

## 10. RetrievalAgent-H9 — The Architecture

H9 is the system that operationalizes the query-type dependency. Three mechanisms are conceivable.

### Mechanism 1 — Multiple Projection Heads

Add query-type-specific projection matrices on top of a base embedding model:

```
e_q       =  W_q · e
sim_q(x,y) = cos(W_q · e_x, W_q · e_y)
```

The same base embedding is viewed through different lenses depending on query intent. Simplest mechanism. Easiest to train.

### Mechanism 2 — Mixture of Experts

Real queries are mixed. A soft classifier assigns weights over all heads:

```
query → classifier → {comparison: 0.6, concept: 0.4}
W      =  Σ αᵢ Wᵢ
```

Geometry becomes continuous. Most practical for real retrieval tasks.

### Mechanism 3 — Conditioning Inside the Encoder

The most ambitious:

```
e  =  E(text | query_type)
```

Feed the query type as a prefix token. The encoder learns to produce different representations of the same text depending on query intent.

> *Inference-time conditioning is philosophically more interesting than training-time conditioning. It says: the meaning of a memory depends partly on why you are recalling it. That is not a retrieval trick. That is a claim about the nature of meaning.*

### Query-Conditional H7 Weights

A simpler precursor before any of the above: make H7's weights (α, β, γ) depend on query type rather than fixing them at 1/3 each.

| Query Type  | Suggested Weighting                                |
| ----------- | -------------------------------------------------- |
| Definition  | Balanced (α = β = γ = 1/3)                         |
| Procedure   | β-heavy — did the model actually use the steps?    |
| Comparison  | γ-heavy — did the response hold the contrast?      |
| Concept     | α-heavy — did retrieval find the right material?   |

This is buildable on the existing H7 codebase without retraining anything. It is the cheapest experimental test of the query-type hypothesis.

---

## 11. Research Hypotheses

| # | Hypothesis                                                                                  |
| - | ------------------------------------------------------------------------------------------- |
| H1 | Semantic chunking is most useful when the document has latent multi-sentence semantic units. |
| H2 | The benefit of semantic chunking depends on query type.                                     |
| H3 | Procedural queries prefer finer granularity; definition and comparison queries prefer more compression. |
| H4 | Semantic compressibility is model-dependent.                                                |
| H5 | A query-aware embedding model outperforms a query-agnostic model for mixed retrieval tasks. |
| H6 | ResolutionScore is necessary alongside SCR to distinguish good compression from collapse.   |
| H7 | SFS is more predictive of retrieval quality than SCR or ResolutionScore alone.              |
| H8 | Query-conditional H7 weights outperform fixed equal weighting.                              |

---

## 12. Compact Summary

> Documents differ in semantic compressibility.
> Embedding models differ in how they reveal that compressibility.
> Queries differ in what granularity of meaning they need.
> Retrieval quality depends on all three.

The real retrieval objective is not similarity. It is:

> **Similarity at the right granularity, for the right query, under the right representation.**

---

## 13. Build Order

1. **MemoryAgent-H7 ships** (July 9, 2026 — Qwen deadline)
2. **ResolutionScore** implemented in `metrics/` alongside SCR
3. **ChunkCoherence + SFS** implemented in `metrics/` — with degenerate-chunk safeguards
4. **Query-conditional H7 weights** — cheapest experimental test, no retraining required
5. **H9 heterogeneity experiments** — SCR, ResolutionScore, SFS across models and domains
6. **H9 projection head implementation** — train on query-type labeled retrieval data
7. **RetrievalAgent-H9 paper**

---

## 14. What This Is Not

- This is **not** a system spec. Building any of this before H7 ships would be a distraction.
- This is **not** a finished theory. Several pieces (the gaming safeguards for SFS, the optimal mechanism for query conditioning, the empirical validation of the quadrant interpretations) are open.
- This is **not** "RAG is dead, here is the replacement." This is a framework for measuring and improving retrieval that happens to apply to vector-based, graph-based, or hybrid systems alike.

---

## 15. What It Is

A record of a thinking chain that started with an empirical anomaly in H7 results and ended with an unsupervised analog of Fisher's discriminant criterion, a two-dimensional model quality diagram, and a precise statement of why query type matters for retrieval geometry.

The data was a mine. These ideas were already in there, waiting to be found.

---

*Last updated: June 2026*
*Author: Shashwat
*Repository: memoryagent-h7 / thought-experiments / TE-004*
