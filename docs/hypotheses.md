# Research Hypotheses

This document records the core hypotheses established during Stage 1 evaluation and related thought experiments.

---

## Hypothesis 1: Sentence ≈ Semantic on Homogeneous Documents
* **Statement:** On highly homogeneous documents (low Local Heterogeneity), semantic chunking behaves almost identically to sentence chunking.
* **Mechanism:** When consecutive sentence embedding distances do not cross the segmentation threshold $\tau$ (typically 0.5 or 0.7), the semantic boundary splitter does not insert any chunk division, leading to $N_{\text{semantic\_chunks}} \approx N_{\text{sentences}}$.
* **Validation status:** Partially observed in thermodynamics datasets where semantic chunking behaves similarly to sentence chunking at high similarity thresholds.

---

## Hypothesis 2: Semantic Compressibility Predicts Semantic Gains
* **Statement:** The Schema Compressibility Ratio ($SCR = 1 - C$) predicts the level of performance gains that semantic chunking will yield over naive and recursive chunking.
* **Mechanism:**
  * When $SCR \to 1$ ($C \to 0$), the document's local meaning flows smoothly, meaning fixed-size naive chunking has a lower risk of cutting across high-surprise boundaries.
  * When $SCR \to 0$ ($C \to 1$), the text is highly fragmented. Fixed-size chunking will frequently cut mid-transition, blending unrelated topics or splitting unified concepts. Semantic chunking is required to dynamically adapt boundaries and preserve retrieval quality.
* **Wild Implication:** $SCR$ acts as a proxy for the embedding model's domain understanding. If a model lacks domain understanding, it embeds conceptually related adjacent sentences into disparate regions, resulting in an artificially low $SCR$.

---

## Hypothesis 3: Query Type Interacts with Chunking Strategy
* **Statement:** Semantic chunking gains are query-conditional.
  $$\text{semantic\_gain} = f(\text{SemanticCompressibility}, \text{QueryType})$$
* **Mechanism:**
  * **Declarative/Localized Queries** (e.g., definitions, comparisons of distributed concepts) benefit from the dynamic, precise grouping of semantic chunking.
  * **Procedural/Sequential Queries** (e.g., multi-step instructions) require sequential context spans and are better served by sentence or recursive chunking which preserves sequential flow.
* **Split:** This alignment map corresponds to declarative vs. procedural memory systems.
