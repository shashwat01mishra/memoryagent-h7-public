# Stage 1 Summary - H7 Evaluation Core

## 1. Objectives
* **H7 Validation:** Validate the geometry-based, reference-free RAG quality metric ($H7 = \alpha \cos(Q, C) + \beta \cos(C, R) + \gamma \cos(Q, R)$).
* **Predictive Framework:** Assess if document profiling metrics can forecast the optimal chunking strategy without running full retrieval benchmarks.

---

## 2. Datasets
* **CET Notes (`tests/sample.txt`):** Structured thermodynamics notes covering concepts, definitions, procedures, and industrial calculations.
* **Wikipedia Thermodynamics (`tests/wiki_thermo.txt`):** A standard encyclopedic article with high density and academic phrasing.

---

## 3. Metrics
* **RAG Quality (H7):**
  * $\cos(Q, C)$ - Retrieval relevance.
  * $\cos(C, R)$ - LLM utilization of retrieved chunks.
  * $\cos(Q, R)$ - Response relevance to query.
  * $H7$ - Composite metric.
* **Document Profiling:**
  * **Local Heterogeneity (LH):** Consecutive sentence transition distance.
  * **Global Heterogeneity (GH):** Centroid-based thematic variance.
  * **Semantic Compressibility (C):** Ratio of semantic chunks to sentences at threshold $\tau$.
  * **Schema Compressibility Ratio (SCR):** $1 - C$.

---

## 4. Experiments
* **Run 1 (Baseline):** Tested Naive, Recursive, and Sentence chunking on CET notes.
* **Run 2 (Query Taxonomy):** Evaluated 25 queries classified by Type (Definition, Procedure, Concept, Comparison) and Complexity (Single, Multi) on CET notes.
* **Run 3 (Cross-Document):** Ran 25 queries on Wikipedia Thermodynamics to validate predictions.

---

## 5. Results

### Baseline Chunking (CET notes)
| Method    | Q↔C    | C↔R    | Q↔R   | H7     |
|-----------|--------|--------|-------|--------|
| Naive     | 0.7725 | 0.8056 | 0.869 | 0.8157 |
| Recursive | 0.7990 | 0.8029 | 0.869 | 0.8236 |
| Sentence  | 0.8318 | 0.8260 | 0.869 | 0.8422 |

### Query Type and Complexity Winners (CET Notes)
* **Definition / Concept:** Sentence chunking wins.
* **Procedure:** Recursive chunking wins.
* **Comparison / Multi-chunk:** Semantic chunking wins.

---

## 6. Current Conclusions
1. Naive chunking consistently degrades retrieval quality.
2. The optimal chunking strategy is query-conditional rather than purely document-conditional.
3. Semantic chunking gains are modeled by:
   $$\text{semantic\_gain} = f(\text{SemanticCompressibility}, \text{QueryType})$$
4. SCR is a promising candidate for benchmarking model domain familiarity.
