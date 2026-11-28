# Stage 1 Findings - H7 Evaluation Core

## Stage Objective
The primary objective of Stage 1 was to validate the H7 hypothesis (three-way reference-free RAG quality metric using cosine similarity between query, chunks, and response) and explore how different chunking strategies (Naive, Sentence, Recursive, Semantic) perform under varying query types and document profiles.

---

## Experiments Performed
1. **Baseline H7 Validation (Run 1):** Evaluated Naive, Recursive, and Sentence chunking on the thermodynamics CET notes dataset using simulated responses.
2. **Query Type Experiment (Run 2):** Evaluated 25 queries classified by query type (Definition, Procedure, Concept, Comparison) and complexity (Single-chunk vs. Multi-chunk) on the CET notes dataset.
3. **Cross-Document Experiment (Run 3):** Evaluated 25 queries on the Wikipedia Thermodynamics article to investigate the interaction between chunking performance, query type, and document characteristics.

---

## Observations
* **Naive Chunking Inefficiency:** Naive chunking (slicing strictly at token/character counts) consistently underperformed due to mid-sentence boundary cuts that inject noise and degrade chunk vectors.
* **Granularity vs. Context:** Sentence chunking won on definition and concept queries because the answers were highly localized. Recursive chunking performed better on procedure queries because sequential steps span multiple sentences.
* **Document Characteristics:**
  * **CET Notes:** Local Heterogeneity (LH) = 0.5762, Global Heterogeneity (GH) = 0.4285, Schema Compressibility Ratio (SCR) = 0.71, Semantic Compressibility (C) = 0.29.
  * **Wikipedia Thermodynamics:** Local Heterogeneity (LH) = 0.5000, Global Heterogeneity (GH) = 0.4131, Schema Compressibility Ratio (SCR) = 0.53, Semantic Compressibility (C) = 0.47.

---

## Surprising Findings
* **Outlier (Query 23):** Naive chunking won a procedure query because it accidentally captured steps 1 and 2 in a single block. Meanwhile, sentence chunking suffered from terminological false positives, retrieving definitions mentioning the terms in the query instead of the actual steps.
* **Query-Conditional Semantic Gain:** Semantic chunking gains do not correlate with document heterogeneity alone. Rather, they follow the relationship:
  $$\text{semantic\_gain} = f(\text{SemanticCompressibility}, \text{QueryType})$$
  Semantic chunking yielded gains on definitions and comparisons (distributed/declarative memory information) but lost on procedures and concepts (localized/sequential/procedural information).

---

## Open Questions
* **Model-Dependent SCR:** Does a delta in SCR on the same document between two models measure relative domain familiarity? Could we benchmark embedding models by comparing their SCR on specialized corpora?
* **Falsifiability:** Can we identify documents with high LH and high C where naive chunking yields a higher H7 score than semantic chunking, thereby falsifying the predictive tree?

---

## Next Experiments
* **Stage 2 Memory Store:** Implement ChromaDB persistence with Ebbinghaus memory strength decay and retrieval interval bonuses.
* **Cross-Domain Threshold Calibration:** Calibrate the H7 gate threshold across different domains to see if it is domain-invariant.
