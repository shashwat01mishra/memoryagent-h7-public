# Research Findings

This document catalogs empirical findings and observations gathered from baseline runs and query-type experiments.

---

## Finding 1: Query-Type Granularity Interaction
* **Definition Queries:** Highly benefit from fine-grained semantic chunking or sentence chunking. Answers are localized, and precise chunk boundaries prevent dilution of search vectors.
* **Procedure Queries:** Often benefit from larger recursive chunk sizes (with overlap) or sentence granularity. If a procedure consists of sequential steps across sentences, a larger recursive chunk captures the process, whereas sentence-level chunking may retrieve definitions instead of steps.
* **Naive Chunking Deficit:** Fixed-character slicing without respect to sentence borders consistently underperforms because fragmenting sentences limits similarity matching.

---

## Finding 2: Independence of Local and Global Heterogeneity
* **Local Heterogeneity (LH):** Measures the average transition distance between adjacent sentences. It represents the "local surprise" or thematic volatility.
* **Global Heterogeneity (GH):** Measures the average distance from the document centroid. It represents the overall thematic breadth of the document.
* **Data:**
  * CET notes have a high LH (0.5762) due to abrupt topic changes (e.g., transition from theoretical formulas to real-world glycol examples) but moderate GH (0.4285).
  * Wikipedia thermodynamics has lower LH (0.5000) due to standard encyclopedic writing style, but comparable GH (0.4131).

---

## Finding 3: Retrieval Outliers and Keyword Dilution
* **Observation:** In CET notes Query 23, naive chunking beat semantic chunking.
* **Root Cause:** Terminological false positives. Sentence chunking retrieved a general definition chunk because it shared keyword terms (e.g. "mean heat capacity") with the query. Meanwhile, the naive chunk happened to capture the actual procedural steps in a single 200-character block. 

---

## Finding 4: Declarative vs. Procedural Memory Split
* **Observation:** Semantic chunking gains map onto memory split.
  * **Declarative Memory** (definitions and comparisons) shows strong gains from semantic chunking.
  * **Procedural Memory** (procedures and concepts) does not show gains, as semantic boundaries split sequential logic across different chunks.
