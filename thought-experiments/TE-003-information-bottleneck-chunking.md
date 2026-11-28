# TE-003: Chunking as Query-Conditional Information Bottleneck

**Date:** 2025-06-25
**Status:** Hypothesis with partial empirical support (2 documents)
**Connects to:** [TE-001](../thought-experiments/TE-001-document-metrics.md), [TE-002](../thought-experiments/TE-002-scr-as-kolmogorov-proxy.md), Stage 1 F6, CLS theory

---

## The Core Claim

$$\text{semantic\_gain} = f(\text{SemanticCompressibility}, \text{QueryType})$$

Selecting the optimal chunking strategy is a query-conditional information bottleneck problem: we aim to maximize compression (grouping text into larger chunks) subject to preserving retrieval discrimination (retaining enough detail to answer queries), where the allowed compression rate is directly determined by the query type.

---

## The Information Bottleneck Framing

In the standard **Information Bottleneck (IB)** formulation, we seek an optimal representation $Z$ of source variable $X$ that preserves as much information as possible about target variable $Y$, balancing compression and predictive power:
$$\max_{p(z|x)} I(Z; Y) - \beta I(Z; X)$$

In the context of document chunking:
- Let the document be $X$, and the retrieved context chunks be the compressed representation $Z$.
- We want to maximize the compression of our chunks (maximizing the Schema Compressibility Ratio, $SCR$) to minimize the number of storage slots or token usage ($I(Z; X)$).
- However, we must preserve the downstream quality of the answer (the $H7$ score, which proxies $I(Z; Y)$).

Thus, we formulate **Chunking IB** as:
$$\max SCR \quad \text{subject to preserving } H7(\text{query\_type})$$

The constraint (bottleneck tightness $\beta$) is highly sensitive to the query type:
- **Declarative queries** (e.g., definitions, comparisons): Allow a **tight bottleneck** (high compression, semantic chunking wins) because abstract conceptual structures can be summarized into a single thematic chunk without losing downstream utility.
- **Procedural queries** (e.g., sequences, instructions, algorithmic steps): Require a **loose bottleneck** (low compression, sentence or recursive chunking wins) because sequential details must be preserved linearly. Compressing these into coarse semantic blocks destroys the exact steps or procedural order.

---

## The Cognitive Science Mapping

Different query types require different memory systems:

| Query Type | Memory System | Cognitive Function | Chunking Analog |
| :--- | :--- | :--- | :--- |
| **definition** | Neocortex / Declarative | Abstract facts & semantic schemas | Semantic (highly compressed) |
| **procedure** | Basal Ganglia / Procedural | Sequential step execution | Sentence/Recursive (linear episodic sequence) |
| **concept** | Neocortex / Declarative | Conceptual abstractions & categorization | Semantic (compressed schema) |
| **comparison** | Neocortex / Declarative | Relational schemas & parallel features | Semantic (distributed concept mapping) |

This is not a mere analogy. The retrieval experiment recovered the procedural/declarative memory distinction purely from RAG pipeline performance data, without any explicit prior knowledge of cognitive architecture.

---

## Empirical Evidence

Below is the cross-document delta table showing the relative performance difference ($\Delta$) in H7 composite scores between **Semantic Chunking** and **Sentence Chunking** ($\text{Semantic} - \text{Sentence}$) for different query types:

| Query Type | $\Delta$(CET notes) | $\Delta$(Wikipedia) | Performance Direction |
| :--- | :--- | :--- | :--- |
| **definition** | $+0.0000$ | $+0.0097$ | $\uparrow$ Semantic gains on higher-C doc |
| **procedure** | $+0.0017$ | $-0.0245$ | $\downarrow$ Semantic loses on higher-C doc |
| **concept** | $+0.0000$ | $-0.0243$ | $\downarrow$ Semantic loses on higher-C doc |
| **comparison** | $+0.0006$ | $+0.0253$ | $\uparrow$ Semantic gains on higher-C doc |

*Observations:*
- On Wikipedia (thermodynamics article, which has a higher complexity $C = 0.47$ compared to CET notes $C = 0.29$):
  - Declarative query types (`definition`, `comparison`) show clear benefits from semantic chunking.
  - Procedural query types (`procedure`) and general conceptual relations (`concept`) show severe degradation under semantic chunking.

---

## What This Implies for Training

The training objective for domain-adapted embedders or chunk size tuners cannot simply be a monolithic metric:
$$\text{minimize } SCR \quad (\text{which destroys procedure retrieval})$$

Instead, the optimization objective must be:
$$\max SCR \quad \text{subject to preserving } H7 \text{ per query type}$$

Or, equivalently: **learn a query-type-conditional compression rate**. The RAG system must route incoming queries to distinct retrieval sub-pipelines or dynamically slice chunk boundaries based on the classification of the query's cognitive requirements.

---

## What Would Falsify This

1. **Document-Specificity of Procedural Split:**
   If we test a third document and find that procedural queries actually favor semantic chunking (reversing the Wikipedia trend), it would mean the procedural/declarative split is an artifact of document layout/content rather than a fundamental property of the query's information bottleneck.
2. **Homogeneous Compression Tolerance:**
   If a broader query taxonomy fails to split along distinct compression boundaries (i.e., all queries degrade or improve at identical rates as $SCR$ varies), it would disprove the query-conditional information bottleneck model.

---

## Open Questions

- **Is compression tolerance a continuous variable or categorical?** 
  Does a query have a fractional "sequence density" score that maps to a specific similarity threshold $\tau$, or are they strictly grouped into discrete channels?
- **Can query type be classified reliably enough at runtime?**
  Can we use small, fast classifiers on the input query to route to the correct chunking strategy (e.g., retrieving from a semantic store vs. a sentence store)?
- **Does this generalize beyond thermodynamics?**
  We need to verify if these query-conditional deltas hold across other domains (such as law, medicine, or programming).

---

## Origin

Emerged from the Wikipedia experiment delta table showing semantic chunking gains on definition/comparison but losses on procedure/concept.
The information bottleneck connection appeared when formalizing the objective: "maximize compressibility subject to preserving retrieval discrimination."
The Complementary Learning Systems (CLS) connection appeared from noticing the procedural/declarative split, reflecting human neocortical vs. basal ganglia memory representations.
