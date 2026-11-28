# Future Work and Research Directions

This document outlines planned future research directions and conceptual designs discussed during initial prototyping.

---

## 1. SCR for Domain Adaptation
* **Concept:** Use the Schema Compressibility Ratio (SCR) to benchmark embedding models.
* **Details:** Since SCR is model-dependent, measuring SCR of a specific document across different models can serve as a proxy for how well each model understands that domain. Higher SCR indicates the model maps the text onto a cohesive, structured latent manifold.

---

## 2. Episodic vs. Semantic Memory
* **Concept:** Design a dual-layer memory system mapping onto cognitive architectures.
* **Details:**
  * **Episodic Layer:** Stores individual raw conversation experiences and retrieved chunks.
  * **Semantic Layer:** Stores consolidated, abstracted schemas.
  * **Retrieval Flow:** Execute coarse-to-fine retrieval, searching the semantic layer first for broad alignment, and fetching episodic details on demand.

---

## 3. Consolidation Pipeline (REM Sleep Analog)
* **Concept:** Build a periodic, offline consolidation process to transition episodes to schemas.
* **Details:**
  * Cluster high-strength episodes by semantic similarity.
  * Prompt the LLM at an elevated temperature to summarize the clusters into unified schemas.
  * Store generated schemas in the neocortical collection.

---

## 4. Salience Mechanisms and Ebbinghaus Decay
* **Concept:** Implement time-varying salience to simulate biological forgetting.
* **Details:**
  * **H7 Gate:** Primary write filter—only store if write H7 score exceeds a calibrated threshold.
  * **Ebbinghaus Decay:** Decay strength over time:
    $$\text{strength}(t) = \text{initial\_h7} \cdot e^{-\lambda t}$$
  * **Retrieval Interval Bonus:** Long gap since last retrieval increases strength bonus upon access, reinforcing important but sparse memories (spaced repetition).

---

## 5. Memory Compression
* **Concept:** Formulate memory storage under the Information Bottleneck principle.
* **Details:** Minimize the description length of stored chunks (maximizing compression to save token slots) while maximizing retrieval discrimination and semantic relevance.
