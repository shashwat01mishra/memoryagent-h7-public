# TE-002: SCR as Domain-Relative Kolmogorov Complexity

**Date:** 2025-06-25
**Status:** Hypothesis — experiment designed, pending execution after July 9
**Connects to:** [TE-001](../thought-experiments/TE-001-document-metrics.md), H7 hypothesis, embedding models

---

## The Core Claim

The Schema Compressibility Ratio ($SCR(D, M)$) for a document $D$ under an embedding model $M$ operationalizes **Kolmogorov complexity**, where the embedding model $M$ acts as the description language (or interpreter) $L$.

Just as Kolmogorov complexity $K_L(x)$ measures the length of the shortest program that outputs string $x$ in description language $L$, $SCR(D, M)$ measures the empirical extent to which the document $D$ can be compressed (grouped into cohesive semantic chunks) within the semantic space of model $M$.

---

## Formal Analogy

In classical information theory, the Kolmogorov complexity of a string $x$ with respect to a description language $L$ is denoted:
$$K_L(x)$$
Because $K_L(x)$ is dependent on the choices of $L$, a language optimized for a specific domain will yield a shorter description (lower complexity) for strings in that domain.

Similarly, we define the representation complexity of a document $D$ under an embedding model $M$ as:
$$C(D, M) = \frac{N_{\text{chunks}}}{N_{\text{sentences}}}$$
The Schema Compressibility Ratio is then:
$$SCR(D, M) = 1 - C(D, M)$$
Complexity and compressibility are entirely relative to the representational language (the embedding model $M$). A model with a highly structured, domain-appropriate latent space will map the text more resolvedly, whereas a mismatched model will fail to recognize the domain's boundaries and either clump unrelated concepts or fragment unified ideas.

---

## The Experiment

**Setup:**
- Fix the document $D$ (holding text structure and content constant).
- Vary the embedding model $M$.
- Compute the resulting $SCR(D, M)$ using a standardized semantic chunking threshold (e.g., $\tau = 0.5$).

**Prediction:**
The Schema Compressibility Ratio ($SCR$) is **minimized** when the model's training domain matches the document's domain.
*Rationale:* A model that understands the domain well possesses a high-resolution representation of the domain's semantics. It differentiates fine-grained conceptual shifts that a generic model would miss, thereby preventing adjacent sentences from being collapsed together under generic similarity. Thus, a domain-adapted model will produce a higher number of distinct semantic chunks (maximizing $C$, minimizing $SCR = 1 - C$). Conversely, a generic model will collapse specialized concepts into the same general region (maximizing $SCR$, minimizing $C$).

---

## Models to Test

We will evaluate this hypothesis across the following models:
- **General/Generic Models:**
  - `all-MiniLM-L6-v2` (MiniLM)
  - `bge-base-en-v1.5` (BGE-base)
  - `e5-large-v2` (E5-large)
- **Domain-Specific Models:**
  - `SciBERT` (scientific literature)
  - `BioBERT` (biomedical domain)

**Evaluation Documents:**
1. **CET notes** (scientific/technical notes)
2. **Wikipedia thermodynamics** (general-to-scientific physics)
3. **Biology document** (specialized biomedical text to test BioBERT's domain specificity)

---

## The Implication

If this holds, $SCR$ can serve as a **zero-shot embedding model selection criterion** for RAG pipelines.
- To select the best embedding model for a new document corpus, we do not need to run expensive retrieval experiments, generate synthetic queries, or gather human relevance labels.
- We simply compute the average $SCR$ of the corpus across candidates: the model that minimizes $SCR$ (maximizing semantic resolution) is selected.

---

## The Wilder Implication

$SCR$ can be used as an **unsupervised training signal for domain adaptation** (fine-tuning embedding models).
- During contrastive learning or unsupervised domain adaptation (e.g., TSDAE or SimCSE), we can use $SCR$ on target domain documents as an optimization metric.
- We fine-tune the model on domain text until the $SCR$ on a validation set drops to a minimum (maximizing resolution) and stop training when the $SCR$ curve plateaus.

---

## Planned Experiment

Timeline: after July 9 hackathon deadline

Models to test:
- MiniLM (baseline, general purpose)
- BGE-base (stronger general model)
- E5-large (instruction-following embedder)
- SciBERT (trained on scientific text)
- BioBERT (trained on biology — domain mismatch control)

Documents:
- CET thermodynamics notes (domain match for SciBERT)
- Wikipedia thermodynamics (domain match for SciBERT)
- Biology document (domain match for BioBERT)
- Legal document (domain mismatch for all science models — control)

Measurement per (document, model) pair:
- SCR at threshold 0.5 and 0.7
- H7 scores on 25 queries (same query bank, reused)
- Local and global heterogeneity

Expected result:
```
SCR(thermo_doc, SciBERT) < SCR(thermo_doc, MiniLM)
SCR(bio_doc, BioBERT)   < SCR(bio_doc, MiniLM)
SCR(thermo_doc, BioBERT) ≈ SCR(thermo_doc, MiniLM)  ← domain mismatch, no gain
```

If confirmed: SCR becomes a zero-shot embedding model selection criterion.
No labels. No retrieval experiments. Compute SCR, pick lowest.

---

## What Would Falsify This

If **SciBERT** does *not* produce a lower $SCR$ than **MiniLM** on the CET notes or Wikipedia thermodynamics documents.
- If $SCR$ remains identical or higher under SciBERT, it would mean $SCR$ is driven primarily by document structure (punctuation, sentence length, syntax) rather than the model's semantic understanding.

---

## Origin

Emerged from connecting SCR to Kolmogorov complexity's language-dependence while comparing embedding models for the MemoryAgent-H7 heterogeneity experiment.
