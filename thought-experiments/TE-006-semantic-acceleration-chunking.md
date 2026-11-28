# TE-006: Semantic Action Chunking (SAC)

> **Status:** Thought experiment. Promising direction for future experimentation.
> **Date:** June 2026
> **Origin:** Threshold chunking uses only first-derivative information → acceleration as second signal → normalization pitfall identified → local baseline as the correct fix → final formulation: surprise × acceleration

---

# Semantic Action Chunking (SAC)

### A Trajectory-Based Approach to Semantic Boundary Detection

## Motivation

Traditional semantic chunking uses:

```
if distance(sentence_i, sentence_{i-1}) > threshold:
    split
```

where `d_i = 1 - cosine(e_i, e_{i-1})`.

This uses only pairwise semantic distance. Large distances alone do not necessarily indicate meaningful topic boundaries:

- documents may drift gradually,
- educational texts may contain temporary semantic excursions,
- local fluctuations may produce false boundaries.

The goal is therefore not to detect large distances, but to detect:

> **Locally surprising semantic events.**

---

## Semantic Trajectory View

A document can be viewed as a trajectory through embedding space:

```
sentence₁ → sentence₂ → sentence₃ → ...
```

Chunk boundaries become analogous to significant events along this trajectory.

---

## Definitions

### Semantic Distance (first derivative)

```
d_i = 1 - cosine(e_i, e_{i-1})
```

Measures instantaneous semantic displacement.

### Semantic Acceleration (second derivative)

```
a_i = d_i - d_{i-1}
```

Measures change in the rate of semantic displacement. Large positive values correspond to semantic cliffs.

---

## Why Acceleration Alone Fails

```
Distances:  0.01  0.11  0.20
```

Acceleration is positive throughout. But the document is simply drifting smoothly — splitting here destroys context. Acceleration without a magnitude anchor produces false positives on gradual drift.

## Why Raw Distance Alone Fails

```
Distances:  0.01  0.02  0.40
```

The final jump may lie below threshold even though it is semantically surprising relative to the preceding context. Distance without context misses locally significant transitions.

---

## Local Baseline

Define the local mean and standard deviation over a window of k preceding distances:

```
μ_i = mean(d_{i-k}, ..., d_{i-1})
σ_i = std(d_{i-k}, ..., d_{i-1})
```

These represent the normal semantic behavior of the local region.

---

## Semantic Surprise

Mean-only version:

```
s_i = ReLU(d_i - μ_i)
```

Z-score version (preferred):

```
s_i = ReLU((d_i - μ_i) / (σ_i + ε))
```

`max(d_i - μ_i, 0)` — ReLU encodes the same directional assumption for surprise: only distances above the local baseline count as surprising. A distance below baseline means the document is more coherent than usual — that contributes zero action, not negative action.

**Why z-score is stronger:** a document with high local variance needs a bigger jump to be surprising. A document with low local variance gets flagged on smaller jumps. The signal adapts to the document's natural scale rather than imposing a fixed expectation.

---

## Semantic Action

```
Action(i) = s_i × ReLU(a_i)
```

A boundary occurs only when:

1. the semantic jump is unusually large relative to recent history (surprise), AND
2. the rate of semantic change is increasing (acceleration).

Both conditions must hold simultaneously. Surprise alone fires on isolated outliers. Acceleration alone fires on gradual drift. Together they require a locally surprising *and* speeding-up transition.

---

## Normalization

```
Action_norm(i) = Action(i) / (max_j(Action(j)) + ε)
```

**Why normalization is now safe:** unlike normalizing raw distances, we are normalizing surprise-weighted action. A smooth document has uniformly low surprise values — so even after normalization, all values are low in absolute terms before the division. The pitfall (amplifying noise in smooth documents) is avoided because the numerator is already suppressed.

**Safeguard:** if `max(Action) < τ_min`, return "no significant boundaries found" rather than splitting on noise. Do not split a smooth document just because normalization forced something to 1.0.

---

## Splitting Rule

```
if Action_norm(i) > τ:
    split
```

where `τ ∈ [0, 1]` is a document-relative threshold. A fixed τ = 0.3 means "split only at the top 30% of surprise-weighted action values, and only if any value is above the minimum floor."

---

## Structural Interpretation

**Low Action** → the document follows its existing semantic trajectory → no split.

**High Action** → the document experiences a locally surprising semantic event → potential chunk boundary.

---

## Acceleration Variance as Document Descriptor

| Local Heterogeneity | Acceleration Variance | Interpretation |
|--------------------|-----------------------|----------------|
| Low | Low | Smooth document — SAC and threshold agree, few or no splits |
| High | Low | Uniformly rough — neither method finds clean boundaries |
| High | High | Contains semantic cliffs — SAC wins over threshold |
| Low | High | Mostly smooth with isolated transitions — SAC detects them, threshold misses |

High acceleration variance → document has meaningful transition points → good SAC candidate.

---

## Connection to Image Edge Detection

Image processing detects edges using changes in intensity — second derivative methods (Laplacian, Canny) fire on rapid changes in gradient, not just large intensity values. Semantic Action Chunking detects edges in semantic trajectories by the same logic: surprise × acceleration, not distance alone.

---

## Connection to Maupertuis' Principle

The algorithm minimizes unnecessary splits by requiring semantic action to be sufficiently high before committing to a new chunk.

- Low action → path of least resistance → no split
- High action → significant semantic event → split

The document is treated as a trajectory on a semantic manifold. Chunk boundaries correspond to dynamically important events rather than large pairwise distances alone.

---

## Hypothesis

> Semantic chunk boundaries correspond to locally surprising increases in semantic distance — measured relative to recent trajectory history — rather than large pairwise distances alone.

This is an open empirical question.

---

## What to Measure in Experiments

1. Does SAC produce higher H7 scores than threshold-only chunking on high-LH, high-acceleration-variance documents?
2. Does SAC over-split on procedural documents (step transitions produce real acceleration — known risk)?
3. Does the z-score surprise formulation outperform the mean-only version on documents with variable local variance?
4. Does the `max(Action) < τ_min` safeguard successfully suppress splits on uniformly smooth documents?

---

*Last updated: June 2026*
*Author: Shashwat*
*Repository: memoryagent-h7 / thought-experiments / TE-006*
