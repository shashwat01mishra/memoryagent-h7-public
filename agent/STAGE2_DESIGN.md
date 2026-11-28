# Stage 2 Design — MemoryStore

**Status:** Design complete. Implementation begins next session.
**Date:** June 2026

---

## What Stage 2 Is

Stage 1 proved H7 works as a metric. But it was stateless — every conversation started from zero. Stage 2 is what makes the agent actually remember across sessions.

The goal is not a database. The goal is a **living memory field** — one that strengthens what gets used, forgets what doesn't, and stores only what earned a place.

Done condition: close the terminal, reopen it, the agent still knows what you told it yesterday. Strength scores visibly change based on retrieval patterns.

---

## The Unit of This System

This is not AI-LABS. There are no documents here.

The unit is the **interaction** — a conversational turn. What enters memory is an exchange: something was asked, context was retrieved, a response was generated. That exchange either earns storage or it doesn't.

Any adaptive mechanism must be defined over interaction statistics, not document statistics. This matters for the adaptive gate (see Parked Items).

---

## What MemoryStore Is Responsible For

Three concerns, clearly separated:

**Memory mechanics** — store, retrieve, reinforce, forget, prune. Does not know what H7 is, what an LLM is, or how embeddings are produced. It receives a quality number and an embedding vector. Everything else is its own business.

**Quality evaluation** — how good was this interaction? Today: a chosen test value. Stage 3+: real H7(Q, C, R). The `store()` function never changes — only the source of the quality number changes. The `h7_score` parameter is the seam.

**Quality policy** — how good is good enough? Today: a fixed constant threshold. Stage 3+: adaptive percentile of the running interaction-quality distribution. Same seam pattern.

---

## Metadata Schema

Four fields stored per memory. These are genuinely independent state — everything else is derived from them.

- `h7_score` — birth quality. The decay ceiling. Fixed forever at write time.
- `reinforcement` — spacing-weighted accumulator. Grows on each retrieval by the gap since the last retrieval. Bends the forgetting curve over time.
- `last_retrieved` — ISO timestamp. The decay clock. Resets to now on every retrieval.
- `created_at` — provenance. Not used in decay math.

**`strength` is not stored.** It is a derived quantity, fully recomputable from the four fields above plus the global `lambda_base`. Storing it creates a staleness risk — the cached value drifts from reality between writes. At this scale, computing it fresh everywhere is trivially cheap. Pruning is a fetch-compute-delete loop in Python, not a database query.

---

## The Decay Model

Strength at any moment is computed on the fly:

```
strength = h7_score · exp(−λ_eff · t)

where:
    λ_eff = lambda_base / (1 + reinforcement)
    t     = days since last_retrieved
```

Three properties to hold in mind:

**h7_score is the ceiling.** High-quality memories start stronger and therefore survive longer under the same decay rate. Quality at birth buys longevity for free.

**t is measured from last_retrieved, not created_at.** Ebbinghaus measures neglect, not age. A memory reinforced yesterday is fresh even if it was first stored a year ago.

**reinforcement bends λ, not just strength.** This is the spacing effect. Each retrieval lowers the effective decay rate — flattening the forgetting curve permanently. A memory retrieved many times across long gaps approaches stability. A memory crammed in one session barely bends at all, because the spacing-weighted accumulator stays low.

---

## Choosing lambda_base

We do not pick λ directly. We reason about half-life:

```
half-life = ln(2) / lambda_base
```

`lambda_base = 0.1` means a memory with no reinforcement loses half its strength in about 7 days. That is the policy choice — not the number itself. If memories vanish too fast in practice, lengthen the half-life (smaller λ). If the store fills with stale entries, shorten it (bigger λ).

---

## The Retrieval Bonus

Retrieval does two things, not one:

**Immediate:** strength spikes upward — a brightness jump proportional to the gap since last access. Short gap → small spike. Long gap → large spike.

**Permanent:** `reinforcement += gap_in_days` — the decay rate lowers. This is the durability gain. The same gap that produces the immediate spike also permanently flattens the forgetting curve for that memory.

Both effects come from the same quantity — the retrieval gap — but they operate on different timescales.

---

## The Store Pipeline

Every `store()` call runs four steps in this order. Each step can halt early.

**1. Dedup check.** Before quality matters, does a near-identical memory already exist? If cosine similarity to any existing memory exceeds the threshold, keep the stronger one and stop. No point gating what you already hold.

**2. Quality gate.** If the h7_score falls below the threshold, reject. This is the "earned a place" filter. Today the threshold is a fixed constant. In Stage 3+ it becomes a percentile of the running quality distribution.

**3. Write.** New dot enters the field. Birth metadata: `h7_score` as given, `reinforcement = 0`, `last_retrieved = created_at = now`.

**4. Prune sweep.** After every write, sweep all memories and delete any whose current computed strength falls below the floor. This keeps the field clean without a separate scheduled job.

---

## The Turn Sequence

Retrieve and store are sequential steps in one turn. They are not a fork — you do not choose between them.

```
User message arrives
    ↓
Embed query → point q in the space
    ↓
Retrieve (ALWAYS) — flashlight: K nearest memories
    Each hit: reinforcement += gap, last_retrieved = now
    ↓
[Stage 3+: q + chunks → LLM → response R, compute real H7]
    ↓
Store (GATED) — dedup → gate → write → prune
```

Retrieval looks backward (what do I know?). Storage looks forward (is this worth keeping?). Same turn, different questions, different times.

---

## The h7_score Seam

The `store()` function takes `h7_score` as a parameter. It never computes it internally.

In Stage 2: the caller passes a chosen test value (0.82, 0.44, etc.).
In Stage 3: the caller passes `H7(Q, C, R)` — real three-way cosine, computed after the LLM produces R.

The store's code does not change between these two worlds. Only the expression that produces the number before the call changes. This is intentional. The store is an isolated organ; it should not know or care where quality comes from.

Real H7 requires R. R does not exist until Stage 3 puts an LLM in the loop. This is why the gate cannot be exercised with the true metric in Stage 2 — and why we pass chosen test values rather than proxy scores. We are testing the store's reaction to quality, which is a separable concern from computing quality.

---

## Build Order

```
1. _compute_alive    — decay formula, pure function, no dependencies
2. __init__          — ChromaDB PersistentClient + collection + lambda_base
3. store             — dedup → gate → write → prune, uses _compute_alive
4. retrieve          — query → top-K → reinforce, uses _compute_alive
5. prune / helpers   — fall out of store naturally
```

---

## Parked Items

These are designed. They are not built. Each one has a specific reason it waits.

**Adaptive percentile gate** — replace the fixed threshold with `h7 > percentile(last N interaction scores)`. Needs real H7 and accumulated interaction history. Stage 3+.

**log(1+gap) reinforcement cap** — `reinforcement += gap` is linear. One 365-day gap sets reinforcement to 365, driving λ_eff near zero from a single late retrieval. That is the one-hit-wonder-immortality failure mode. Build linear first; add the log cap only if this failure actually shows up in edge-case testing. Do not pre-engineer the fix for a problem you have not observed.

**Collapse / split** — merging or separating stored memories over time. TE-005 and TE-006 (semantic excursions, semantic action chunking) are analogies from document-chunking. Real but not drop-in — the operation here is on memories, not text spans. Stage 4.

**Consolidation pass** — episodes become schemas at high LLM temperature. Separate ChromaDB collection (neocortical layer). CLS theory. Stage 4.

**H9 query-conditioned geometry** — the query warps the metric itself (W_q), not just strength. Needs real H7 as the reward signal. After Stage 3.

**The recurring reason:** almost everything parked needs a generated response R from the LLM. R does not exist until Stage 3. The response is the thing every proxy is missing.
