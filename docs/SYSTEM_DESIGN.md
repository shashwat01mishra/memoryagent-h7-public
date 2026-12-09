# MemoryAgent-H7 System Design

## Why This Exists

Every time I had a good conversation — with a person, with an LLM, anywhere — the insight would disappear. Not because I forgot all of it but because the texture of how it happened dissolved. The specific chain that led from chunking algorithms to free will to Ebbinghaus, that chain doesn't survive. You're left with fragments.

I wanted something that could hold the chain. Not just store facts but remember the shape of the thinking. The current RAG systems I was building for AI-LABS felt static — you index documents once, you retrieve chunks, you get answers. But real memory isn't static. It consolidates. It forgets intelligently. It gets stronger when something keeps coming back.

I also kept noticing that LLMs optimise for looking good to a stranger reading one exchange. They don't build a model of you over time. They can't tell you "you've said a version of this three times now, here's where it's actually pointing." I wanted something stern and flexible at the same time. Ambitious and grounded. Something that pushes back because it knows you well enough to know when pushing back matters.

That's what this is for.

---

## The H7 Hypothesis

When you do RAG you have three things — a query, the chunks you retrieved, and the response the model generated. Standard evaluation asks: is the answer correct? But that requires ground truth labels. You need someone to have written the right answer already.

H7 asks a different question: **did everything point in the same direction?**

```
cos(Query, Chunks)     → did retrieval find relevant material?
cos(Chunks, Response)  → did the model actually use what was retrieved?
cos(Query, Response)   → did the response address what was asked?

H7 composite = α·cos(Q,C) + β·cos(C,R) + γ·cos(Q,R)
```

Each weight is independently tunable:
- `α` → relevance filter (was the chunk on-topic?)
- `β` → utility filter (did it actually get used?)
- `γ` → coherence filter (was the whole exchange meaningful?)

No labels needed. No LLM-as-judge. Just vector geometry.

A high H7 score means the query, retrieved context, and response all compressed to nearby regions in embedding space. Meaning was preserved across the entire pipeline. A low score means something broke — wrong chunks retrieved, chunks ignored, or response that drifted from the question.

It's reference-free because meaning is what survives compression. If everything compressed to the same place, the meaning was preserved. The geometry tells you.

> Derived independently while studying RAG. Key difference from RAGAS: no LLM call for evaluation — pure embedding similarity. Cheaper, faster, no circularity of using an LLM to judge an LLM.

---

## The Five-Layer Architecture

### Layer 1 — H7 Quality Gate
*What enters memory.*

Storage score computed at write time. Below threshold → discard. Above threshold → proceed. The memory store accumulates signal, not noise.

### Layer 2 — Ebbinghaus Decay + Retrieval Bonus
*What stays strong.*

Every stored memory has a strength that decays over time:

```
strength(t) = initial_h7_score · e^(-λt) + retrieval_bonus

retrieval_bonus ≈ 0   if retrieved immediately after last access
retrieval_bonus ≈ 1   if retrieved just before it would have decayed
```

Spaced retrieval maximises reinforcement. Memories never retrieved decay below a deletion threshold and are pruned. This is Ebbinghaus's forgetting curve running in reverse — instead of modelling when humans forget, we model when the system should reinforce.

### Layer 3 — Collapse / Split
*How memory structure evolves through usage.*

```
Collapse trigger  → pairwise similarity > 0.85 AND combined size < max
                    post-merge validation: if cos(merged, A) and cos(merged, B)
                    both > 0.9, merge added nothing → discard
Split trigger     → chunk size > max OR retrieval precision degrading
Leave alone       → size within bounds AND H7 signal positive
```

RL acts as a veto on top of these heuristics — even if similarity is high, don't collapse if past collapsing hurt retrieval. Learned structural intuition on top of heuristic rules.

### Layer 4 — Consolidation Pass (Sleep Mode)
*How episodes become schemas.*

Biological analog: the hippocampal-neocortical transfer loop during REM sleep.

```
Hippocampus  → stores specific episodes (fast, exact, fragile)
Neocortex    → stores abstract schemas (slow, compressed, stable)
REM sleep    → hippocampus replays episodes to neocortex
             → prefrontal cortex partially offline
             → loosened logical constraint allows distant concepts to connect
             → episodes consolidate into abstract schemas
```

In software:

```
Normal operation     → temperature low, logical constraint high
                     → precise retrieval, tight responses

Consolidation pass   → temperature high, constraint loosened
(offline, periodic)  → LLM summarises episode cluster into schema
                     → allows non-obvious connections to form
                     → schema stored in neocortical layer
                     → future retrieval: schema first, episodes on demand
```

The forced hallucination during consolidation is not noise — it is controlled associative loosening. The same mechanism as the boredom effect (default mode network activating when task-focused attention drops) but neurochemically induced in humans, temperature-induced here.

### Layer 5 — H7 as Reward Signal (Self-Supervised RL)
*The meta-optimizer.*

The same metric that gates storage also evaluates whether storage decisions were correct:

```
Retrieve memory → generate response → compute H7
High H7  →  memory was useful  →  positive reward  →  reinforce storage
Low H7   →  memory was noise   →  negative reward  →  reconsider storage
```

No human labels. No external judge. The loop is self-contained. H7 closes the reward signal problem that makes naive RL on memory systems intractable.

**Known limit:** H7 measures coherence and semantic alignment, not factual correctness. A fluent, confidently wrong response that is internally consistent scores high. H7 is necessary but not sufficient — a signal, not a guarantee.

---

## Full Memory Lifecycle

```
New conversation chunk
        │
        ▼
┌───────────────────┐
│   H7 Quality Gate │  ← is this worth remembering at all?
│  below threshold  │──► DISCARD (noise, filler, incoherent)
│  above threshold  │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ Similarity Check  │  ← does this already exist in memory?
│  near-duplicate   │──► MERGE with existing, increment strength
│  novel enough     │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ Episode Storage   │  ← persisted to ChromaDB with strength metadata
│ (Hippocampal)     │    specific, exact, timestamped
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ Ebbinghaus Decay  │  ← strength decays over time
│ + Retrieval Bonus │    reinforced on retrieval, interval-weighted
└────────┬──────────┘
         │        periodic offline pass
         ▼                  │
┌───────────────────┐       ▼
│ Collapse / Split  │  ┌─────────────────────┐
│ (usage-driven)    │  │  Consolidation Pass  │
└───────────────────┘  │  (Sleep Mode)        │
                       │  episodes → schemas  │
                       │  high temperature    │
                       │  neocortical storage │
                       └─────────────────────┘
```

---

## The Reward Signal Problem

Naive RL needs a reward signal. In chess that's easy. In a memory system there's no equivalent ground truth — you can't ask the user to rate every retrieval, and using another LLM as judge introduces circularity.

H7 solves this by closing the loop. H7 already measures whether memory was useful. If a retrieved chunk led to a coherent, grounded, relevant response, H7 will be high. If the chunk was irrelevant or ignored, H7 will be low. The storage gate and the reward signal are the same computation.

---

## What We're Building by July 9

| Component | Status | Notes |
|---|---|---|
| H7 scoring | ✅ Building | Three-way cosine, composite score, threshold gate |
| Ebbinghaus decay | ✅ Building | Strength, time-decay, retrieval interval bonus |
| Similarity deduplication | ✅ Building | Check before store, merge near-duplicates |
| Slack interface | ✅ Building | Bolt SDK wired to MemoryAgent |
| Consolidation pass | ⚠️ Stubbed | Architecture designed, not automated |
| Collapse / Split | ⚠️ Stubbed | Data structures ready, RL not trained |
| RL training loop | 🔮 Future work | Reward formulation complete, loop not built |

**What's demo:** memory lifecycle with H7 gating, deduplication, Ebbinghaus reinforcement, Slack interface.

**What's real research:** H7 as reward signal, consolidation pass as REM analog, RL on memory structure. The demo shows the infrastructure that makes them possible.

---

## What This Could Become

**Paper framing:**
> We propose MemoryAgent-H7, a dynamic memory consolidation system for conversational agents using embedding-based quality gating as both a storage filter and a self-supervised RL reward signal, with Ebbinghaus-inspired spaced reinforcement and a REM-analogous consolidation pass for episodic-to-semantic memory transfer.

**Experiments that would validate or kill it:**

1. Does H7 gate correlate with human judgment of memory quality?
   → H7 scores vs. human ratings on 200 conversation chunks
   → if r < 0.7, the gate is too noisy

2. Does Ebbinghaus spacing improve retrieval precision over time?
   → flat accumulation vs. spaced interval bonus
   → measure retrieval precision at 1 day, 1 week, 1 month

3. Does RL collapse improve retrieval over static chunking?
   → dynamic vs. static chunk boundaries on held-out queries
   → measure Recall@K and H7 after N retrieval cycles

4. Does the consolidation pass (high temperature) produce better schemas than low temperature summarization?
   → compare schema quality by downstream retrieval precision

**What would surprise me:** that the optimal H7 threshold is domain-invariant. I expect it to be domain-specific. If one threshold works everywhere, H7 is capturing something more universal than semantic alignment.

---

## Open Questions

- What is the right temperature for the consolidation pass? Too high and schemas are incoherent. Too low and the prefrontal constraint never loosens.
- How do you handle memory consolidation across very different domains stored in the same agent?
- When does a schema become stable enough to stop updating?
- Is H7 capturing genuine quality or just fluency? The hallucination limit suggests the latter is possible.
- All of these questions eventually bottom out in philosophy of mind. That might be the point.
