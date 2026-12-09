# Build Stages — MemoryAgent-H7

~~Deadline: **July 9, 2026 (Qwen)** | **July 13, 2026 (Slack)**~~ — **both passed; neither submission was made.**
The project continued past them as a research investigation into whether H7 works at all. Stages 5 and 6 below were written for the hackathon surfaces and are now optional, not scheduled.

Learn by building. One stage at a time. No tutorials.

**Status at a glance:** Stage 1 ✅ · Stage 2 ✅ · Stage 3 agent loop ❌ not started (a separate Stage 3 *experiment* ran instead) · Stage 4 consolidation ❌ not started · Stage 5 ❌ · Stage 6 ❌

---

## Stage 1 — H7 Core ✅ COMPLETE
*Validate the hypothesis before building anything else.*

**What we build:**
- `h7/chunkers.py` — three chunking methods (naive, sentence, recursive)
- `h7/embedder.py` — wraps sentence-transformers, swappable for Qwen later
- `h7/scorer.py` — three-way cosine similarity, H7 composite score
- `h7/pipeline.py` — runs end-to-end, returns comparison table
- `experiments/h7_experiment.ipynb` — real numbers across three chunking methods

**What we learn:**
- Cosine similarity in practice (not just theory)
- How chunking method changes what gets retrieved
- Whether H7 scores actually differentiate good vs bad chunking

**Done when:** notebook shows meaningfully different H7 scores for naive vs sentence vs recursive chunking on the same document and query.

COMPLETED. H7 validated across 50 queries on 2 documents.
Five core findings (F1-F5) plus F6 from cross-document experiment.
Three thought experiments documented in thought-experiments/.

---

## Stage 2 — Memory Store ✅ COMPLETE
*Persist what matters. Forget what doesn't.*

**What we build:**
- `agent/memory_store.py` — ChromaDB wrapper with strength metadata
- Ebbinghaus decay function — `strength(t) = h7_score · e^(-λt)`
- Retrieval interval bonus — long gap = large bonus
- Similarity deduplication — check before store, merge near-duplicates
- Pruning — delete memories below strength threshold

**What we learn:**
- How a vector database actually stores and retrieves
- The difference between in-context memory and external memory
- Why persistence changes agent behavior fundamentally

**Done when:** you can close your terminal, reopen it, and the agent still remembers what you told it yesterday. Strength scores visibly change based on retrieval patterns.

COMPLETED (commit `6c24984`). `agent/memory_store.py` implements `store`, `retrieve`,
`prune`, `_compute_alive`. Persistence verified across process restarts.
Design decisions in `agent/STAGE2_DESIGN.md`. Note: `strength` is computed on the
fly and never stored, and `reinforcement` is spacing-weighted rather than a raw count.

---

## Stage 3 — Agent Loop ❌ NOT STARTED
*The actual agent. Perceive → think → act → repeat.*

**What we build:**
- `agent/agent_loop.py` — full perceive→retrieve→generate→store loop
- Qwen API integration (OpenAI-compatible, just different base URL)
- H7 gate wired into storage — only store if score above threshold
- H7 score computed after each response, logged per interaction

**What we learn:**
- How tool calling works (LLM outputs a decision, your code executes it)
- Context window management (what to include in each prompt)
- Why the agent loop is more than a chatbot

**Done when:** agent retrieves relevant past context, generates a response, scores it with H7, and selectively stores based on that score. Visibly different behavior with memory vs without.

NOT STARTED. `agent/agent_loop.py` is still two bare `pass` bodies, so Layers 1–2
have no consumer. **This is the cheapest way to make the built system demonstrable.**

### What actually ran under the "Stage 3" name

A different piece of work, kept here so the numbering doesn't mislead: the
**tier-separation experiment** (`experiments/stage3_tier/`), testing whether H7's
response legs can tell a correct answer from a confidently wrong one.

- cr/qr separate correct from wrong at **64–76% per-instance** — real and
  significant, but the wrong shape for an irreversible write-path gate.
- cr's cross-generator invariance **did not survive n=100**: r=0.600 at n=15 →
  r=-0.077, 95% CI [-0.207, 0.052], stable under leave-one-out. Confounded by
  Groq retiring `llama-3.3-70b-versatile` mid-experiment.
- **Open:** Arms A and B were preregistered and never ran; Phase B hand-labeling
  never ran on the full 400 rows; the cr gradient break (`minimal_wrong` 0.74 >
  `wholesale_wrong` 0.72) is unexplained.

Full argument in the writeup (untracked, local only). Retracted mechanism in
`docs/sections/mechanism_v1_RETRACTED.md`.

---

## Stage 4 — Consolidation Pass (Sleep Mode) ❌ NOT STARTED
*Episodes become schemas. REM in software.*

**What we build:**
- Periodic offline consolidation job
- Cluster high-strength episodes by topic
- Run LLM at elevated temperature to summarize cluster → schema
- Store schema in separate ChromaDB collection (neocortical layer)
- Coarse-to-fine retrieval: schema first, episodes on demand

**What we learn:**
- Why temperature changes the character of LLM output
- The episodic-semantic distinction in practice
- What happens when you let the model make loose connections

**Done when:** after N interactions, the agent has abstract schemas that weren't explicitly told to it — they emerged from episode consolidation.

NOT STARTED — **zero lines of code.** Fully specified in `docs/SYSTEM_DESIGN.md` §Layer 4
and never begun. It is still buildable today: Layers 1–2 already supply the stored
episodes it would cluster, and it needs no unresolved metric.

---

## Stage 5 — Slack Interface ❌ NOT STARTED
*Wrap the agent. Different surface, same core.*

**What we build:**
- `slack_interface/bot.py` — Slack Bolt, listens for messages
- Event handler → MemoryAgent.run() → post response
- Threading so the bot doesn't block on long agent runs

**What we learn:**
- Event-driven architecture (something happens → handler fires)
- Slack Bolt SDK basics
- How to wrap a Python agent as a service

**Done when:** you can message the bot in Slack and it responds using memory from previous sessions.

---

## Stage 6 — Deploy + Submit ❌ NOT STARTED
*Ship it.*

**What we build:**
- Backend deployed to Alibaba Cloud ECS (same code, different host)
- Slack bot pointed at cloud URL instead of localhost
- Proof video recorded
- Two Devpost submissions — same project, two angles

**What we learn:**
- What a server actually is (a process listening on a port)
- Basic cloud deployment (not scary, one afternoon)

**Done when:** both submissions are live before deadlines.

---

## Stub / Future Work
*Designed now. Built after July 9.*

- **RL collapse/split** — reward formulation complete, training loop not built
- **H7 as RL reward signal** — architecture designed, needs deployment history to train
- **Spaced repetition optimization** — Ebbinghaus bonus is linear for now, optimal scheduling is future work
- **Schema stability** — when does a schema stop updating? open question
- **Cross-domain threshold calibration** — is the optimal H7 threshold domain-invariant?

---

## Current Status

```
Stage 1 — H7 Core              ✅ COMPLETE
Stage 2 — Memory Store         ✅ COMPLETE
Stage 3 — Agent Loop           ❌ Not started  ← Layers 1-2 have no consumer
Stage 4 — Consolidation Pass   ❌ Not started  ← zero lines
Stage 5 — Slack Interface      ❌ Not started  ← optional, deadline passed
Stage 6 — Deploy + Submit      ❌ Not started  ← optional, deadline passed
```

Ran instead of Stage 3's agent loop: the tier-separation experiment
(`experiments/stage3_tier/`). It is a research track, not a build stage — see the
Stage 3 section above.

*Last updated: 2026-09-07.*
