# MemoryAgent-H7

A persistent memory layer for LLM agents, plus a research investigation into one
question: **can you judge the quality of what goes into an agent's memory without asking
another LLM to judge it?**

The project started as an entry for the Qwen Cloud Global AI Hackathon (Track 1:
MemoryAgent) and the Slack Agent Builder Challenge. Neither was submitted. It continued as
research into whether the quality signal it was built on, H7, works at all.

---

## The problem

An agent with long-term memory has to decide what to keep. The usual way to check whether a
stored answer is any good is to ask a second LLM, or compare it against labelled ground
truth. A judge LLM adds cost, latency and its own errors. Labels don't exist for an agent's
own conversations.

H7 tries a third route: use only the geometry of embeddings the system already computes.

## H7: three-way cosine geometry

A retrieval-augmented answer involves three texts: the **query** (Q), the retrieved
**chunks** (C) and the **response** (R). H7 embeds all three (`all-MiniLM-L6-v2` via
sentence-transformers) and measures three cosine similarities (`h7/scorer.py`):

| Leg | Cosine | Question it asks |
|---|---|---|
| qc | cos(Q, C) | Was retrieval relevant to the question? |
| cr | cos(C, R) | Did the response use what was retrieved? |
| qr | cos(Q, R) | Did the response address the question? |

The composite is a weighted mean of the three, equal weights by default. The idea:
if the pipeline preserved meaning, all three point the same way. No labels and no judge
are needed.

Coherence is not correctness, though. The main experiment below tests how far geometry
can be pushed toward correctness.

## Headline result: the Stage 3 tier experiment

**Question.** Do the response legs (cr, qr) score a correct answer higher than a
*confidently wrong* one, per instance, often enough to act as a gate on what enters memory?

**Design** (`experiments/stage3_tier/`):
- 100 queries over four thermodynamics texts.
- Answers generated locally by `qwen2.5:7b-instruct`, at temperature 0 with seed 42.
- Every query gets four responses built on the **same retrieved chunks**, so qc is
  identical across them:
  - `correct`
  - `minimal_wrong`: the correct answer with exactly one truth-bearing edit (a flipped
    sign, a swapped variable, a reversed relationship)
  - `wholesale_wrong`: confidently wrong, on-topic, same vocabulary
  - `off_topic`: a correct answer to a different query, used as a sanity check
- **Metric:** the fraction of queries where the correct answer scores higher than the
  wrong one, frac(Δ > 0), with exact binomial 95 % CIs.

**Result.** This is the auto-clean filter, which drops non-localised edits. The pipeline
treats it as a **lower bound**, because hand-labelling never ran
(`experiments/stage3_tier/phase_c_auto.py`):

| Wrong tier | qr: frac(Δ>0) [95 % CI] | cr: frac(Δ>0) [95 % CI] | n |
|---|---|---|---|
| minimal_wrong | 0.64 [0.53, 0.73] | 0.74 [0.64, 0.82] | 88 |
| wholesale_wrong | 0.70 [0.60, 0.78] | 0.72 [0.63, 0.80] | 100 |
| off_topic (sanity check) | 1.00 [0.96, 1.00] | 0.97 [0.92, 0.99] | 100 |

**Reading.** The geometry does notice wrongness. Every tier separates better than chance,
with sign-test p ≤ 0.0045. But on a single-fact flip it gets the direction right only about
64–74 % of the time. A write-path gate is irreversible: a memory it rejects is gone. So
being wrong on a quarter to a third of instances rules H7 out as a per-instance truth
gate. **Static H7 is a coherence signal, not a truth gate.**

Open caveats:
- Hand-labelling of the 400 responses never ran. The blind 80-row sample is prepared but
  unlabelled.
- Two preregistered follow-up arms (A and B) never ran.
- cr's gradient breaks unexpectedly (`minimal_wrong` 0.74 > `wholesale_wrong` 0.72), and
  that isn't explained.

## Retraction: the cr/qr asymmetry

An earlier version of this work claimed that **cr** separated correct from wrong in a way
that was stable across generators, while **qr** didn't. The proposed reason was that
the chunks contain the ground truth and the query alone doesn't. The evidence was a
15-query ablation that regenerated answers with a second model: the per-query separation
correlated across generators at r = 0.600 for cr, against r ≈ −0.05 for qr.

**That claim is retracted entirely.** A preregistered rerun at n = 100
(`experiments/stage3_tier/PREREGISTRATION.md`, Arm 0, both generators) gave:

- **cr:** r = −0.077, 95 % CI [−0.207, 0.052], stable under leave-one-out.
- **qr:** r = 0.065.

Neither leg's per-query pattern carries over between generators. The asymmetry and its
mechanism are withdrawn. The original argument stays in
`docs/sections/mechanism_v1_RETRACTED.md`, marked retracted, for the reasoning trail.

Two qualifications:
- **The rerun is confounded:** the second generator's hosted model was retired mid-experiment.
- **The aggregate effect does replicate.** On `wholesale_wrong`, both generators separate
  at similar rates (qr 0.71 vs 0.70, cr 0.77 vs 0.85; `phase_c_ablation.py`). What fails is
  the *per-query* agreement.

## Architecture

What is built:

- **`h7/`**: H7 core.
  - Three chunkers: naive, sentence and recursive (`chunkers.py`).
  - An embedding wrapper (`embedder.py`).
  - The three-way scorer (`scorer.py`).
  - An end-to-end pipeline (`pipeline.py`).
- **`agent/memory_store.py`**: a persistent memory store on ChromaDB.
  - **Store.** First it de-duplicates against the nearest existing memory. If their cosine
    similarity is > 0.90 and the newcomer's H7 beats the existing memory's current
    strength, the existing one is deleted; otherwise the newcomer is dropped. Then the
    newcomer must pass the gate (H7 ≥ 0.5) to be written, and a prune sweep follows.
  - **Strength decays with time:** alive = h7 · exp(−λ_eff · t), where λ_base = ln 2 / 7 days
    and λ_eff = λ_base / (1 + reinforcement). Strength is computed when needed, not stored.
  - **Retrieve** returns the top 10 by similarity that are still above a recall floor
    (0.10), ranked by strength. It reinforces them by the days since their last
    retrieval, so well-spaced recalls slow decay the most.
  - **Prune** deletes memories whose strength falls below 0.05. Persistence across
    processes is shown by `agent/session_1.py` and `agent/session_2.py`.
- **`metrics/`, `experiments/`, `thought-experiments/`**: chunking-quality metrics,
  Stage 1 and Stage 3 experiments with their data, and hypothesis notes.

What is not built:
- `agent/agent_loop.py` (perceive → retrieve → generate → store) is a stub.
- The Slack interface (`slack_interface/bot.py`) is a stub.
- The consolidation pass is designed in `docs/SYSTEM_DESIGN.md` but has no code.

`docs/STAGES.md` tracks the status of each stage.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate    # Python 3.10+
pip install -r requirements.txt pytest

python -m pytest tests                                # unit tests

# Re-run the Stage 3 analysis from the committed CSVs (standard library only)
cd experiments/stage3_tier
python phase_c_auto.py responses_scored_TOLABEL.csv                                   # tier table
python phase_c_ablation.py paraphrase_arm0_local_scored.csv paraphrase_arm0_groq_scored.csv   # n=100 generator check
```

Regenerating the Stage 3 responses (`phase_a_generate.py`) needs two things:
- a local Ollama server with `qwen2.5:7b-instruct`
- a Groq API key in `.env` (`GROQ_API_KEY`) for the second generator

## What's next

Ongoing work on correction dynamics.

## License

MIT. See `LICENSE`.
