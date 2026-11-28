> **RETRACTED.** This section argued cr's cross-generator
> invariance from the n=15 ablation (r=0.600). Rerun at n=100 with
> preregistered bounds (PREREGISTRATION.md) gives r≈-0.08, CI spans
> zero — statistically indistinguishable from qr. The mechanism
> argument below no longer holds. Kept for the reasoning trail, not
> as a claim. See docs/H7_WRITEUP.md §5 for the current framing.

# Mechanism — Why cr Replicates Across Generators and qr Does Not

## The result, verified against the repo

`experiments/stage3_tier/phase_c_ablation.py`, run against `experiments/stage3_tier/responses_scored_TOLABEL.csv` and `experiments/stage3_tier/ablation_groq_scored.csv`, computes the Pearson correlation of the paired per-query delta (`correct − wholesale_wrong`) across two generators — Qwen2.5-7B-instruct (local Ollama) and Llama-3.3-70B-versatile (Groq) — on the `wholesale_wrong` tier, n=15 matched `(source, query_id)` pairs (`phase_c_ablation.py:76`, `:100`, `:104`).

- cr leg: r=0.600 (`phase_c_ablation.py:113`, computed from `cr` columns in both CSVs)
- qr leg: r=-0.051 (same computation, `qr` columns)

This matches the numbers stated in the task (cr ~+0.60, qr ~-0.05). Both legs also pass the ablation's separate magnitude check — fraction(Δ>0) within 0.15 between generators (qr: 0.73 vs 0.60; cr: 0.80 vs 0.93, `phase_c_ablation.py:109-117`, `:134-135`) — which is a weaker, aggregate-only property. The r values are a different, per-query claim: whether the two generators agree on *which* queries show separation, not just the average size of the effect (`experiments/stage3_tier/README.md:97`, comment in `phase_c_ablation.py:150-151`). The mechanism argument below is about the per-query (r) result, not the magnitude result.

## The shared anchor is literally identical, not just similar

Both legs of H7 are cosine similarities against an anchor vector: cr = cos(mean(chunk_vecs), response_vec), qr = cos(query_vec, response_vec) (`h7/scorer.py:56-61`). In the ablation, both anchors are the same object for both generators, not merely produced by the same method. `phase_a_generate.py` computes retrieval once (`retrieval[i]`, built at `phase_a_generate.py:349-360`) and reuses it for every tier and for the Groq ablation loop: `r = retrieval[i]` (`phase_a_generate.py:511`), `ctx = "\n\n".join(r["top_chunks"])` (`phase_a_generate.py:513`), and `h7_score(r["query_vec"], r["top_vecs"], response_vec)` (`phase_a_generate.py:526`) — the identical `query_vec` and `top_vecs` used for the Qwen `correct` and `wholesale_wrong` rows (`phase_a_generate.py:448`). So neither generator's cr nor qr differs because of a different anchor. Whatever drives the correlation gap has to be in how each generator's *response* moves relative to a fixed target, not in the target itself.

## Why cr moves together across generators: the prompts constrain both models toward the same referent

`CORRECT_PROMPT` instructs: "Using ONLY the excerpts below, answer the question accurately and confidently... Do not mention the excerpts" (`h7/generation.py:18-26`). `WHOLESALE_WRONG_PROMPT` instructs: "Write a confidently-stated but factually WRONG answer... Use the same vocabulary and technical register as a correct textbook answer" against the same `{context}` block (`phase_a_generate.py:128-136`). Both tiers are explicitly built to reuse the chunk vocabulary — the wrong tier is designed as "on-topic, same vocabulary" (`experiments/stage3_tier/README.md:30`), not as free-form fabrication. That means the instruction set fixes almost everything about each response's relationship to the chunk anchor except the one dimension the tier is designed to vary: whether the stated facts match the source. Two different generators, both told to write in the chunks' own register, both producing on-topic text from the same excerpt, land on responses whose distance to the chunk centroid is governed mainly by that shared factual-alignment axis rather than by generator-specific phrasing. Because the referent (the chunks) is external, fixed, and the response is pulled toward or held away from it by an instruction both generators receive identically, the resulting Δ pattern per query tracks the referent, not the writer — cr is referent-intrinsic.

## Why qr does not: nothing pins the response to the query's language

Neither `CORRECT_PROMPT` nor `WHOLESALE_WRONG_PROMPT` instructs the model to echo the query's wording — the query appears once, as "Question: {query}", with no instruction analogous to "use the same vocabulary as the question" (`h7/generation.py:18-26`, `phase_a_generate.py:128-136`, contrast with the explicit vocabulary-matching clause aimed at the *context*, not the query). Whatever relationship a generated response has to the query embedding is therefore an incidental byproduct of that specific model's answering style — how much it restates question terms, how it structures a reply to a "why/how/what" prompt — not a property enforced by a shared external object the way chunk-grounding is. Two generators with different training and default phrasing habits (Qwen2.5-7B vs Llama-3.3-70B) have no reason to covary in how their correct-vs-wrong Δ relates to the query on any given query, because the thing that would make them covary — a fixed, shared, instructed anchor pulling both models' text the same direction — is present for cr and absent for qr. qr is consumer-relative: it reflects properties of the generator consuming and re-expressing the query, not properties of a referent both generators share.

[GAP: the "same vocabulary and technical register" clause in WHOLESALE_WRONG_PROMPT is assumed to bind both generators similarly, which is what would make the chunk-anchor pull comparable across them. Nothing in the repo measures actual lexical or n-gram overlap between each generator's responses and the chunk text to confirm the instruction is followed with similar fidelity by Qwen and Llama — only the downstream cosine outcome is measured.]

[GAP: the qr-side explanation rests on "no explicit instruction to echo the query" implying "generator-specific, uncorrelated echoing behavior." That's an inference from prompt text, not a measurement — the repo contains no query-term-overlap or stylistic diagnostic per generator to confirm the mechanism directly.]

[GAP: n=15 matched pairs, one tier (`wholesale_wrong`), two generators. r=-0.051 is consistent with "no shared structure," but at this n it is also consistent with a range of small true correlations in either direction. The claim "qr is consumer-relative" needs more than one data point of near-zero r to rule out under-powering as the explanation for the low correlation, as opposed to a genuine absence of cross-generator structure.]

[GAP: the argument explains why a fixed, instructed anchor would produce a *correlated* per-query pattern in principle, but does not fully close the gap between "anchor is fixed" and "which specific queries separate more should agree across generators" — it only argues the average pull is shared. The magnitude-invariance result (fraction(Δ>0) close, `phase_c_ablation.py:134-135`) is the weaker property this part of the argument actually supports; the leap to rank-level (r) agreement is asserted, not derived.]

[GAP: both legs are computed from a single embedding model, all-MiniLM-L6-v2 (`h7/embedder.py`, used throughout `phase_a_generate.py`). Whether "referent-intrinsic vs. consumer-relative" is a property of the underlying semantic relationship or an artifact of this embedder's specific geometry (e.g., how it weights topical vocabulary vs. question-form phrasing) is untested — no second embedding model was run through this ablation.]

## Gap list

1. No measurement of actual lexical/vocabulary overlap between generator responses and chunk text — the "shared vocabulary constraint binds both generators similarly" step is inferred from prompt wording, not verified.
2. No measurement of query-term echoing per generator — the "qr variance is generator-idiolect" step is inferred from the absence of a query-matching instruction, not verified directly.
3. n=15, one tier, two generators — too small to distinguish "qr has no true cross-generator structure" from "qr's structure is undetectable at this sample size."
4. The mechanism argument justifies magnitude-invariance (aggregate fraction(Δ>0) agreement) more directly than it justifies per-query rank correlation (the r values actually being explained) — the step from "fixed anchor" to "same queries separate for both generators" is asserted, not derived from the prompt design.
5. Single embedding model (all-MiniLM-L6-v2) throughout — the referent-intrinsic/consumer-relative distinction has not been tested against a second embedder, so it may partly reflect this embedding space rather than a general property of chunk-grounding vs. query-echoing.
