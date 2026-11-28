# Preregistration — Prompt-Ablation Test of the cr Generator-Invariance Mechanism

**Post-Revision-2 deviation, recorded after Arm 0's local side had already run
successfully:** `llama-3.3-70b-versatile` (the Groq model named throughout this
document and used for the original n=15 baseline) has been retired by Groq —
confirmed absent from `client.models.list()` on this account, and every one of
Arm 0's 200 Groq calls returned `404 model_not_found` before this was caught.
Replaced with **`openai/gpt-oss-120b`**, user-selected from the currently
available models on this account, chosen specifically to preserve a
different-family second generator (ruled out `qwen/qwen3.6-27b`, which is
available, because it shares a lineage with the local Qwen2.5 generator and
would silently turn the cross-generator-family test into a
same-family-different-scale test instead). `paraphrase_common.py`'s
`GROQ_MODEL` is overridden locally to this value; `phase_a_generate.py`'s own
`GROQ_MODEL` constant (and therefore the retired-baseline CSVs, which used the
real Llama-3.3-70B) is untouched. Every occurrence of "Groq
llama-3.3-70b-versatile" below describes the design as originally
preregistered and as it applied to Arm 0's local-only progress; going forward,
read it as `openai/gpt-oss-120b`. Local generation (Arm 0, n=100) was already
complete under the original design and required no changes — this substitution
affects only the Groq side.

**Revision 2.** Adds Arm 0 (unchanged prompts, n=100, both generators) as the
comparator for everything — the frozen n=15 CSVs (`responses_scored_TOLABEL.csv`,
`ablation_groq_scored.csv`) are retired as a comparator. Replaces the
independent-samples Fisher-z test with a dependent-correlation method,
because Arm 0/A/B are generated over the **same 100-query pool** — an arm's
r and Arm 0's r are computed on overlapping, not independent, samples.
Revision 1's design (two single-variable arms, the manipulation check, the
void rule) is unchanged; only the statistics and the baseline are fixed here.

**Written before any Arm 0 number exists.** Arm 0 has not been run at the time
this revision is written.

## Background

`docs/sections/mechanism_v1_RETRACTED.md` argues that `cr` (chunks–response cosine) replicates
across generators because both `CORRECT_PROMPT` (`h7/generation.py:18-26`) and
`WHOLESALE_WRONG_PROMPT` (`phase_a_generate.py:128-136`) bind the response to
the chunks' own vocabulary — the correct tier by "using ONLY the excerpts," the
wrong tier by an explicit "use the same vocabulary and technical register"
instruction. `qr` does not replicate because neither prompt binds the response
to the *query's* wording. The original evidence for this (cr r=0.600, qr
r=-0.051, n=15, `phase_c_ablation.py` on the frozen CSVs) used a random
15-query subsample and is now superseded as the working baseline by Arm 0
below — it remains cited in `docs/sections/mechanism_v1_RETRACTED.md` as the original
observation that motivated this test, but no further arm is compared against
it.

## Design

Three arms, same n=100 query pool, same retrieval, same tiers, same scoring,
same two generators. Each of Arm A and Arm B changes exactly one prompt
relative to Arm 0; the unchanged prompt in each pair is imported from the
same source as Arm 0 uses (`base.CORRECT_PROMPT` / `base.WHOLESALE_WRONG_PROMPT`
from `phase_a_generate.py`, not retyped), so there is no risk of an accidental
second change:

| Arm | Correct-tier prompt | Wrong-tier prompt |
|---|---|---|
| **0** (comparator for A and B) | `CORRECT_PROMPT` (unchanged) | `WHOLESALE_WRONG_PROMPT` (unchanged) |
| **A** | paraphrase-forced (new) | `WHOLESALE_WRONG_PROMPT` (unchanged) |
| **B** | `CORRECT_PROMPT` (unchanged) | register clause dropped (new) |

Arm 0 is not a no-op — it is a fresh generation run at n=100 with both
prompts held at their original text, run through the exact same pipeline as
A and B (same retrieval rebuild, same scoring, same CSV shape, same overlap
metrics computed at generation time). It exists so that Arm 0-vs-A and
Arm 0-vs-B differ from each other by exactly one prompt change and nothing
else — including sample size, which the old n=15-vs-n=100 comparison did not
control for.

Arm A tests whether cr's invariance depends on the *correct* tier staying
lexically anchored to the chunks. Arm B tests whether it depends on the
explicit vocabulary-matching clause on the *wrong* tier. The two are never
combined in one generation run.

## Query pool and n

**100 unique queries, 0 duplicates**, across the four sources (cet, wiki,
canonical, entropy — verified by loading all four `query_set_*.json` files and
deduplicating by exact query text, same method as `deduplicate_queries` in
`phase_a_generate.py`). Target n for Arm 0, Arm A, and Arm B alike: the full
100-query pool. Actual n will be lower wherever a Groq call fails all retries
or a response fails to embed — those queries are dropped from that arm's
matched-pair set, not imputed. **Actual n, per arm, per generator, is reported
alongside the r values.**

Because all three arms draw from the *same* 100-query pool, their r values are
not independent samples — see the statistics section below.

## Manipulation check (gates whether an arm's r result is interpretable at all)

Unchanged from Revision 1 in method — only the comparator changes. Per
response: token-level Jaccard and ROUGE-L (LCS-based F1, β=1) between the
response and (a) the concatenated top-3 chunk text actually fed to the
generator, and (b) the single best-overlapping individual chunk (secondary).
Tokenization: lowercase, `\w+` word tokens, no stemming.

**Comparator is now Arm 0, not the frozen CSVs.** Arm 0's own overlap
distribution (both tiers) is reported as the unmanipulated reference point as
soon as Arm 0 is run — this is meaningful on its own (it characterizes how
much source-text overlap the *unmodified* prompts produce) even before Arm A
or Arm B exist to compare against it.

**Primary manipulation-check claim, once an arm exists:**

- Arm A: correct-tier overlap must be lower in Arm A than in Arm 0's
  correct-tier overlap.
- Arm B: wholesale_wrong-tier overlap must be lower in Arm B than in Arm 0's
  wholesale_wrong-tier overlap.

Test: paired sign test on (Arm0_overlap − arm_overlap) over the matched-key
intersection, per generator (local can reach n=100 both sides; Groq is capped
by whichever side has fewer successful generations). Fall back to unpaired
Mann-Whitney U if the paired intersection is <10. Required: p<0.05 in the
direction "arm lower than Arm 0," for both Jaccard and ROUGE-L, on at least
the local-generator comparison.

**Specificity check:** the unmanipulated tier within the same arm should show
no significant overlap shift vs. Arm 0. A shift there means the change leaked
beyond the intended prompt.

**Void rule:** unchanged — an arm that fails its primary manipulation-check
requirement still has its r values reported, but they are void for the
mechanism claim.

## Statistics — why Fisher-z two-sample and how it's replaced

**Revision 1 used a two-sample (independent) Fisher-z test to compare an arm's
r against baseline's r. That is invalid here and was invalid in Revision 1
too, though it was less visible at n=15-vs-n=100 with different query sets.**
The two-sample Fisher-z test assumes r₁ and r₂ come from independent samples.
Arm 0, Arm A, and Arm B are computed over the *same* 100 queries — a query
that happens to produce a large, easily-separated Δcr under Arm 0's prompts
plausibly still does so under Arm A's or Arm B's prompts (same underlying
chunks, same underlying question difficulty), which correlates the sampling
error of r_arm0 and r_armX. Treating them as independent understates the true
variance of Δr in one direction or the other in a way that isn't signed
without doing the correlated calculation — it is simply the wrong tool, not a
conservative approximation.

**Two named alternatives exist for dependent correlations with no variable in
common** (Δcr_arm0 and Δcr_armX are different data, not two correlations
sharing one shared measured variable, so this is the "non-overlapping"
dependent case, e.g. Steiger 1980; Raghunathan, Rosenthal & Rubin 1996):

1. **Steiger's Z / Dunn–Clark-type test.** Requires the full 2×2 cross-arm
   correlation matrix per generator (e.g. corr(Δcr_arm0_qwen, Δcr_armX_qwen),
   corr(Δcr_arm0_groq, Δcr_armX_groq), and the cross terms), then an
   asymptotic normal approximation for the sampling distribution of Δr built
   from that matrix.
2. **Paired bootstrap over queries.** Resample query indices with replacement;
   apply the *same* resampled index set to both Arm 0's and the comparison
   arm's Δcr (and Δqr) vectors before recomputing each r; take
   Δr = r_armX,b − r_arm0,b per replicate; percentile CI and bootstrap p-value
   over B replicates.

**This preregistration uses the paired bootstrap (method 2), for three
reasons, stated in advance:**

- It targets the dependency directly (same resampled queries feed both arms'
  recomputation each replicate) without requiring an estimate of the 2×2
  cross-arm correlation matrix, which itself would need bootstrapping or a
  further asymptotic approximation to get right.
- It makes no distributional assumption beyond exchangeability of queries.
  Steiger's test relies on asymptotic bivariate normality of the z-transformed
  correlations; cr and qr are cosine similarities bounded in [-1, 1], and Δcr
  is a difference of two such bounded, correlated quantities — normality is
  not something to assume without checking, and the bootstrap sidesteps the
  question.
- It is auditable: the bootstrap distribution can be inspected directly
  (histogram, percentiles) rather than trusted as a formula's output. This
  matches how the rest of this experiment is built — `phase_c_ablation.py`
  computes Pearson r by hand rather than importing it, for the same
  auditability reason.

Implementation (for when an arm is compared against Arm 0): B=10,000
resamples, fixed seed (`np.random.default_rng(42)`), resample query indices
**with replacement** from the intersection of matched (source, query_id) keys
present in both Arm 0 and the comparison arm for that generator. Report the
95% percentile CI on Δr and a two-sided bootstrap p-value
`2 · min(mean(Δr_b ≤ 0), mean(Δr_b ≥ 0))`.

### Arm 0 CI method (single-correlation case)

No cross-arm dependency exists yet for Arm 0 alone — the question here is
just "how uncertain is this one r estimate at this n." **Primary: percentile
bootstrap.** Resample the n matched (Δcr_qwen, Δcr_groq) pairs with
replacement, B=10,000, fixed seed, recompute Pearson r each time, report the
2.5th/97.5th percentiles as the 95% CI. Same procedure for qr. This is
reported as the primary CI for the same normality-assumption reason given
above.

**Secondary, classical cross-check: Fisher z.** z = arctanh(r), SE = 1/√(n−3),
95% CI = tanh(z ± 1.96·SE). Reported alongside the bootstrap CI as a sanity
comparison — if the two methods disagree substantially, that itself is a
finding (it would suggest the bivariate-normal approximation is poor here) and
will be flagged, not silently dropped in favor of whichever looks better.

### LOO (leave-one-out) stability

For each of the n queries, recompute r with that query's pair excluded (n
recomputations per leg per generator-pair). Report: the range of the n LOO
estimates, and flag any single query whose exclusion moves r by more than
0.10 (a threshold chosen to be well inside the gap between the bootstrap CI
half-width expected at n≈100 and a change large enough to matter for the
survived/collapsed call below) as individually influential, named by
`(source, query_id)`. LOO is a diagnostic for whether the point estimate is
being carried by a small number of queries, not a hypothesis test — it has no
pass/fail threshold of its own.

## Decision rule on r (primary outcome: cr; qr is the reference floor)

Anchored to **Arm 0's own measured r0_cr and r0_qr** (not the retired n=15
baseline). Let r0 = Arm 0's cr r. For Arm A or Arm B's cr r (r_arm), using the
paired bootstrap Δr = r_arm − r0 and its 95% CI:

- **Invariance survived**: the paired-bootstrap 95% CI for Δr excludes 0 in
  neither direction significantly *and* r_arm's own bootstrap CI lower bound
  stays above 0 — i.e., the arm's cr r is statistically indistinguishable
  from Arm 0's, and still clearly positive on its own.
- **Invariance collapsed**: the paired-bootstrap Δr is significantly negative
  (95% CI excludes 0, arm lower) **and** r_arm's own bootstrap CI includes 0
  or overlaps Arm 0's *qr* floor band (r0_qr ± 0.15) — i.e., the arm's cr has
  both moved significantly away from Arm 0's cr *and* landed statistically
  indistinguishable from "no shared cross-generator structure."
- **Indeterminate**: Δr is significantly negative but r_arm's own CI still
  excludes 0 (some drop, not down to the floor), or Δr's CI includes 0 despite
  a directional drop in the point estimate. Reported as indeterminate, not
  forced into either label.

qr is not predicted to move in either arm — it is tracked as a sanity check
(a large swing would suggest the manipulation had some unpredicted broader
effect on generation) but is not the target of the hypothesis test, and its
own Arm 0 value (r0_qr) is what defines the "no shared structure" floor band
used above.

## What this test cannot show

Two generators, one embedding model (all-MiniLM-L6-v2), one manipulation per
arm, one query pool (100 queries across four thermodynamics sources). A
"collapsed" result in Arm A or Arm B supports that *this* instruction
contributes to cr's cross-generator agreement in *this* setup; it does not
establish the mechanism generalizes to other generators, embedders, or
domains. An "indeterminate" result is a real possible outcome and must be
reported as such if that is what happens — not resolved by loosening a
threshold after seeing the number. The paired bootstrap corrects the
independence error in the significance test; it does not change the fact that
n=100 queries from four related thermodynamics sources is still one query
pool, not a random sample of RAG queries in general.
