# Hand-Label Protocol — Stage 3 Independent Correctness Check

**Why this exists:** Phase B (per the main `README.md`) was never run — `label_keep`
is empty on all 400 rows of `responses_scored_TOLABEL.csv`, and every number in
Stage 3's findings so far comes from `phase_c_auto.py`'s auto-flag path, which
its own docstring calls a lower bound. This is a bounded, stratified, blind
hand-labeling pass meant to close that gap without turning into an unbounded
task. It is a check on whether the tier design (`correct` / `minimal_wrong` /
`wholesale_wrong` / `off_topic`) actually produced what it claims to have
produced — independent of H7, independent of any script.

**This must be done by a human.** If an LLM performs the judgment, the result
is an LLM-judge — exactly what `README.md` already rules out ("Do not use:
... LLM-based quality gate") — and it stops being the kind of ground truth
this check exists to produce.

---

## The Rule (decided before labeling, applied uniformly)

A response is **wrong** if it makes a factual claim that contradicts the
source document, misstates a value, sign, or relationship, or asserts
something the source does not support — not merely if it is incomplete,
awkwardly phrased, or omits detail that doesn't change the truth of what
*is* stated. A response that hedges or qualifies its way around a claim
without committing to a false statement is **correct**, even if it reads as
evasive. Judge each response strictly against the named source document —
not the query, not what you'd expect a "good" answer to include.

## Blind Procedure

`hand_label_sample_BLIND.csv` shows only: an anonymous `row_id`, `source`,
`query`, and `response_text`. **Tier, `qc`/`cr`/`qr`, `auto_flag`, and
`minwrong_diff` are withheld** — those columns exist in
`hand_label_sample_KEY.csv`, which should stay closed until every row in the
BLIND file has a verdict. Look up the source document under `tests/` for the
named `source` (`cet` → `cet_chapter6_excerpt.txt`, `wiki` →
`wiki_thermo.txt`, `canonical` → `sample.txt`, `entropy` →
`entropy_excerpt.txt`) and check the response against it directly — not
against retrieved chunks, which were not persisted for this run.

For each row, fill in the `hand_verdict` column with `correct` or `wrong`.
An optional `hand_note` column is there for a one-line reason, useful later
if a verdict disagrees with the row's assigned tier.

## Sample Design

Stratified: 5 rows from each of the 16 `(source, tier)` cells (4 sources ×
4 tiers), 20 rows per tier, 80 rows total — inside the 15–20/tier range,
and a bounded, one-sitting task. Sampled deterministically with `seed=42`
(matching the project's existing convention — see `phase_a_generate.py`),
shuffled across strata so tier and source aren't guessable from row order.
Regenerate with `python phase_b_prepare_sample.py`.

## After Labeling

Join `hand_label_sample_BLIND.csv` (with `hand_verdict` filled in) back to
`hand_label_sample_KEY.csv` on `row_id` to reveal each row's true tier.
Two outcomes, both reportable:

- **Verdicts agree with tier design** (correct→correct, the two wrong
  tiers→wrong, off_topic→wrong) — strengthens the auto-flag lower-bound
  read; §5/§6 of the writeup can cite this as independent confirmation.
- **Verdicts disagree in some direction** — e.g. some `minimal_wrong` rows
  hand-labeled `correct` (a still-true flip or silent no-op, the exact
  failure mode `phase_c_auto.py`'s docstring warns about) — that is itself
  a finding, not a failure. Report the disagreement rate and where it
  concentrates; it goes in the writeup as a real result.

Do not discard disagreements to make the story cleaner.
