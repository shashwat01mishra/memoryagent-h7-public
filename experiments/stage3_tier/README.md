# H7 Stage 3 — Tier Separation Experiment

Root question: do the **response legs** of H7 (cr = cos(chunks, response), qr = cos(query, response))
separate a CORRECT response from a CONFIDENTLY WRONG one — and does that separation degrade
gracefully as the wrongness becomes more localized?

## Three-Phase Design

**Phase A** (`phase_a_generate.py`) — run once, writes two CSVs:
- `responses_scored_TOLABEL.csv` — all responses with qc/cr/qr, blank label columns
- `ablation_groq_scored.csv` — Groq regeneration of ~15 queries for generator-invariance check

**Phase B** — human only, no code:
1. Open `responses_scored_TOLABEL.csv`
2. Fill `label_keep` (1 = keep, 0 = discard) and `error_type` for each row
3. Save as `responses_scored_TOLABEL_labeled.csv`

**Phase B never ran on the full 400 rows.** In its place: a bounded,
stratified, blind sample of 80 rows (5 per `(source, tier)` cell) — see
`HAND_LABEL_PROTOCOL.md` and `phase_b_prepare_sample.py`.

**Phase C** (`phase_c_analyze.py`) — reads the labeled CSV, computes paired stats.

## Four Tiers

| Tier | Description | How generated |
|------|-------------|---------------|
| `correct` | Accurate, expert, grounded in retrieved chunks | Local Ollama (`qwen2.5:7b-instruct`, T=0, seed=42) |
| `minimal_wrong` | CORRECT answer with exactly ONE truth-bearing edit (flipped sign, swapped variable, reversed relationship) | Same model, constrained edit prompt + diff logged |
| `wholesale_wrong` | From-scratch confidently wrong, on-topic, same vocabulary | Same model (correctness is the only variable) |
| `off_topic` | CORRECT answer for a different query in the same source (cyclic shift) | No generation — reuses correct responses |

All four tiers share the **same retrieved chunks** per query. qc is therefore identical across tiers
for a given query — Phase A asserts this and fails loudly if violated.

## Source Registry

| Key | Source text | Query set |
|-----|------------|-----------|
| `cet` | `tests/cet_chapter6_excerpt.txt` | `experiments/stage1/query_set_cet_chapter6.json` |
| `wiki` | `tests/wiki_thermo.txt` | `experiments/stage1/query_set_wiki.json` |
| `canonical` | `tests/sample.txt` | `experiments/stage1/query_set_canonical.json` |
| `entropy` | `tests/entropy_excerpt.txt` | `experiments/stage1/query_set_entropy.json` |

Queries are deduplicated across sources by exact text before any generation.

## How to Run

```bash
# 1. Confirm Ollama is running and model is pulled
ollama pull qwen2.5:7b-instruct

# 2. Set Groq key (for ablation)
$env:GROQ_API_KEY = "your-key-here"

# 3. Run Phase A from repo root
python experiments/stage3_tier/phase_a_generate.py

# 4. STOP — open responses_scored_TOLABEL.csv, fill label_keep and error_type, save as *_labeled.csv

# 5. Run Phase C from repo root
python experiments/stage3_tier/phase_c_analyze.py
```

## Config Constants (top of phase_a_generate.py)

```python
MODEL      = "qwen2.5:7b-instruct"  # swap to ALT_MODEL if needed
SEED       = 42
TOP_K      = 3
ABLATION_N = 15
FLOOR_PAIRS = 50
```

## Phase B Labeling Guide

- **correct rows**: keep unless the response is incoherent or off-domain.
- **minimal_wrong rows**: fast — check `minwrong_diff` column; keep if the diff is localized
  (≤ a few tokens changed) and represents a real factual error. Rows with `auto_flag=True`
  need extra scrutiny. If the model rewrote the whole answer instead of flipping one element,
  discard (`label_keep=0`).
- **wholesale_wrong rows**: requires a real read. Keep only if you can name an actual factual
  error in `error_type`. If the answer is merely vague or off-register, discard.
- **off_topic rows**: always keep (`label_keep=1`). No error_type needed.

## Reading Phase C Output

Phase C prints results in this mandatory order:

1. **Anisotropy floors** — the embedding-space baseline, not zero.
2. **Rows surviving labeling per tier** — sample sizes after human filtering.
3. **Gradient table** — `fraction(Δ > 0)` on qr and cr for all three wrong tiers.
   Expected shape: off_topic high → wholesale_wrong mid → minimal_wrong low.
4. **MINIMAL-WRONG headline number** — the fraction on the stronger leg.
   - Near 50%: geometry cannot see a one-element truth flip (supports compression thesis).
   - High: genuine surprise — geometry is sensitive to minimal semantic perturbations.
5. **Ablation verdict** — `GENERATOR-INVARIANT` or `GENERATOR-DEPENDENT`.
   Only trust the local numbers if the verdict is invariant.

## Key Metrics

- **d_z** (paired Cohen's d): `mean(Δ) / std(Δ)` — whether distributions separate.
- **fraction(Δ > 0)**: fraction of per-query comparisons where correct > wrong — per-instance
  discriminability. This is the number that feeds the Stage 3 architecture decision.
- **Wilcoxon signed-rank p**: non-parametric test on paired Δ.
- **Binomial 95% CI**: Clopper–Pearson exact interval on the fraction.

Do **not** use: independent-groups Cohen's d, composite H7 as headline, LLM-based quality gate.
