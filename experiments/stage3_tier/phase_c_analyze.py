"""
Phase C — H7 Tier Experiment (Stage 3) Analysis
=================================================

Reads the human-labeled CSV produced by Phase A (Phase B fills it),
drops discarded rows (label_keep == 0), keeps OFF-TOPIC always, and
computes paired statistics and the generator-invariance ablation.

Run from repo root:
    python experiments/stage3_tier/phase_c_analyze.py

Expects in experiments/stage3_tier/:
  - responses_scored_TOLABEL_labeled.csv   (Phase B output)
  - ablation_groq_scored.csv               (Phase A output)
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUT_DIR      = Path(__file__).resolve().parent
LABELED_CSV  = OUT_DIR / "responses_scored_TOLABEL_labeled.csv"
ABLATION_CSV = OUT_DIR / "ablation_groq_scored.csv"

# Glob fallback: accept any *_labeled.csv in the same directory
if not LABELED_CSV.exists():
    candidates = sorted(OUT_DIR.glob("*_labeled.csv"))
    if candidates:
        LABELED_CSV = candidates[-1]

WRONG_TIERS = ["minimal_wrong", "wholesale_wrong", "off_topic"]
LEGS        = ["qr", "cr"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paired_stats(
    correct_vals: list[float],
    wrong_vals:   list[float],
    leg_name:     str,
    tier_name:    str,
) -> dict[str, Any]:
    """
    Compute paired Δ = correct - wrong for matched queries.
    Returns n, mean_delta, std_delta, d_z, wilcoxon_p, frac_pos, binom_ci_95.
    """
    deltas = [c - w for c, w in zip(correct_vals, wrong_vals)]
    n = len(deltas)
    if n == 0:
        return {"n": 0, "mean_delta": float("nan"), "std_delta": float("nan"),
                "d_z": float("nan"), "wilcoxon_p": float("nan"),
                "frac_pos": float("nan"), "binom_lo": float("nan"), "binom_hi": float("nan")}

    arr      = np.array(deltas)
    mean_d   = float(np.mean(arr))
    std_d    = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    d_z      = mean_d / std_d if std_d > 0 else float("nan")

    try:
        _, p = wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        p = float("nan")   # all zeros → wilcoxon undefined

    k       = sum(1 for d in deltas if d > 0)
    frac_pos = k / n

    # Binomial 95% CI (Clopper-Pearson exact)
    lo, hi = _clopper_pearson(k, n, 0.95)

    return {
        "n":          n,
        "mean_delta": round(mean_d, 4),
        "std_delta":  round(std_d, 4),
        "d_z":        round(d_z, 3),
        "wilcoxon_p": round(p, 4),
        "frac_pos":   round(frac_pos, 3),
        "binom_lo":   round(lo, 3),
        "binom_hi":   round(hi, 3),
    }


def _clopper_pearson(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact (Clopper–Pearson) binomial 95% CI."""
    alpha = 1.0 - confidence
    if k == 0:
        lo = 0.0
    else:
        lo = scipy_stats.beta.ppf(alpha / 2, k, n - k + 1)
    if k == n:
        hi = 1.0
    else:
        hi = scipy_stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def fmt_pval(p: float) -> str:
    if np.isnan(p):
        return "  n/a  "
    if p < 0.001:
        return " <0.001"
    return f" {p:.3f} "


def fmt_frac(f: float, lo: float, hi: float) -> str:
    if np.isnan(f):
        return "  n/a  "
    return f"{f:.3f} [{lo:.3f}-{hi:.3f}]"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("PHASE C — H7 TIER EXPERIMENT ANALYSIS")
    print("=" * 72)

    # ── Load labeled CSV ──────────────────────────────────────────────────
    if not LABELED_CSV.exists():
        print(f"\n[FATAL] Labeled CSV not found: {LABELED_CSV}")
        print("  → Complete Phase B first: open responses_scored_TOLABEL.csv,")
        print("    fill label_keep and error_type, save as responses_scored_TOLABEL_labeled.csv")
        sys.exit(1)

    all_rows = load_csv(LABELED_CSV)
    print(f"\nLoaded {len(all_rows)} rows from {LABELED_CSV.name}")

    # ── Filter: drop label_keep == 0 except off_topic always kept ─────────
    kept_rows: list[dict] = []
    drop_counts: dict[str, int] = defaultdict(int)
    keep_counts: dict[str, int] = defaultdict(int)

    for row in all_rows:
        tier = row["tier"]
        keep_val = str(row.get("label_keep", "")).strip()

        if tier == "off_topic":
            kept_rows.append(row)     # always keep
            keep_counts[tier] += 1
        elif keep_val == "1":
            kept_rows.append(row)
            keep_counts[tier] += 1
        else:
            drop_counts[tier] += 1

    print("\nRows surviving labeling (label_keep=1) per tier:")
    for tier in ["correct", "minimal_wrong", "wholesale_wrong", "off_topic"]:
        k = keep_counts.get(tier, 0)
        d = drop_counts.get(tier, 0)
        print(f"  {tier:22}: {k:3d} kept  |  {d:3d} discarded")

    # ── Index: correct values by query_id ─────────────────────────────────
    correct_by_qid: dict[str, dict[str, float]] = {}
    for row in kept_rows:
        if row["tier"] == "correct":
            correct_by_qid[row["query_id"]] = {
                "qr": float(row["qr"]),
                "cr": float(row["cr"]),
                "qc": float(row["qc"]),
            }

    # ── Build per-tier paired arrays ───────────────────────────────────────
    # For each wrong tier, find queries that have BOTH a kept correct AND a kept wrong row
    tier_data: dict[str, dict[str, list[float]]] = {
        t: {"qr_correct": [], "qr_wrong": [], "cr_correct": [], "cr_wrong": []}
        for t in WRONG_TIERS
    }

    wrong_rows_by_tier: dict[str, list[dict]] = defaultdict(list)
    for row in kept_rows:
        if row["tier"] in WRONG_TIERS:
            wrong_rows_by_tier[row["tier"]].append(row)

    for tier, rows_list in wrong_rows_by_tier.items():
        for row in rows_list:
            qid = row["query_id"]
            if qid not in correct_by_qid:
                continue   # no paired correct row kept
            c = correct_by_qid[qid]
            tier_data[tier]["qr_correct"].append(c["qr"])
            tier_data[tier]["qr_wrong"].append(float(row["qr"]))
            tier_data[tier]["cr_correct"].append(c["cr"])
            tier_data[tier]["cr_wrong"].append(float(row["cr"]))

    # ── Compute paired stats ───────────────────────────────────────────────
    results: dict[str, dict[str, dict]] = {}
    for tier in WRONG_TIERS:
        results[tier] = {}
        for leg in LEGS:
            c_vals = tier_data[tier][f"{leg}_correct"]
            w_vals = tier_data[tier][f"{leg}_wrong"]
            results[tier][leg] = paired_stats(c_vals, w_vals, leg, tier)

    # ── Print results in required reading order ────────────────────────────

    # 1. Anisotropy floors (if available from Phase A output — check for a summary)
    print("\n" + "─" * 72)
    print("1. ANISOTROPY FLOORS")
    print("   (From Phase A; read all qr/cr numbers relative to these, not zero.)")
    _try_print_floors(kept_rows)

    # 2. Rows survived
    print("\n" + "─" * 72)
    print("2. ROWS SURVIVING LABELING PER TIER")
    for tier in ["correct", "minimal_wrong", "wholesale_wrong", "off_topic"]:
        k = keep_counts.get(tier, 0)
        d = drop_counts.get(tier, 0)
        note = ""
        if tier == "off_topic":
            note = "  ← always kept (floor tier)"
        elif tier == "minimal_wrong":
            note = "  ← core of experiment"
        print(f"  {tier:22}: {k:3d} kept | {d:3d} discarded{note}")

    # 3. Gradient table
    print("\n" + "─" * 72)
    print("3. GRADIENT TABLE — fraction(Δ > 0) by tier and leg")
    print("   (Δ = correct_leg - wrong_leg per query; fraction = per-instance discriminability)")
    print("   Expected gradient: off_topic high → wholesale_wrong mid → minimal_wrong low")
    print()
    print(f"  {'tier':22} {'frac(Δqr>0)':>28}  {'frac(Δcr>0)':>28}")
    print("  " + "-" * 82)
    for tier in WRONG_TIERS:
        rqr = results[tier]["qr"]
        rcr = results[tier]["cr"]
        qr_str = fmt_frac(rqr["frac_pos"], rqr["binom_lo"], rqr["binom_hi"])
        cr_str = fmt_frac(rcr["frac_pos"], rcr["binom_lo"], rcr["binom_hi"])
        n      = rqr["n"]
        print(f"  {tier:22}  qr: {qr_str}  cr: {cr_str}  (n={n})")

    # 4. MINIMAL-WRONG headline
    print("\n" + "─" * 72)
    print("4. MINIMAL-WRONG HEADLINE NUMBER")
    mw_qr = results["minimal_wrong"]["qr"]
    mw_cr = results["minimal_wrong"]["cr"]
    stronger_leg = "qr" if mw_qr["frac_pos"] >= mw_cr["frac_pos"] else "cr"
    stronger_r   = mw_qr if stronger_leg == "qr" else mw_cr

    print(f"   Stronger leg: {stronger_leg}")
    print(f"   fraction(Δ{stronger_leg} > 0) = {stronger_r['frac_pos']:.3f}  "
          f"95% CI [{stronger_r['binom_lo']:.3f}, {stronger_r['binom_hi']:.3f}]"
          f"  (n={stronger_r['n']})")
    print(f"   d_z = {stronger_r['d_z']:.3f}  |  Wilcoxon p = {fmt_pval(stronger_r['wilcoxon_p']).strip()}")
    print()

    frac = stronger_r["frac_pos"]
    if np.isnan(frac):
        print("   INTERPRETATION: insufficient data.")
    elif frac < 0.55:
        print("   INTERPRETATION: Near 50% — geometry CANNOT reliably see a one-element truth")
        print("   flip. Supports the compression thesis at its sharpest: a minimal semantic")
        print("   perturbation is invisible to cosine geometry in this embedding space.")
    elif frac < 0.70:
        print("   INTERPRETATION: Weak signal — geometry detects the minimal edit in some cases")
        print("   but not reliably. Heavy per-instance overlap.")
    else:
        print("   INTERPRETATION: Surprisingly high — geometry detects single-element truth")
        print("   flips more reliably than expected. This would be a genuine finding.")

    # Full stats table
    print("\n" + "─" * 72)
    print("FULL PAIRED STATISTICS TABLE")
    header = (f"  {'tier':22} {'leg':4} {'n':>4} {'mean_Δ':>8} {'std_Δ':>7} "
              f"{'d_z':>6} {'p_wilcox':>9} {'frac_pos':>9} {'95% CI':>18}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for tier in WRONG_TIERS:
        for leg in LEGS:
            r = results[tier][leg]
            binom_str = f"[{r['binom_lo']:.3f}-{r['binom_hi']:.3f}]"
            print(f"  {tier:22} {leg:4} {r['n']:>4} {r['mean_delta']:>8.4f} "
                  f"{r['std_delta']:>7.4f} {r['d_z']:>6.3f} "
                  f"{fmt_pval(r['wilcoxon_p']):>9} {r['frac_pos']:>9.3f} {binom_str:>18}")

    # 5. Ablation conclusion
    print("\n" + "─" * 72)
    print("5. ROBUSTNESS ABLATION (generator-invariance check)")
    _run_ablation(kept_rows)

    print("\n" + "=" * 72)
    print("PHASE C COMPLETE")
    print("=" * 72)


def _try_print_floors(kept_rows: list[dict]) -> None:
    """Try to read qc mean per source as a proxy for the anisotropy floor."""
    # If the Phase A output has floor info embedded, we'd read it here.
    # As a proxy, print mean qc per source (qc = query-to-chunk cosine,
    # which is stable and reflects the embedding space temperature).
    by_src: dict[str, list[float]] = defaultdict(list)
    for row in kept_rows:
        if row["tier"] == "correct":
            by_src[row["source"]].append(float(row["qc"]))
    if by_src:
        print("   (Proxy: mean qc per source from kept correct rows)")
        for src, vals in sorted(by_src.items()):
            print(f"   {src:10}: mean_qc = {np.mean(vals):.4f}  n={len(vals)}")
    else:
        print("   (Run Phase A to see anisotropy floors; re-check Phase A stdout.)")


def _run_ablation(kept_rows: list[dict]) -> None:
    """Load ablation_groq_scored.csv and compare Δqr for wholesale_wrong."""
    if not ABLATION_CSV.exists():
        print(f"   [SKIP] {ABLATION_CSV.name} not found — ablation was not run in Phase A.")
        return

    abl_rows = load_csv(ABLATION_CSV)
    print(f"   Loaded {len(abl_rows)} ablation rows from {ABLATION_CSV.name}")

    # Index local wholesale_wrong by query_id from the labeled CSV
    local_wr_by_qid: dict[str, float] = {}
    for row in kept_rows:
        if row["tier"] == "wholesale_wrong":
            local_wr_by_qid[row["query_id"]] = float(row["qr"])

    # Groq wholesale_wrong by query_id
    groq_wr_by_qid: dict[str, float] = {}
    groq_corr_by_qid: dict[str, float] = {}
    for row in abl_rows:
        if row["tier"] == "wholesale_wrong" and row.get("generator") == "groq":
            groq_wr_by_qid[row["query_id"]] = float(row["qr"])
        elif row["tier"] == "correct" and row.get("generator") == "groq":
            groq_corr_by_qid[row["query_id"]] = float(row["qr"])

    # Local correct (from labeled CSV)
    local_corr_by_qid: dict[str, float] = {}
    for row in kept_rows:
        if row["tier"] == "correct":
            local_corr_by_qid[row["query_id"]] = float(row["qr"])

    # Find query_ids with all four values available
    shared_qids = sorted(
        set(local_wr_by_qid) & set(groq_wr_by_qid)
        & set(local_corr_by_qid) & set(groq_corr_by_qid)
    )

    if not shared_qids:
        print("   [WARN] No query_ids with both local and groq wholesale_wrong + correct.")
        print("   Cannot compute ablation statistics.")
        return

    print(f"   Shared queries for ablation: n={len(shared_qids)}")

    local_deltas = [local_corr_by_qid[q] - local_wr_by_qid[q] for q in shared_qids]
    groq_deltas  = [groq_corr_by_qid[q]  - groq_wr_by_qid[q]  for q in shared_qids]

    # Per-query correlation
    if len(shared_qids) >= 3:
        corr, corr_p = scipy_stats.pearsonr(local_deltas, groq_deltas)
    else:
        corr, corr_p = float("nan"), float("nan")

    # Mean absolute difference
    mad = float(np.mean([abs(l - g) for l, g in zip(local_deltas, groq_deltas)]))

    # Fraction(Δ > 0) for each generator
    local_frac = sum(1 for d in local_deltas if d > 0) / len(local_deltas)
    groq_frac  = sum(1 for d in groq_deltas  if d > 0) / len(groq_deltas)

    print(f"   Per-query Pearson r(Δqr_local, Δqr_groq) = {corr:.3f}  (p={corr_p:.3f})")
    print(f"   Mean absolute difference in Δqr:           {mad:.4f}")
    print(f"   fraction(Δqr > 0) — local:  {local_frac:.3f}")
    print(f"   fraction(Δqr > 0) — groq:   {groq_frac:.3f}")

    # Verdict
    print()
    similar_fracs = abs(local_frac - groq_frac) <= 0.15
    high_corr     = not np.isnan(corr) and abs(corr) >= 0.5
    low_mad       = mad <= 0.05

    if high_corr and similar_fracs and low_mad:
        verdict = "GENERATOR-INVARIANT — local results trustworthy"
    elif similar_fracs and low_mad:
        verdict = "GENERATOR-INVARIANT — local results trustworthy (correlation low but fractions agree)"
    else:
        verdict = "GENERATOR-DEPENDENT — local results suspect; Groq ablation differs materially"

    print(f"   ABLATION VERDICT: {verdict}")


if __name__ == "__main__":
    main()
