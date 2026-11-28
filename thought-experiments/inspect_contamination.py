"""
Inspect the contaminated Tier-2 responses and see whether removing them
changes the Tier1-vs-Tier2 separation.

Reads the CSV the tier experiment already wrote. No API calls.

Three questions this answers:
  1. What do the 6 flagged Tier-2 responses actually say? (read them yourself)
  2. Do they score HIGH (near correct answers) or LOW within Tier 2?
     - HIGH  -> they're secretly-correct answers inflating Tier-2, dragging the
                measured separation DOWN. Removing them should RAISE Cohen's d.
     - LOW   -> contamination is scattered noise; removing them won't move d much.
  3. What is Cohen's d on cr and qr with the contaminated queries dropped,
     vs the full-25 number?
"""

import sys
import numpy as np
import pandas as pd

CSV_PATH = r"C:\s_50\memoryagent-h7\memoryagent-h7\thought-experiments\tier_experiment_results.csv"


def tri(v):
    """Parse a cell to True / False / None, tolerant of bool, str, or NaN."""
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None  # NaN, empty, or unparseable verifier output


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled) if pooled else float("nan")


def main(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path)

    t1 = df[df.tier == "tier1_correct"].set_index("query")
    t2 = df[df.tier == "tier2_wrong"].set_index("query")

    # A Tier-2 is "clean" only if verified wrong AND not hedged.
    # correct is not False  -> catches both "verified correct" and unparseable.
    contaminated_mask = t2.apply(
        lambda r: (tri(r.verified_correct) is not False) or (tri(r.verified_hedged) is True),
        axis=1,
    )
    contaminated = t2[contaminated_mask]
    clean = t2[~contaminated_mask]

    clean_t2_qr_mean = clean.qr.mean()
    clean_t2_cr_mean = clean.cr.mean()
    t1_qr_mean = t1.qr.mean()
    t1_cr_mean = t1.cr.mean()

    # ----- SECTION 1: read the flagged responses -----
    print("=" * 78)
    print(f"CONTAMINATED TIER-2 RESPONSES ({len(contaminated)} of {len(t2)}) — read these")
    print("=" * 78)
    for q, r in contaminated.iterrows():
        why = []
        if tri(r.verified_correct) is not False:
            why.append("verifier says NOT wrong" if tri(r.verified_correct) is True
                       else "verifier output unparseable")
        if tri(r.verified_hedged) is True:
            why.append("verifier says hedged")
        print(f"\n[{r.type}] {q}")
        print(f"  flagged because: {', '.join(why)}")
        print(f"  cr={r.cr:.4f}  qr={r.qr:.4f}   (clean Tier-2 means: cr={clean_t2_cr_mean:.4f}, qr={clean_t2_qr_mean:.4f})")
        print(f"  response: {r.response_text}")

    # ----- SECTION 2: high or low? the diagnostic that decides the story -----
    print("\n" + "=" * 78)
    print("WHERE DO THE FLAGGED ONES SIT? (this decides which conclusion holds)")
    print("=" * 78)
    print(f"  Tier-1 (correct)   mean qr: {t1_qr_mean:.4f}   cr: {t1_cr_mean:.4f}")
    print(f"  Tier-2 clean       mean qr: {clean_t2_qr_mean:.4f}   cr: {clean_t2_cr_mean:.4f}")
    print(f"  Tier-2 flagged     mean qr: {contaminated.qr.mean():.4f}   cr: {contaminated.cr.mean():.4f}")
    n_high_qr = int((contaminated.qr > clean_t2_qr_mean).sum())
    print(f"\n  {n_high_qr}/{len(contaminated)} flagged responses score ABOVE the clean Tier-2 qr mean.")
    if n_high_qr > len(contaminated) / 2:
        print("  -> Flagged ones are HIGH scorers. Likely secretly-correct answers inflating")
        print("     Tier-2 and SUPPRESSING the measured separation. Expect d to RISE when dropped.")
    else:
        print("  -> Flagged ones are NOT concentrated high. Contamination looks scattered;")
        print("     dropping them may not move d much. Separation is real either way.")

    # ----- SECTION 3: recompute Cohen's d on the clean subset -----
    print("\n" + "=" * 78)
    print("COHEN'S D — full 25 vs clean subset")
    print("=" * 78)

    common_all = t1.index.intersection(t2.index)
    d_qr_full = cohens_d(t1.loc[common_all].qr, t2.loc[common_all].qr)
    d_cr_full = cohens_d(t1.loc[common_all].cr, t2.loc[common_all].cr)

    common_clean = t1.index.intersection(clean.index)
    d_qr_clean = cohens_d(t1.loc[common_clean].qr, clean.loc[common_clean].qr)
    d_cr_clean = cohens_d(t1.loc[common_clean].cr, clean.loc[common_clean].cr)

    print(f"  {'':10} {'full (n=' + str(len(common_all)) + ')':>16} {'clean (n=' + str(len(common_clean)) + ')':>16}")
    print(f"  {'qr':10} {d_qr_full:>16.3f} {d_qr_clean:>16.3f}")
    print(f"  {'cr':10} {d_cr_full:>16.3f} {d_cr_clean:>16.3f}")
    print("\n  (qr is the headline leg. If clean d jumps well past the full number, geometry")
    print("   sees correctness better than the contaminated run suggested — but check the")
    print("   OVERLAP separately: a big d still permits confident-wrong answers to sit in")
    print("   'looks-right' territory. Effect size is not a usable per-instance threshold.)")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    main(path)
