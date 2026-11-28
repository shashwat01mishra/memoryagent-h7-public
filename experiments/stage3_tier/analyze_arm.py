"""
r / CI / LOO analysis for one arm, or a paired-bootstrap Δr comparison
between two arms, per PREREGISTRATION.md (Revision 2, "Statistics" section).

Reuses `load`, `build_table`, `pearson` from phase_c_ablation.py unmodified —
the point estimates this script reports for a single arm are guaranteed to
match what `phase_c_ablation.py` itself would print if pointed at that arm's
two CSVs. This script adds what phase_c_ablation.py does not compute:
bootstrap CI, a Fisher-z cross-check, leave-one-out stability, and (for a
two-arm comparison) the paired-bootstrap Δr test for dependent correlations
described in PREREGISTRATION.md.

Standalone (single arm — this is what Arm 0 uses):
    python analyze_arm.py 0

Comparison (for Arm A / Arm B once they exist — not used yet):
    python analyze_arm.py A --vs 0

Reads only. Never writes to any CSV.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paraphrase_common import ARM_PATHS
from phase_c_ablation import load, build_table, pearson  # unmodified — imported, not retyped

B_RESAMPLES = 10_000
SEED = 42
LOO_FLAG_THRESHOLD = 0.10


def matched_deltas(local_csv: Path, groq_csv: Path) -> dict:
    """Mirrors phase_c_ablation.py's main(): pairs (source, query_id) present
    in both generators' correct AND wholesale_wrong tiers, returns per-key Δ
    arrays for cr and qr, both generators, plus the ordered key list."""
    local_rows = load(local_csv)
    groq_rows = load(groq_csv)

    local_correct = build_table(local_rows, "correct")
    local_wrong = build_table(local_rows, "wholesale_wrong")
    groq_correct = build_table(groq_rows, "correct")
    groq_wrong = build_table(groq_rows, "wholesale_wrong")

    subset_keys = sorted(set(groq_correct) & set(groq_wrong))
    keys = []
    d_local_qr, d_local_cr, d_groq_qr, d_groq_cr = [], [], [], []
    for key in subset_keys:
        if key not in local_correct or key not in local_wrong:
            continue
        keys.append(key)
        d_local_qr.append(local_correct[key]["qr"] - local_wrong[key]["qr"])
        d_local_cr.append(local_correct[key]["cr"] - local_wrong[key]["cr"])
        d_groq_qr.append(groq_correct[key]["qr"] - groq_wrong[key]["qr"])
        d_groq_cr.append(groq_correct[key]["cr"] - groq_wrong[key]["cr"])

    return {
        "keys": keys,
        "n": len(keys),
        "n_local_rows": len(local_rows), "n_groq_rows": len(groq_rows),
        "d_local_qr": np.array(d_local_qr), "d_local_cr": np.array(d_local_cr),
        "d_groq_qr": np.array(d_groq_qr), "d_groq_cr": np.array(d_groq_cr),
    }


def bootstrap_ci_r(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, b: int = B_RESAMPLES) -> dict:
    n = len(x)
    r_point = pearson(x, y)
    boots = np.empty(b)
    n_nan = 0
    for i in range(b):
        idx = rng.integers(0, n, size=n)
        r = pearson(x[idx], y[idx])
        if np.isnan(r):
            n_nan += 1
            boots[i] = np.nan
        else:
            boots[i] = r
    valid = boots[~np.isnan(boots)]
    lo, hi = (float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))) if len(valid) else (float("nan"), float("nan"))
    return {"r_point": r_point, "ci_lo": lo, "ci_hi": hi, "n_degenerate_resamples": n_nan, "n_valid_resamples": len(valid)}


def fisher_z_ci(r: float, n: int) -> tuple[float, float]:
    if n <= 3 or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return float(lo), float(hi)


def leave_one_out(x: np.ndarray, y: np.ndarray, keys: list) -> dict:
    n = len(x)
    r_full = pearson(x, y)
    loo = np.empty(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        loo[i] = pearson(x[mask], y[mask])
    influential = [
        (keys[i], float(loo[i]), float(loo[i] - r_full))
        for i in range(n) if abs(loo[i] - r_full) > LOO_FLAG_THRESHOLD
    ]
    return {
        "r_full": r_full, "loo_min": float(np.min(loo)), "loo_max": float(np.max(loo)),
        "influential": sorted(influential, key=lambda t: -abs(t[2])),
    }


def analyze_single(arm: str) -> None:
    local_csv, groq_csv = ARM_PATHS[arm]["local"], ARM_PATHS[arm]["groq"]
    if not local_csv.exists() or not groq_csv.exists():
        print(f"[FATAL] Arm {arm} CSVs not found: {local_csv.name}, {groq_csv.name}")
        sys.exit(1)

    d = matched_deltas(local_csv, groq_csv)
    n = d["n"]
    print("=" * 72)
    print(f"ARM {arm} — standalone r / CI / LOO analysis")
    print("=" * 72)
    print(f"  Local rows: {d['n_local_rows']}  |  Groq rows: {d['n_groq_rows']}")
    print(f"  Matched (source, query_id) pairs present in both generators' correct AND wholesale_wrong: n={n}")

    rng = np.random.default_rng(SEED)
    for leg, x_key, y_key in [("cr", "d_local_cr", "d_groq_cr"), ("qr", "d_local_qr", "d_groq_qr")]:
        x, y = d[x_key], d[y_key]
        print(f"\n--- {leg} leg ---")
        boot = bootstrap_ci_r(x, y, rng)
        print(f"  r = {boot['r_point']:.4f}")
        print(f"  bootstrap 95% CI (percentile, B={B_RESAMPLES}, seed={SEED}): "
              f"[{boot['ci_lo']:.4f}, {boot['ci_hi']:.4f}]"
              f"  ({boot['n_degenerate_resamples']} degenerate resamples excluded)")
        fz_lo, fz_hi = fisher_z_ci(boot["r_point"], n)
        print(f"  Fisher-z 95% CI (classical cross-check): [{fz_lo:.4f}, {fz_hi:.4f}]")

        loo = leave_one_out(x, y, d["keys"])
        print(f"  LOO range: [{loo['loo_min']:.4f}, {loo['loo_max']:.4f}]  (full r={loo['r_full']:.4f})")
        if loo["influential"]:
            print(f"  Influential queries (|Δr| > {LOO_FLAG_THRESHOLD} on removal):")
            for key, loo_r, delta in loo["influential"]:
                print(f"    {key}: r_without = {loo_r:.4f}  (Δ={delta:+.4f})")
        else:
            print(f"  No single query moves r by more than {LOO_FLAG_THRESHOLD} on removal.")


def paired_bootstrap_delta(arm_x: str, arm_ref: str) -> None:
    """Paired bootstrap Δr for two arms sharing the same query pool
    (PREREGISTRATION.md, dependent-correlations method). Restricts to keys
    matched in BOTH arms' own matched-pair sets."""
    dx = matched_deltas(ARM_PATHS[arm_x]["local"], ARM_PATHS[arm_x]["groq"])
    dr = matched_deltas(ARM_PATHS[arm_ref]["local"], ARM_PATHS[arm_ref]["groq"])

    common_keys = sorted(set(dx["keys"]) & set(dr["keys"]))
    n = len(common_keys)
    print("=" * 72)
    print(f"ARM {arm_x} vs ARM {arm_ref} — paired bootstrap Δr")
    print("=" * 72)
    print(f"  Arm {arm_x} matched n={dx['n']}  |  Arm {arm_ref} matched n={dr['n']}  |  Intersection n={n}")

    def reindex(d, keys):
        idx_of = {k: i for i, k in enumerate(d["keys"])}
        idx = [idx_of[k] for k in keys]
        return {leg: d[leg][idx] for leg in ["d_local_qr", "d_local_cr", "d_groq_qr", "d_groq_cr"]}

    x_data = reindex(dx, common_keys)
    ref_data = reindex(dr, common_keys)

    rng = np.random.default_rng(SEED)
    for leg, lk, gk in [("cr", "d_local_cr", "d_groq_cr"), ("qr", "d_local_qr", "d_groq_qr")]:
        r_x = pearson(x_data[lk], x_data[gk])
        r_ref = pearson(ref_data[lk], ref_data[gk])
        delta_point = r_x - r_ref

        deltas = np.empty(B_RESAMPLES)
        for i in range(B_RESAMPLES):
            idx = rng.integers(0, n, size=n)
            r_x_b = pearson(x_data[lk][idx], x_data[gk][idx])
            r_ref_b = pearson(ref_data[lk][idx], ref_data[gk][idx])
            deltas[i] = r_x_b - r_ref_b
        valid = deltas[~np.isnan(deltas)]
        lo, hi = np.percentile(valid, 2.5), np.percentile(valid, 97.5)
        p = 2 * min(np.mean(valid <= 0), np.mean(valid >= 0))

        print(f"\n--- {leg} leg ---")
        print(f"  r_{arm_x}={r_x:.4f}  r_{arm_ref}={r_ref:.4f}  Δr={delta_point:+.4f}")
        print(f"  paired bootstrap 95% CI on Δr: [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}  (B={B_RESAMPLES})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["0", "A", "B"])
    ap.add_argument("--vs", choices=["0", "A", "B"], default=None,
                     help="Compare against this arm using the paired bootstrap (dependent correlations).")
    args = ap.parse_args()

    if args.vs:
        paired_bootstrap_delta(args.arm, args.vs)
    else:
        analyze_single(args.arm)


if __name__ == "__main__":
    main()
