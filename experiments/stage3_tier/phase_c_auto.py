"""
Phase C (auto/no-label variant) — paired analysis without hand labels.

Runs the SAME analysis under two row filters, side by side:
  [ALL]        every row (pipeline sanity check; contaminated)
  [AUTO-CLEAN] auto_flag == False only (drops gross non-localized edits)

WARNING baked into the output: auto_flag does NOT catch silent no-ops
("no change detected") or flips that left the sentence still-true. Those
pass this filter and pull minimal_wrong toward 50% in the CONSERVATIVE
direction. So AUTO-CLEAN is a LOWER BOUND on the true effect. Hand-labeling
can only sharpen it. Do not report the final number off this alone.

Metric per (tier, leg):
  Delta = value(correct) - value(wrong), paired by query_id within source.
  Reports: n, mean(Delta), Cohen's d_z, fraction(Delta>0) + binomial 95% CI,
  and a two-sided sign-test p-value.

Usage:
  python phase_c_auto.py responses_scored_TOLABEL.csv
"""
import sys, csv, math
from collections import defaultdict

WRONG_TIERS = ["minimal_wrong", "wholesale_wrong", "off_topic"]
LEGS = ["qr", "cr"]

def as_bool(v):
    return str(v).strip().lower() in ("true", "1", "yes")

def cohens_dz(diffs):
    n = len(diffs)
    if n < 2: return float("nan"), (float("nan") if not diffs else diffs[0]), n
    m = sum(diffs) / n
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    sd = var ** 0.5
    return (m / sd if sd else float("nan")), m, n

def frac_pos_ci(diffs):
    n = len(diffs)
    if n == 0: return float("nan"), (float("nan"), float("nan")), n
    k = sum(1 for d in diffs if d > 0)
    p = k / n
    # Wilson 95% CI
    z = 1.96
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denom
    half = (z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / denom
    return p, (max(0, centre-half), min(1, centre+half)), n

def sign_test_p(diffs):
    # two-sided exact binomial vs p=0.5, ignoring exact zeros
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0: return float("nan")
    k = sum(1 for d in nz if d > 0)
    # p-value = 2 * P(X >= max(k, n-k)) under Binom(n, 0.5), capped at 1
    from math import comb
    kk = max(k, n - k)
    tail = sum(comb(n, i) for i in range(kk, n + 1)) / (2 ** n)
    return min(1.0, 2 * tail)

def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows

def build_pairs(rows, row_ok):
    # key: (source, query_id) -> {tier: {"qr":.., "cr":..}}
    table = defaultdict(dict)
    for r in rows:
        tier = r["tier"]
        key = (r["source"], r["query_id"])
        try:
            vals = {"qr": float(r["qr"]), "cr": float(r["cr"])}
        except ValueError:
            continue
        # correct is always kept; wrong tiers must pass row_ok
        if tier == "correct" or tier == "off_topic" or row_ok(r):
            table[key][tier] = vals
    return table

def analyze(table, label):
    print("=" * 74)
    print(f"  {label}")
    print("=" * 74)
    print(f"  {'tier':16} {'leg':4} {'n':>4} {'meanD':>8} {'d_z':>7} {'frac>0':>7} {'95% CI':>16} {'sign p':>9}")
    for tier in WRONG_TIERS:
        for leg in LEGS:
            diffs = []
            for key, tiers in table.items():
                if "correct" in tiers and tier in tiers:
                    diffs.append(tiers["correct"][leg] - tiers[tier][leg])
            dz, meanD, n = cohens_dz(diffs)
            fp, (lo, hi), _ = frac_pos_ci(diffs)
            p = sign_test_p(diffs)
            print(f"  {tier:16} {leg:4} {n:>4} {meanD:>8.4f} {dz:>7.3f} {fp:>7.2f} {('['+format(lo,'.2f')+','+format(hi,'.2f')+']'):>16} {p:>9.4f}")
    print()

def main(path):
    rows = load(path)
    print(f"\nLoaded {len(rows)} rows from {path}\n")
    # sanity: qc invariance across tiers per query
    qc = defaultdict(dict)
    for r in rows:
        try: qc[(r['source'], r['query_id'])][r['tier']] = round(float(r['qc']), 4)
        except: pass
    bad = sum(1 for k, t in qc.items() if len(set(t.values())) > 1)
    print(f"qc-invariance check: {bad} queries with non-identical qc across tiers "
          f"({'OK' if bad == 0 else 'PROBLEM'})\n")

    analyze(build_pairs(rows, lambda r: True), "[ALL ROWS]  pipeline sanity — contaminated, do not report")
    analyze(build_pairs(rows, lambda r: not as_bool(r.get("auto_flag", "False"))),
            "[AUTO-CLEAN]  auto_flag==False — LOWER BOUND (misses silent no-ops & still-true flips)")

    print("READING NOTES:")
    print("  - Expect monotonic frac>0: minimal_wrong (low, near 0.50) < wholesale_wrong (mid) < off_topic (~0.99).")
    print("  - minimal_wrong frac>0 near 0.50 = geometry cannot see a one-element truth flip. THE result.")
    print("  - AUTO-CLEAN is a lower bound: hand-labeling removes still-true 'wrong' rows and can only")
    print("    push minimal_wrong further from 0.50 (sharper), not toward it. Sign off only after labeling.")
    print("  - off_topic ~0.99 is the sanity floor; if it's weak, retrieval/embeddings are broken.")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "responses_scored_TOLABEL.csv")
