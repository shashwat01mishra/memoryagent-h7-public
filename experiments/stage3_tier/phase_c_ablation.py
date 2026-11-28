"""
Generator-invariance ablation analysis.

Question: is the wholesale_wrong separation (correct vs confidently-wrong)
a property of the GEOMETRY, or an artifact of Qwen-7B's specific writing
style? Compares the same ~15 queries scored under two generators:
  - Qwen 2.5 7B, local  (from responses_scored_TOLABEL.csv)
  - Llama-3.3-70B, Groq (from ablation_groq_scored.csv)

minimal_wrong is NOT re-run here on purpose: it's a text-edit of the
correct answer, not free generation, so the a-priori argument is it's
already generator-independent by construction (U+TS vs U-TS sit close
in embedding space regardless of who wrote the surrounding sentence).
This ablation targets the one tier where generation quality could
actually matter: from-scratch confidently-wrong writing.

Usage:
  python phase_c_ablation.py responses_scored_TOLABEL.csv ablation_groq_scored.csv
"""
import sys
import csv


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_table(rows, tier_filter, generator_filter=None):
    table = {}
    for r in rows:
        if r.get("tier") != tier_filter:
            continue
        if generator_filter is not None and r.get("generator", "local") != generator_filter:
            continue
        try:
            qr = float(r["qr"])
            cr = float(r["cr"])
        except (ValueError, KeyError, TypeError):
            continue
        key = (r.get("source"), r.get("query_id"))
        table[key] = {"qr": qr, "cr": cr}
    return table


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    denom = (vx * vy) ** 0.5
    return cov / denom if denom else float("nan")


def main(main_path, ablation_path):
    main_rows = load(main_path)
    abl_rows = load(ablation_path)

    print(f"Loaded {len(main_rows)} rows from {main_path}")
    print(f"Loaded {len(abl_rows)} rows from {ablation_path}\n")

    local_correct = build_table(main_rows, "correct")
    local_wrong = build_table(main_rows, "wholesale_wrong")

    has_gen_col = any("generator" in r for r in abl_rows)
    if has_gen_col:
        groq_correct = build_table(abl_rows, "correct", generator_filter="groq")
        groq_wrong = build_table(abl_rows, "wholesale_wrong", generator_filter="groq")
    else:
        groq_correct = build_table(abl_rows, "correct")
        groq_wrong = build_table(abl_rows, "wholesale_wrong")

    subset_keys = sorted(set(groq_correct) & set(groq_wrong))
    print(f"Ablation subset (Groq side): {len(subset_keys)} queries\n")

    if not subset_keys:
        print("ERROR: no matching (source, query_id) pairs found in the ablation file for")
        print("both 'correct' and 'wholesale_wrong' tiers. Check column names ('source',")
        print("'query_id', 'tier') and values match between the two CSVs.")
        return

    paired = []
    missing = 0
    for key in subset_keys:
        if key not in local_correct or key not in local_wrong:
            missing += 1
            continue
        d_qwen_qr = local_correct[key]["qr"] - local_wrong[key]["qr"]
        d_qwen_cr = local_correct[key]["cr"] - local_wrong[key]["cr"]
        d_groq_qr = groq_correct[key]["qr"] - groq_wrong[key]["qr"]
        d_groq_cr = groq_correct[key]["cr"] - groq_wrong[key]["cr"]
        paired.append((key, d_qwen_qr, d_qwen_cr, d_groq_qr, d_groq_cr))

    if missing:
        print(f"NOTE: {missing} ablation queries had no matching local row and were skipped.\n")

    n = len(paired)
    if n == 0:
        print("ERROR: zero fully-matched pairs. Cannot compare generators.")
        return
    print(f"Matched pairs across both generators: {n}\n")

    def summarize(leg_idx, label):
        vals_qwen = [r[1 if leg_idx == "qr" else 2] for r in paired]
        vals_groq = [r[3 if leg_idx == "qr" else 4] for r in paired]
        frac_qwen = sum(1 for v in vals_qwen if v > 0) / n
        frac_groq = sum(1 for v in vals_groq if v > 0) / n
        mean_qwen = sum(vals_qwen) / n
        mean_groq = sum(vals_groq) / n
        corr = pearson(vals_qwen, vals_groq)
        mad = sum(abs(a - b) for a, b in zip(vals_qwen, vals_groq)) / n
        print(f"--- {label} (wholesale_wrong, Δ = correct - wrong) ---")
        print(f"  Qwen-7B-local : mean Δ={mean_qwen:.4f}   fraction(Δ>0)={frac_qwen:.2f}")
        print(f"  Llama-70B-Groq: mean Δ={mean_groq:.4f}   fraction(Δ>0)={frac_groq:.2f}")
        print(f"  cross-generator correlation of Δ (same queries, both generators): r={corr:.3f}")
        print(f"  mean absolute difference in Δ between generators: {mad:.4f}\n")
        return frac_qwen, frac_groq, corr

    print("=" * 72)
    print("GENERATOR-INVARIANCE ABLATION — wholesale_wrong only")
    print("(minimal_wrong is a constrained text-edit, not free generation — not re-run")
    print(" here; a-priori it should already be generator-independent by construction)")
    print("=" * 72 + "\n")

    fq_qr, fg_qr, r_qr = summarize("qr", "qr leg")
    fq_cr, fg_cr, r_cr = summarize("cr", "cr leg")

    print("=" * 72)
    print("VERDICT")
    print("=" * 72)
    close_qr = abs(fq_qr - fg_qr) <= 0.15
    close_cr = abs(fq_cr - fg_cr) <= 0.15

    if close_qr and close_cr:
        print("GENERATOR-INVARIANT (by magnitude) — fraction(Δ>0) is similar between")
        print("Qwen-7B-local and Llama-70B-Groq on wholesale_wrong. The effect looks like")
        print("a property of the embedding geometry, not an artifact of Qwen's writing style.")
        print("Local Qwen numbers for this tier can be trusted.")
    else:
        print("GENERATOR-DEPENDENT (by magnitude) — fraction(Δ>0) differs meaningfully")
        print("between generators on wholesale_wrong. Treat the local Qwen wholesale_wrong")
        print("numbers with caution; part of the effect may be Qwen-specific rather than")
        print("purely geometric. Does not affect minimal_wrong (not re-run; different")
        print("argument for invariance — see note above).")

    print(f"\nCorrelation of per-query Δ across generators: qr r={r_qr:.2f}, cr r={r_cr:.2f}")
    print("(high r = both generators agree on WHICH queries show separation, not just the")
    print(f" average level. n={n} is small — read this as directional, not a precise figure.)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python phase_c_ablation.py responses_scored_TOLABEL.csv ablation_groq_scored.csv")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
