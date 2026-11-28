"""
Manipulation check for the Arm 0 / Arm A / Arm B prompt-ablation test
(PREREGISTRATION.md, Revision 2). Answers one question per manipulated arm
before any r-value is allowed to be read as evidence about the mechanism:
did the prompt change actually reduce surface overlap between the response
and the chunk text it was conditioned on, relative to Arm 0 (unchanged
prompts, same n=100 pool)?

Arm 0 is now the comparator for everything — the old frozen CSVs
(responses_scored_TOLABEL.csv, ablation_groq_scored.csv) are no longer read
by this script. All three arms already carry overlap columns
(jaccard_vs_context, rouge_l_vs_context, jaccard_vs_best_chunk,
rouge_l_vs_best_chunk), computed by the same paraphrase_common.overlap_metrics
function at generation time — this script only reads and compares them, it
does not recompute anything.

If only Arm 0 exists yet, this script reports Arm 0's own overlap
distribution as a standalone descriptive reference point (no comparison, no
significance test — there is nothing to compare against yet).

Reads only. Never writes to any CSV.

Run from repo root:
    python experiments/stage3_tier/manipulation_check.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from paraphrase_common import ARM_PATHS

TIERS = ["correct", "wholesale_wrong"]
METRICS = ["jaccard_vs_context", "rouge_l_vs_context"]  # primary; best_chunk variants reported as secondary only


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_arm_overlap(arm: str) -> dict[str, list[dict]]:
    local_rows = [r for r in _read_csv(ARM_PATHS[arm]["local"]) if r.get("tier") in TIERS]
    groq_rows = [r for r in _read_csv(ARM_PATHS[arm]["groq"]) if r.get("tier") in TIERS]
    return {"local": local_rows, "groq": groq_rows}


def _floats(rows: list[dict], tier: str, metric: str) -> list[float]:
    return [float(r[metric]) for r in rows if r.get("tier") == tier and r.get(metric) not in (None, "", "nan")]


def _paired(rows_a: list[dict], rows_b: list[dict], tier: str, metric: str) -> tuple[list[float], list[float]]:
    a_by_key = {(r["source"], r["query_id"]): r for r in rows_a if r.get("tier") == tier}
    b_by_key = {(r["source"], r["query_id"]): r for r in rows_b if r.get("tier") == tier}
    common = sorted(set(a_by_key) & set(b_by_key))
    a_vals, b_vals = [], []
    for key in common:
        a, b = a_by_key[key].get(metric), b_by_key[key].get(metric)
        if a in (None, "", "nan") or b in (None, "", "nan"):
            continue
        a_vals.append(float(a))
        b_vals.append(float(b))
    return a_vals, b_vals


def summarize(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    arr = np.array(vals)
    return f"n={len(arr):3d}  median={np.median(arr):.4f}  IQR=[{np.percentile(arr,25):.4f}, {np.percentile(arr,75):.4f}]"


def test_drop(baseline_vals: list[float], arm_vals: list[float], paired_base: list[float], paired_arm: list[float]) -> tuple[str, float | None]:
    """Preregistered test: paired sign test if n>=10 matched pairs, else Mann-Whitney U on full samples.
    Alternative hypothesis: baseline (Arm 0) > arm (overlap dropped in the arm).
    Returns (message, pvalue) — pvalue is None when the test could not be run."""
    n_pairs = len(paired_base)
    if n_pairs >= 10:
        diffs = np.array(paired_base) - np.array(paired_arm)
        n_pos = int(np.sum(diffs > 0))
        n_nonzero = int(np.sum(diffs != 0))
        if n_nonzero == 0:
            return "sign test: all ties, n=0 nonzero diffs — cannot test", None
        res = stats.binomtest(n_pos, n_nonzero, p=0.5, alternative="greater")
        msg = f"paired sign test: {n_pos}/{n_nonzero} pairs show a drop, p={res.pvalue:.4f}  (n_pairs={n_pairs})"
        return msg, float(res.pvalue)
    else:
        if len(baseline_vals) < 3 or len(arm_vals) < 3:
            return f"insufficient data (paired n={n_pairs}, arm0 n={len(baseline_vals)}, arm n={len(arm_vals)})", None
        u, p = stats.mannwhitneyu(baseline_vals, arm_vals, alternative="greater")
        return f"Mann-Whitney U (unpaired, paired n={n_pairs} too small): U={u:.1f}, p={p:.4f}", float(p)


def describe_arm0(arm0: dict[str, list[dict]]) -> None:
    print(f"\n{'='*72}\nARM 0 — unmanipulated reference distribution (no comparison, standalone)\n{'='*72}")
    for generator in ["local", "groq"]:
        rows = arm0[generator]
        if not rows:
            print(f"\n--- {generator}: no data ---")
            continue
        print(f"\n--- {generator} ---")
        for tier in TIERS:
            print(f"  [{tier}]")
            for metric in METRICS + ["jaccard_vs_best_chunk", "rouge_l_vs_best_chunk"]:
                vals = _floats(rows, tier, metric)
                print(f"    {metric:24s}: {summarize(vals)}")


def run_arm_check(arm: str, arm0: dict[str, list[dict]]) -> bool:
    """Returns True if the arm PASSES the manipulation check (not void)."""
    manipulated_tier = ARM_PATHS[arm]["manipulated_tier"]
    other_tier = [t for t in TIERS if t != manipulated_tier][0]
    arm_data = load_arm_overlap(arm)

    if not arm_data["local"] and not arm_data["groq"]:
        print(f"\n=== ARM {arm} — no data found "
              f"({ARM_PATHS[arm]['local'].name} / {ARM_PATHS[arm]['groq'].name} not generated yet) ===")
        return False

    print(f"\n{'='*72}\nARM {arm} vs ARM 0 — manipulation check (manipulated tier: {manipulated_tier})\n{'='*72}")

    arm_passes_local = None
    for generator in ["local", "groq"]:
        if not arm0[generator] or not arm_data[generator]:
            print(f"\n--- {generator}: skipped (missing data in Arm 0 or Arm {arm}) ---")
            continue
        print(f"\n--- {generator} ---")
        for metric in METRICS:
            base_vals = _floats(arm0[generator], manipulated_tier, metric)
            arm_vals = _floats(arm_data[generator], manipulated_tier, metric)
            paired_b, paired_a = _paired(arm0[generator], arm_data[generator], manipulated_tier, metric)

            print(f"  [{metric}] {manipulated_tier} (manipulated)")
            print(f"    arm0:   {summarize(base_vals)}")
            print(f"    arm {arm}:  {summarize(arm_vals)}")
            msg, pvalue = test_drop(base_vals, arm_vals, paired_b, paired_a)
            print(f"    {msg}")

            if generator == "local" and metric == "jaccard_vs_context":
                arm_passes_local = pvalue is not None and pvalue < 0.05

        print(f"\n  [specificity check] {other_tier} (should NOT shift)")
        for metric in METRICS:
            base_vals = _floats(arm0[generator], other_tier, metric)
            arm_vals = _floats(arm_data[generator], other_tier, metric)
            paired_b, paired_a = _paired(arm0[generator], arm_data[generator], other_tier, metric)
            print(f"    [{metric}] arm0: {summarize(base_vals)}  |  arm {arm}: {summarize(arm_vals)}")
            spec_msg, _ = test_drop(base_vals, arm_vals, paired_b, paired_a)
            print(f"      {spec_msg}")

    verdict = bool(arm_passes_local)
    print(f"\n  VERDICT (local, jaccard_vs_context, p<0.05 required): "
          f"{'PASS — manipulation check satisfied' if verdict else 'VOID — overlap did not drop significantly vs Arm 0'}")
    return verdict


def main():
    arm0 = load_arm_overlap("0")
    if not arm0["local"] and not arm0["groq"]:
        print(f"[FATAL] Arm 0 not found ({ARM_PATHS['0']['local']} / {ARM_PATHS['0']['groq']}). "
              f"Run phase_a_generate_paraphrase_arm0.py first.")
        sys.exit(1)

    describe_arm0(arm0)

    verdicts = {}
    for arm in ["A", "B"]:
        result = run_arm_check(arm, arm0)
        if result is not False or (ARM_PATHS[arm]["local"].exists() or ARM_PATHS[arm]["groq"].exists()):
            verdicts[arm] = result

    if verdicts:
        print(f"\n{'='*72}\nSUMMARY\n{'='*72}")
        for arm, passed in verdicts.items():
            print(f"  Arm {arm}: {'PASS' if passed else 'VOID'}")
        print("\nA VOID arm's cr/qr r values must still be reported, but are not admissible")
        print("as evidence for or against the mechanism claim (PREREGISTRATION.md).")
    else:
        print("\nArm A and Arm B have not been generated yet — nothing to compare Arm 0 against.")
        print("Arm 0's distribution above is the reference point for when they are.")


if __name__ == "__main__":
    main()
