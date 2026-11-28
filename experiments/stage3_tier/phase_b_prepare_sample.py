"""
Phase B prep — stratified, blinded sample for the hand-label check.

Phase B in README.md describes labeling all 400 rows; that never ran
(label_keep is empty on every row). This produces a bounded, deliberately
stratified subset instead, so the check is a real evening's task rather
than another open branch. See HAND_LABEL_PROTOCOL.md for the labeling
rule and blind procedure this sample is meant to be used under.

Samples N_PER_CELL rows from each (source, tier) cell -- 4 sources x 4
tiers = 16 strata -- deterministically (seed=42, matching phase_a_generate.py's
convention), then writes two files:

    hand_label_sample_BLIND.csv  -- row_id, source, query, response_text,
                                     hand_verdict (blank), hand_note (blank)
                                     Shuffled; tier and H7 scores withheld.
    hand_label_sample_KEY.csv    -- row_id, source, query_id, tier, qc, cr,
                                     qr, auto_flag, minwrong_diff
                                     Do not open until labeling is done.

Usage (from repo root or this directory):
    python phase_b_prepare_sample.py
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
N_PER_CELL = 5  # 5 x 4 tiers x 4 sources = 80 rows, 20/tier

HERE = Path(__file__).parent
SOURCE_CSV = HERE / "responses_scored_TOLABEL.csv"
BLIND_OUT = HERE / "hand_label_sample_BLIND.csv"
KEY_OUT = HERE / "hand_label_sample_KEY.csv"


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stratified_sample(rows, n_per_cell, seed):
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["source"], r["tier"])].append(r)

    rng = random.Random(seed)
    sampled = []
    for cell in sorted(by_cell):
        pool = by_cell[cell]
        if len(pool) < n_per_cell:
            raise ValueError(f"cell {cell} has only {len(pool)} rows, need {n_per_cell}")
        sampled.extend(rng.sample(pool, n_per_cell))

    rng.shuffle(sampled)  # so tier/source can't be inferred from row order
    return sampled


def main():
    rows = load_rows(SOURCE_CSV)
    sample = stratified_sample(rows, N_PER_CELL, SEED)

    with open(BLIND_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "source", "query", "response_text", "hand_verdict", "hand_note"])
        for i, r in enumerate(sample):
            w.writerow([i, r["source"], r["query"], r["response_text"], "", ""])

    with open(KEY_OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "source", "query_id", "tier", "qc", "cr", "qr", "auto_flag", "minwrong_diff"])
        for i, r in enumerate(sample):
            w.writerow([i, r["source"], r["query_id"], r["tier"], r["qc"], r["cr"], r["qr"],
                        r["auto_flag"], r["minwrong_diff"]])

    print(f"Wrote {len(sample)} rows ({N_PER_CELL} per (source, tier) cell) to:")
    print(f"  {BLIND_OUT.name}  -- label this one")
    print(f"  {KEY_OUT.name}  -- do not open until labeling is done")


if __name__ == "__main__":
    main()
