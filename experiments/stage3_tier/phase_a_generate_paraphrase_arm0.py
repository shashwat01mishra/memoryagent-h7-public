"""
Arm 0 — both prompts unchanged, n=100, both generators.

Not a no-op: this is a fresh generation run (same retrieval-rebuild,
scoring, and CSV shape as Arm A / Arm B) that becomes the comparator for
both of them (PREREGISTRATION.md Revision 2). It replaces the old frozen
n=15 CSVs (responses_scored_TOLABEL.csv, ablation_groq_scored.csv) as the
baseline everything else is measured against — those stay on disk,
untouched, but are no longer read by anything downstream of this arm.

CORRECT_PROMPT and WHOLESALE_WRONG_PROMPT are imported unchanged from
phase_a_generate.py (via paraphrase_common.ARM_0_CORRECT_PROMPT /
ARM_0_WRONG_PROMPT, which are literally `base.CORRECT_PROMPT` /
`base.WHOLESALE_WRONG_PROMPT`, not retyped).

Does not touch phase_a_generate.py, h7/generation.py, phase_c_ablation.py,
or any existing CSV. Output: paraphrase_arm0_local_scored.csv,
paraphrase_arm0_groq_scored.csv (new files).

Run from repo root:
    python experiments/stage3_tier/phase_a_generate_paraphrase_arm0.py
"""

from paraphrase_common import (
    ARM_0_CORRECT_PROMPT, ARM_0_WRONG_PROMPT, ARM_PATHS, run_arm,
)

if __name__ == "__main__":
    run_arm("0", ARM_0_CORRECT_PROMPT, ARM_0_WRONG_PROMPT, ARM_PATHS["0"]["local"], ARM_PATHS["0"]["groq"])
