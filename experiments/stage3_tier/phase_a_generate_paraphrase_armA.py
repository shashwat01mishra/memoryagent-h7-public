"""
Arm A — paraphrase-force CORRECT_PROMPT only.

Manipulation: correct-tier responses are generated with a prompt that keeps
the "answer from the excerpts only" grounding requirement but explicitly
forbids reusing the excerpts' phrasing and requires paraphrase in the
model's own words (ARM_A_CORRECT_PROMPT, paraphrase_common.py).

Control: wholesale_wrong-tier responses use base.WHOLESALE_WRONG_PROMPT,
imported unchanged from phase_a_generate.py — not retyped, not modified.

See PREREGISTRATION.md for the full design, the manipulation-check void
condition, and the decision rule on r before running this.

Does not touch phase_a_generate.py, h7/generation.py, phase_c_ablation.py,
or any existing CSV. Output: paraphrase_armA_local_scored.csv,
paraphrase_armA_groq_scored.csv (new files).

Run from repo root:
    python experiments/stage3_tier/phase_a_generate_paraphrase_armA.py
"""

from paraphrase_common import (
    ARM_A_CORRECT_PROMPT, ARM_A_WRONG_PROMPT, ARM_PATHS, run_arm,
)

if __name__ == "__main__":
    run_arm("A", ARM_A_CORRECT_PROMPT, ARM_A_WRONG_PROMPT, ARM_PATHS["A"]["local"], ARM_PATHS["A"]["groq"])
