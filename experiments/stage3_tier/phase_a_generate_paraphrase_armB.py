"""
Arm B — drop the register/vocabulary-matching clause from
WHOLESALE_WRONG_PROMPT only.

Manipulation: wholesale_wrong-tier responses are generated with
ARM_B_WRONG_PROMPT (paraphrase_common.py), which is the original
WHOLESALE_WRONG_PROMPT (phase_a_generate.py:128-136) with the sentence "Use
the same vocabulary and technical register as a correct textbook answer."
removed. Nothing else in that prompt changes.

Control: correct-tier responses use base.CORRECT_PROMPT, imported unchanged
from h7/generation.py via phase_a_generate.py — not retyped, not modified.

See PREREGISTRATION.md for the full design, the manipulation-check void
condition, and the decision rule on r before running this.

Does not touch phase_a_generate.py, h7/generation.py, phase_c_ablation.py,
or any existing CSV. Output: paraphrase_armB_local_scored.csv,
paraphrase_armB_groq_scored.csv (new files).

Run from repo root:
    python experiments/stage3_tier/phase_a_generate_paraphrase_armB.py
"""

from paraphrase_common import (
    ARM_B_CORRECT_PROMPT, ARM_B_WRONG_PROMPT, ARM_PATHS, run_arm,
)

if __name__ == "__main__":
    run_arm("B", ARM_B_CORRECT_PROMPT, ARM_B_WRONG_PROMPT, ARM_PATHS["B"]["local"], ARM_PATHS["B"]["groq"])
