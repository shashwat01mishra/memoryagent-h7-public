# Reconciliation Check

## 1. Document

**Original Document (`tests/sample.txt`):**
- **File path:** `tests/sample.txt`
- **Total character count:** 2568
- **Total word count:** 365
- **SHA256 hash:** `60af954245414df7b4fe1178a5ff8e542e0d886bbd8f3ef367fb14a1ea971b3d`
- **First 200 characters:** `'Sensible heat effects refer to heat transfer that causes a change only in the temperature of a system, without any phase transitions, chemical reactions, or compositional changes. Latent heat is the s'`
- **Last 200 characters:** `'nerates heat which must be removed as exothermic heat of reaction. Absorption in water involves heat of mixing. Purification through distillation involves latent heat of vaporization and condensation.'`

**New Document (`tests/sample.txt` loaded in `stage1_geometry.ipynb`):**
- **File path:** `tests/sample.txt`
- **Total character count:** 2568
- **Total word count:** 365
- **SHA256 hash:** `60af954245414df7b4fe1178a5ff8e542e0d886bbd8f3ef367fb14a1ea971b3d`
- **First 200 characters:** `'Sensible heat effects refer to heat transfer that causes a change only in the temperature of a system, without any phase transitions, chemical reactions, or compositional changes. Latent heat is the s'`
- **Last 200 characters:** `'nerates heat which must be removed as exothermic heat of reaction. Absorption in water involves heat of mixing. Purification through distillation involves latent heat of vaporization and condensation.'`

**Conclusion for Document:** The documents are **identical**. The exact same file was loaded in both cases.

## 2. Queries

**Original 25 Queries (from `tests/test_query_types.py`):**
1. (Definition) What is sensible heat?
2. (Definition) What is latent heat?
3. (Definition) What does the compressibility factor Z measure?
4. (Definition) What is the acentric factor used for?
5. (Definition) What is mean heat capacity?
6. (Procedure) What is the iterative procedure for finding final temperature given enthalpy change?
7. (Procedure) How do you calculate final temperature from enthalpy change using the mean heat capacity relation?
8. (Procedure) What steps are repeated until the temperature converges in the iterative method?
9. (Procedure) How do you determine the updated temperature in the thermodynamic iteration?
10. (Procedure) How does the procedure use an initial guess, mean heat capacity, and convergence tolerance?
11. (Concept) Why do ideal-gas internal energy, enthalpy, and heat capacities depend only on temperature?
12. (Concept) Why is enthalpy treated as independent of pressure for ideal gases and for real gases at low pressure?
13. (Concept) Why do two intensive properties fix the state of a homogeneous single-component substance?
14. (Concept) Why are ideal-gas mixtures treated as mole-fraction weighted averages with no interactive energetic effects?
15. (Concept) Why is sensible heat transfer described by tracing exact integration paths across changing parameters?
16. (Comparison) How does sensible heat differ from latent heat?
17. (Comparison) How does the behavior of an ideal gas differ from a real gas in terms of Z?
18. (Comparison) How does heat of mixing differ from heat of reaction in the ethylene glycol process?
19. (Comparison) How does the iterative temperature procedure differ from a direct calculation?
20. (Comparison) How do state functions like internal energy and enthalpy differ in their dependencies?
21. (Concept) How do the Phase Rule and state functions together explain why temperature and volume determine internal energy?
22. (Comparison) How do sensible heat, latent heat, and heat of reaction appear differently in the ethylene glycol manufacturing sequence?
23. (Procedure) What is the full step-by-step method for solving final temperature when enthalpy change is known and the mean heat capacity depends on the guessed temperature?
24. (Definition) What do sensible heat, latent heat, and heat of mixing mean in the context of the notes?
25. (Concept) Why do the notes treat real-gas heat capacity equations as exact only near zero pressure?

**New 8 Queries (from `stage1_geometry.ipynb`):**
1. (Definition) What is sensible heat?
2. (Definition) What is latent heat?
3. (Comparison) How does sensible heat differ from latent heat?
4. (Comparison) Compare ideal and real gas properties.
5. (Procedure) What is the iterative procedure for finding final temperature given enthalpy change?
6. (Procedure) How do you calculate final temperature from enthalpy change using the mean heat capacity relation?
7. (Concept) Why do ideal-gas internal energy, enthalpy, and heat capacities depend only on temperature?
8. (Concept) Explain the concept of mean heat capacity.

**Conclusion for Queries:** The queries are **partially overlapping**. Six queries are exact matches from the original 25, but two queries ("Compare ideal and real gas properties." and "Explain the concept of mean heat capacity.") are completely new. 

## 3. Chunker

**Git Log for `h7/chunkers.py`:**
- `b70facb Semantic chunking vs Sentence chunking why sentence better`
- `bd04c51 H7 hypothesis First Run`
- `d904e02 Initial commit`

**Changes to `semantic_chunk`:**
The original Stage 1 experiment (`experiments/h7_experiment.ipynb` created around commit `bd04c51`) tested only three methods: `naive`, `sentence`, and `recursive`. The `semantic_chunk` function was not yet implemented or tested in that original experiment! 
It was subsequently added in commit `b70facb`. The function signature is `semantic_chunk(text: str, embedder, threshold: float = 0.5) -> list[str]`. Since its introduction, the function has not been modified.

**Conclusion for Chunker:** The `semantic_chunk` implementation is **new** relative to the original experiment notebook, which did not include it at all. The other three baseline methods remain structurally identical. 

## Reconciliation Conclusion

- **Document:** Identical.
- **Queries:** Different (Partially overlapping subset + 2 new queries).
- **Chunker:** Different (`semantic_chunk` is a completely new addition; the original experiment only used naive, sentence, and recursive).

**Final Verdict on Replicability:**
The failure to replicate the query-type stratification findings from the original Stage 1 experiment is heavily influenced by the **drastically reduced and altered query set**. Testing only 8 queries (two of which are completely novel) provides a much smaller sample size than the original 25, meaning individual query quirks (e.g. poor embedding resonance or missing vocabulary) can wildly skew the per-category average. The addition of `semantic_chunk` also alters the comparative landscape, but the primary driver for the unstable query-type finding is the lack of statistical power caused by shrinking the query set from 25 to 8.
