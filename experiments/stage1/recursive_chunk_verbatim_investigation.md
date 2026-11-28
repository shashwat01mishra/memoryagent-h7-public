# Recursive Chunk Verbatim-Matching Investigation — 2026-07-12

## How this started

Designing a Tier 1 follow-up (does a fragment-inclusive SFS variant concordance-match
real paired-win data across naive/recursive/semantic — see the Tier 1/2/3 design in
this session) required giving `recursive` a real (non-NaN) coherence score. Attempting
that surfaced that `recursive`'s chunks frequently aren't findable as verbatim
substrings of the source document at all, which is a precondition
`metrics/sentence_assignment.py::assign_sentences_to_chunks` assumes and never checks.

This note exists so "held" doesn't quietly become "forgotten." Three distinct bugs
were found in one investigation. Only the first is fixed. **Do not revise F9 in
`STAGE1_FINDINGS.md` until all three are resolved and sentence-assignment has been
rerun clean** — F9 currently attributes recursive's SBR=1.0 to overlap windows
straddling every sentence boundary; that mechanism has not actually been verified
against a pipeline that can locate recursive's chunks in the first place.

## Bug #1 — separator dropped at overlap splice (FIXED, `h7/chunkers.py:166`)

`recursive_chunk`'s `_split` carries an overlap tail into the next chunk via:

```python
current = (overlap_text + " " + part.strip()).strip()   # before
current = (overlap_text + sep + part.strip()).strip()   # after
```

`sep` (the current recursion level's separator — `"\n\n"`, `"\n"`, `". "`, or `" "`)
is fully in scope at this point (set at the top of the same `_split` frame,
`sep = separators[0]`) and survives `.strip()` (which only trims whitespace at piece
boundaries, never removes characters `.split(sep)` already consumed). No signature
change was needed — the fix is local to this one line.

Verified the fix does what it claims: on `tests/sample.txt`, chunk 1 changed from
`"changes Latent heat is..."` (period silently dropped) to `"changes. Latent heat
is..."` (matches source). Confirmed the "recursive suffix" argument holds regardless
of how many levels of sub-split produced `chunks[-1]` — `chunks[-1]`'s content is
always a suffix of `current`'s content, and `current` was built by joining this
level's `parts`, so the boundary immediately after it is always this level's `sep`.

**Effect on unmatched-span counts** (exact `.find()` against source, sequential
search — see Bug #2 for why this undercounts the fix's real impact):

| doc | before fix | after fix |
|---|---|---|
| canonical | 18/19 | 15/25 |
| wiki | 51/54 | 39/68 |
| cet | 58/69 | 60/84 |

(Chunk counts changed too — `sep` reinsertion changes candidate lengths, which
changes where overflow triggers. Expected, not a regression.)

## Bug #2 — `_find_chunk_spans` sequential search is incompatible with overlap (FOUND, NOT FIXED)

`metrics/sentence_assignment.py::_find_chunk_spans` locates each chunk with
`doc_text.find(chunk, search_from)` where `search_from` advances to the end of the
previous match. That assumes chunks appear in non-overlapping, monotonically
increasing order in the source — true for naive/sentence/semantic, **false by
design** for any overlap-based chunker, since an overlapping chunk's whole purpose is
to re-include text from before the previous chunk ended.

Confirmed concretely post-Bug-#1-fix: canonical chunk 1 is now a fully genuine,
exact substring of the document (`chunk1 in text` → `True`) — it starts at character
171, but `search_from` was already at 178 (chunk 0's end), so the forward-only search
can never find it. This is a second, independent bug, in a different file, from a
different cause.

Checked how much of the remaining unmatched set this explains, all three docs,
by re-testing with unrestricted `chunk in text` (no `search_from` floor):

| doc | still unmatched (sequential) | of those: genuine substring, just earlier | of those: not a substring anywhere |
|---|---|---|---|
| canonical | 15 | 9 | 6 |
| wiki | 39 | 24 | 15 |
| cet | 60 | 46 | 14 |

So Bug #2 alone accounts for roughly 60-77% of what's left after Bug #1's fix.

**Open scope question, not yet answered:** does this bug ever bite naive or semantic?
Neither uses overlap by design, so in principle their chunks should always appear in
document order — but that's an assumption, not something checked yet. Needs
verification before writing a fix, since the right fix may differ depending on
whether this is overlap-specific or a general ordering-assumption bug.

## Bug #3 — nested-separator loss during recursive sub-split (FOUND, NOT FIXED)

The remaining unmatched chunks (6 / 15 / 14 across the three docs) are not
verbatim substrings anywhere in the source, even unrestricted. Traced one concretely
on `tests/sample.txt`: reconstructed chunk contains `"changes.\nThe compressibility
factor Z measures..."` (single `\n`), source has `"...enthalpy changes.\n\nThe
compressibility factor Z measures..."` (double `\n`, a real paragraph break).

Mechanism: when an accumulated `current` overflows `chunk_size` at the top
(`"\n\n"`) level, it recurses with `remaining_seps`, which no longer includes
`"\n\n"`. Splitting a string that contains `"\n\n"` on plain `"\n"` produces a
spurious empty-string part between the two real halves. Normal (non-overflow)
accumulation reconstructs the double newline correctly by chaining `sep` through
that empty part — but if an overflow boundary happens to land at that exact
transition, the overlap-splice fires with the *inner* level's `sep` (`"\n"`), and the
paragraph-break information is already gone by that point — it was lost one level up,
when `current` (still containing a `"\n\n"`) got handed to a sub-split that no longer
had `"\n\n"` as an available separator to preserve it with.

This is a different category of bug from #1: #1 was "the code had the right
information (`sep`) in scope and just didn't use it." #3 is "the right information
isn't in scope anywhere by the time you'd need it" — the separator hierarchy gets
consumed top-down and never carried alongside the text it split. A fix likely means
threading the *original* full separator list (or the boundary's true separator)
through the recursive calls, not a one-line patch like #1.

## Status

- Bug #1: fixed, verified.
- Bug #2: diagnosed, not fixed. Scope (does it affect naive/semantic?) unchecked.
- Bug #3: diagnosed, mechanism traced on one example, not fixed. Likely needs a
  refactor (threading separator context through recursion), not a patch.
- Tier 1 (SFS_all concordance test) and any SBR/F9 rewrite are blocked on both,
  in the order: #2 first (better-scoped, single-file, and #3's fix could change
  what spans even exist to search for, so fixing #2 against a moving target from #3
  would be wasted work) — but neither is started.
- Sentence chunking's separate, structural exclusion from coherence (established
  earlier this session: singleton chunks by construction, no filter fixes it) is
  unaffected by any of this and still stands.

## Explicitly not done

- `_find_chunk_spans` not modified.
- `_split`'s separator-threading not modified.
- `STAGE1_FINDINGS.md` / F9 not touched.
- Tier 1 concordance test not run (2-method version would be degenerate anyway,
  per this session's earlier conclusion — n=2 Spearman is always ±1).
