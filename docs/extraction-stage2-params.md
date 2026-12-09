# Stage 2 Memory Dynamics — Code Extraction

Read-only extraction. Source: `agent/memory_store.py` (159 lines total). No other file in the repo implements or touches decay/reinforcement math — `agent/agent_loop.py` is `pass`-stubbed, and `agent/session_1.py`, `agent/session_2.py`, `agent/test_run.py` only call into `MemoryStore`, they don't add logic.

---

## 1. The four targets

### λ (decay rate)

`agent/memory_store.py:17-18`
```python
self.half_life_days = half_life_days
self.lambda_base = math.log(2) / half_life_days
```
Constructor default (`agent/memory_store.py:13`): `half_life_days=7`.

So `lambda_base = ln(2)/7 ≈ 0.0990210 day⁻¹` — matches the assumed λ = ln(2)/half_life formula, in units of day⁻¹, **exactly**, as a base rate.

**But `lambda_base` is not the rate actually used in decay.** Every call site computes decay with `lambda_eff`, not `lambda_base`:

`agent/memory_store.py:25-29`
```python
def _compute_alive(self, h7_score, last_retrieved, reinforcement, now, lambda_base):
    t = (now - last_retrieved) / SECONDS_PER_DAY
    lambda_eff = lambda_base / (1 + reinforcement)
    alive = h7_score * math.exp(-lambda_eff * t)
    return alive
```
`SECONDS_PER_DAY = 86400` (`agent/memory_store.py:8`), so `t` is in days — units check out.

**Discrepancy vs. the assumed formula** (`base_strength * exp(-t*ln(2)/half_life)`):
- The base being exponentiated is **`h7_score`**, not a persisted "base_strength" field distinct from h7 — there is no separate base_strength attribute anywhere in this file. `h7_score` is read straight from metadata (`meta["h7_score"]`) at every decay computation.
- The rate is **not constant** λ = ln(2)/half_life. It is divided down by `(1 + reinforcement)`: `lambda_eff = lambda_base / (1 + reinforcement)`. Reinforcement accumulation therefore doesn't just offset elapsed time — it lowers the effective decay rate itself, flattening the exponential's slope permanently (until/unless reinforcement is reset, which never happens in this file — see §2/§4).
- So the coded formula is: `alive = h7_score * exp(-t * lambda_base / (1 + reinforcement))`, not `h7_score * exp(-t * lambda_base)`.

### T_cap (per-event reinforcement cap)

**NOT IMPLEMENTED.**

The only line that updates reinforcement is `agent/memory_store.py:124`:
```python
c["meta"]["reinforcement"] = c["meta"]["reinforcement"] + c["t"]
```
`c["t"]` is the raw elapsed-days gap since last retrieval (computed at `memory_store.py:108`, `t = (now - meta["last_retrieved"]) / SECONDS_PER_DAY`), added with no `min()`, no clamp, no ceiling. A memory neglected for 1000 days and then retrieved once gets a reinforcement bump of `+1000` in one step. Confirmed by `agent/test_run.py:69-75` (TEST 5), which explicitly asserts this is the intended read: "reinforcement after this retrieve = ... (should now be ≈14, gap absorbed)" for a 14-day gap — no cap is exercised or expected anywhere in the test file.

### R_max (total reinforcement / strength ceiling)

**NOT IMPLEMENTED.**

`reinforcement` is a float that only ever grows (line 124 is a pure `+=`, called once per retrieval per survivor, no upper bound). There is no clamp on `reinforcement` itself, and no clamp on `alive` either (`_compute_alive` returns `h7_score * exp(-lambda_eff * t)` raw, unclamped, at `memory_store.py:28`). Nothing in the file caps cumulative reinforcement or the resulting alive score from above.

---

## 2. The literal update equation(s) — full lifecycle

**Initial value at storage time** (`agent/memory_store.py:71-81`, the `store()` write path):
```python
metadatas=[{
    "h7_score": h7_score,
    "reinforcement": 0.0,
    "last_retrieved": now,
    "created_at": now
}]
```
`reinforcement` starts at `0.0`, `last_retrieved` starts at `now` (write time), `h7_score` is fixed at the value passed to `store()` and is never modified after write (no line anywhere reassigns `meta["h7_score"]`).

**Decay is continuously recomputed from timestamps, not stepped.** There is no background job or scheduler in this file that mutates strength on a clock tick. Every read of "how alive is this memory" is a fresh call to `_compute_alive(h7_score, last_retrieved, reinforcement, now, lambda_base)` using `now = time.time()` captured at call time (`retrieve()`: `memory_store.py:92`; `prune()`: `memory_store.py:140`; dedup check inside `store()`: `memory_store.py:32`). `last_retrieved` and `reinforcement` are the only two pieces of state that persist in ChromaDB metadata between calls; `alive` itself is never stored.

**Reinforcement entry mechanism — answering the specific question directly:**

Reinforcement is an **additive bump on the `reinforcement` field**, computed and applied only inside `retrieve()`, at `agent/memory_store.py:122-125`:
```python
# step 5 — reinforce survivors
for c in survivors:
    c["meta"]["reinforcement"] = c["meta"]["reinforcement"] + c["t"]
    c["meta"]["last_retrieved"] = now
```
Two things happen together, in this order, only for candidates that pass the recall floor (i.e., "survivors" — see step 4, `memory_store.py:119`):
1. `reinforcement += t` — additive, where `t` is the elapsed-days gap since the memory was last retrieved (or created, if never retrieved).
2. `last_retrieved = now` — the timestamp clock **is also reset** on every retrieval, in the same step.

So it is **both**: an additive accumulator on `reinforcement`, *and* a timestamp reset — not either/or. The timestamp reset means `t` will be measured fresh from this retrieval going forward (no double-counting of the same gap), while the accumulated `reinforcement` value persists and permanently changes future `lambda_eff` (§1). It is not a multiplicative bump on `h7_score`, and `h7_score`/`base_strength` is never re-based — only the decay-rate denominator `(1 + reinforcement)` changes.

**Order of operations when a retrieval triggers reinforcement** (`retrieve()`, `memory_store.py:86-134`):
1. `now = time.time()` captured once.
2. ANN query against Chroma for `top_k` candidates (`memory_store.py:95-99`).
3. For every candidate, compute `t` and `alive` via `_compute_alive` using the metadata **as it currently stands on disk** (pre-update) — line 108-116.
4. Filter: `survivors = [c for c in candidates if c["alive"] >= recall_floor]`, sort descending by `alive` (`memory_store.py:119-120`).
5. **Only for survivors**, mutate in-memory dict: `reinforcement += t`, `last_retrieved = now` (`memory_store.py:123-125`).
6. Batch-persist survivors' updated metadata back to Chroma via `collection.update(...)` (`memory_store.py:128-132`).
7. Return `survivors` (each carrying `alive`, `t`, and the now-mutated `meta`) to the caller.

Note: the `alive` value returned to the caller and used for filtering/ranking (step 3/4) is the **pre-reinforcement** value — computed before the bump in step 5 is applied. The reinforcement from this retrieval event does not affect this retrieval's own ranking/filtering decision, only future ones.

**Second, separate strength computation exists at store time** (dedup path, `agent/memory_store.py:41-62`), and it computes `alive` for the *existing* memory the same way (via `_compute_alive`), but the *incoming* candidate's strength is special-cased, not run through the same function:
```python
existing_alive = self._compute_alive(h7_score=existing_meta["h7_score"], last_retrieved=existing_meta["last_retrieved"], reinforcement=existing_meta["reinforcement"], now=now, lambda_base=self.lambda_base)
newcomer_alive = h7_score  # t=0, no decay yet
```
`memory_store.py:56`. The newcomer's "alive" is just its raw `h7_score` — no decay term, no reinforcement term, since it doesn't exist in the store yet. This is a third distinct code path computing "strength" and it is NOT identical in form to `_compute_alive`'s general case, even though it's the `t=0` special case of the same formula (since `exp(-lambda_eff * 0) = 1`, the two agree numerically at t=0, but the dedup path never calls `_compute_alive` for the newcomer — it inlines the simplification).

**Third computation, `prune()`** (`agent/memory_store.py:136-158`): identical call pattern to `retrieve()`'s — `_compute_alive` with `now = time.time()` per iteration over ALL stored memories (`self.collection.get(include=["metadatas"])`, no top_k limit) — and deletes any memory where `alive < floor` (`memory_store.py:154`). This path never touches `reinforcement` or `last_retrieved` (no write-back of metadata for survivors of a prune pass) — it is read-only against metadata except for the `collection.delete` of losers.

**Consolidated equation set** (variable names as coded):
```
# at store():
reinforcement_0 = 0.0
last_retrieved_0 = created_at = now_store

# at any read (_compute_alive), general case:
t = (now - last_retrieved) / 86400
lambda_eff = lambda_base / (1 + reinforcement)
alive = h7_score * exp(-lambda_eff * t)
where lambda_base = ln(2) / half_life_days   (half_life_days default 7)

# on retrieve(), for survivors only (alive >= recall_floor), AFTER alive is computed and used for filtering:
reinforcement := reinforcement + t
last_retrieved := now

# h7_score is invariant post-write in this file — never reassigned.
```

---

## 3. Additive-vs-other verdict

**Verdict: additive bump on `reinforcement`, combined with a timestamp reset — not a reset-instead-of-additive, not multiplicative on strength, not a re-basing of h7_score.**

Evidence, `agent/memory_store.py:123-125`:
```python
for c in survivors:
    c["meta"]["reinforcement"] = c["meta"]["reinforcement"] + c["t"]
    c["meta"]["last_retrieved"] = now
```
`reinforcement` accumulates additively and unboundedly across the memory's lifetime (§1, §2). Separately and simultaneously, `last_retrieved` resets to `now`, so elapsed-time `t` for the *next* decay computation starts counting from this retrieval, not from creation. The accumulated `reinforcement` value's effect on strength is **not additive on `alive`** — it enters through the denominator of the decay-rate exponent (`lambda_eff = lambda_base / (1 + reinforcement)`), which is a rate-flattening multiplicative effect inside the exponential, not a term added on top of `h7_score * exp(...)` as the documented design's `+ retrieval_bonus` formula (docs/SYSTEM_DESIGN.md:57) describes. See §4 discrepancies.

---

## 4. Secondary parameters — claimed vs. actual

All read from `MemoryStore.__init__` defaults, `agent/memory_store.py:12-14`.

| Parameter | Claimed default | Actual coded default | Match? |
|---|---|---|---|
| `dedup_threshold` | 0.90 | `0.90` (`memory_store.py:13`) | ✅ match |
| `gate_threshold` | 0.5 | `0.5` (`memory_store.py:13`) | ✅ match |
| `prune_floor` | 0.05 | `0.05` (`memory_store.py:14`) | ✅ match |
| `recall_floor` | 0.10 | `0.1` (`memory_store.py:14`) | ✅ match |
| `top_k` | 10 | `10` (`memory_store.py:13`) | ✅ match |

All five defaults match the claimed values exactly, as coded in the constructor signature. (Whether callers override them is a separate question — no caller in this repo overrides `dedup_threshold`, `gate_threshold`, `top_k`, `prune_floor`, or `recall_floor`; `agent/test_run.py`, `session_1.py`, `session_2.py` only ever override `half_life_days`.)

## Other clamps/floors/nonlinearities in the strength pathway

1. **`gate_threshold` (0.5)** — `store()`, `memory_store.py:65-66`: `if h7_score < self.gate_threshold: return`. Binds only at write time, on the raw incoming `h7_score`, before decay/reinforcement exist for that memory. Not part of the decay/reinforcement recurrence itself — a one-time admission filter.
2. **`dedup_threshold` (0.90)** — `store()`, `memory_store.py:44`: `if similarity > self.dedup_threshold:` — gates the *comparison branch* (existing-vs-newcomer via `alive`), not strength itself, but determines whether an existing memory's `alive` is computed and compared at all. Nonlinearity here is a step function on cosine similarity, unrelated to h7/reinforcement magnitude.
3. **`recall_floor` (0.10)** — `retrieve()`, `memory_store.py:119`: `survivors = [c for c in candidates if c["alive"] >= recall_floor]`. This is the binding clamp inside the decay pathway: below this `alive` value, a memory is filtered from results (and, critically, is excluded from the reinforcement step at line 123-125 — sub-floor memories never get reinforced because they're not in `survivors`).
4. **`prune_floor` (0.05)** — `prune()`, `memory_store.py:154`: `if alive < floor: ids_to_delete.append(memory_id)`. Hard deletion boundary, strictly below `recall_floor` (0.05 < 0.10), so there is a dead band between 0.05 and 0.10 where a memory is prune-safe but recall-invisible (see discrepancies, item 5).
5. **The `(1 + reinforcement)` denominator itself** is a nonlinearity worth flagging separately from λ: it's not a clamp, but it means `lambda_eff` asymptotically approaches 0 (never negative, never inverts sign) as `reinforcement → ∞` — a soft floor on decay rate at 0, achieved algebraically rather than via an explicit `max()`/`min()`.

No other `min()`, `max()`, or explicit clamp call exists anywhere in `memory_store.py` (confirmed via repo-wide grep for `cap|clamp|min(|max(` — no hits in this file beyond the parameter names `dedup_threshold`/etc. themselves and Python builtins not invoked).

## Cap-free operating region

Given no `T_cap` and no `R_max` exist, the *only* clamps in the whole strength pathway are the two floors (`recall_floor` = 0.10, `prune_floor` = 0.05) and the two boolean admission gates (`gate_threshold`, `dedup_threshold`) which act once at write/comparison time, not continuously on the decay recurrence.

For a memory that has already been admitted (passed `gate_threshold` once, at creation) and is not currently being compared against a dedup candidate, the **pure (decay + additive-bump-on-reinforcement) dynamics with zero clamps active** hold for:
```
alive ∈ (prune_floor, ∞) minus the prune check itself, i.e. alive > 0.05
```
More precisely there are two distinct unclamped bands depending on which function is asking:
- **Within `retrieve()`**: the reinforcement-update step (line 123-125) only fires for `alive >= recall_floor = 0.10`. So `alive < 0.10` at retrieval time means no reinforcement update at all for that candidate this round (not a mathematical clamp on the value, but the recurrence simply doesn't execute for it) — that memory sits at whatever `reinforcement`/`last_retrieved` it last had until either it decays enough to still be `< 0.10` forever (assuming no further retrieval) or a `prune()` pass catches it once `alive < 0.05`.
- **Within `prune()`**: strictly a delete-or-not decision at `alive < 0.05`; no partial clamping of the value, the memory is either entirely removed or entirely untouched.

So the genuinely cap-free region — where `alive` is a pure, unclamped function of `(h7_score, t, reinforcement)` with no branch altering its trajectory — is **`alive ∈ (0.05, 0.10)`** is actually NOT fully cap-free either, since it's below `recall_floor` and thus excluded from reinforcement (a behavioral branch, even if not a numeric clamp on `alive` itself). The strictly unbranched interval is:
```
alive >= recall_floor (0.10)  →  full pathway active: computed, returned, reinforced
```
Above 0.10, `alive` and `reinforcement` evolve by the pure equations in §2 with no ceiling (confirmed: no `R_max`, no cap on `alive`'s magnitude, `h7_score` inputs in this codebase are cosine-similarity-derived and empirically bounded well under 1.0 based on `agent/test_run.py`'s h7=0.82/0.75/0.95 examples, but nothing in `memory_store.py` itself enforces `h7_score <= 1`).

---

## 5. Discrepancies and surprises (code vs. documented design)

1. **Documented model is additive bonus on top of the exponential; coded model is a rate-modifying denominator, not an additive term.** `docs/SYSTEM_DESIGN.md:57`: `strength(t) = initial_h7_score · e^(-λt) + retrieval_bonus`. The code has no `+ retrieval_bonus` term anywhere — `_compute_alive` (`memory_store.py:25-29`) is strictly `h7_score * exp(-lambda_eff * t)`, a product, with reinforcement folded into `lambda_eff`'s denominator rather than added after the exponential. These are materially different dynamics (rate-flattening, compounding across every future decay computation, vs. a bounded additive bonus per the design doc's `≈0` to `≈1` range).
2. **λ is not constant.** Both the extraction prompt's assumed formula and `docs/SYSTEM_DESIGN.md` imply a fixed λ = ln(2)/half_life. The code computes `lambda_base` once at `__init__` but only ever uses `lambda_eff = lambda_base / (1 + reinforcement)` in every actual decay call (`_compute_alive`, used identically in `store()`'s dedup path, `retrieve()`, and `prune()`). `lambda_base` alone is dead as a decay input — it's only read to compute `lambda_eff`.
3. **No `base_strength` field exists separate from `h7_score`.** The prompt's assumed formula names `base_strength` as the thing being decayed; the actual code decays `h7_score` directly (`meta["h7_score"]`), which is also never reassigned post-write. There is exactly one strength-relevant scalar per memory that's exponentiated, and it's fixed at creation.
4. **Reinforcement is literally unbounded and untested at scale.** `agent/test_run.py`'s TEST 5 (lines 69-75) explicitly celebrates a 14-day gap producing `reinforcement ≈ 14` with the comment "gap absorbed" — the test suite treats unbounded accumulation as the intended, correct behavior, not a bug to guard against. Combined with finding #2, a memory retrieved after a long neglect period gets a permanently and dramatically flattened decay rate for the rest of its life (e.g., one retrieval after 365 days idle sets `reinforcement = 365`, so all future `lambda_eff = lambda_base/366` — decay essentially stops).
5. **Dead band between `prune_floor` (0.05) and `recall_floor` (0.10).** A memory with `0.05 <= alive < 0.10` is invisible to `retrieve()` (filtered out at line 119, so it can never be reinforced again) but also not yet deleted by `prune()` (line 154 only deletes `alive < 0.05`). It persists in storage, inert, until it decays below 0.05 on some future `prune()` sweep — there is no code path that revives or re-surfaces it in between; only continued time passage (pure decay, since it can't be reinforced while sub-recall_floor) can move it out of this band, and only toward deletion.
6. **`prune()` runs synchronously after every successful `store()`.** `memory_store.py:83-84`: `# step 4 — prune (sweep after every successful write)` / `self.prune()`. This is not a "periodic offline pass" as `docs/SYSTEM_DESIGN.md:154` frames it ("periodic offline pass") — it's a full-collection sweep (`self.collection.get(include=["metadatas"])` with no limit, `memory_store.py:141`) triggered inline on every single successful write, recomputing `alive` for every stored memory each time.
7. **Dedup comparison is asymmetric.** The existing memory's strength goes through full `_compute_alive` (decay + reinforcement-adjusted rate); the newcomer's strength is just its raw `h7_score` (`memory_store.py:56`, comment `# t=0, no decay yet`), never passed through `_compute_alive` even as a t=0 call. Numerically equivalent at t=0, but it's a separate, inlined code path — if `_compute_alive`'s formula ever changes, this line will silently drift out of sync since it doesn't call the shared function.
8. **`retrieve()`'s returned `alive` is pre-reinforcement.** The `alive` value handed back to the caller (used for the `alive >= recall_floor` decision and the descending sort) is computed once from on-disk metadata (step 3) before the reinforcement mutation (step 5). Callers reading `r['alive']` from `retrieve()`'s return value are seeing the pre-retrieval strength, not the post-bump strength — confirmed by `agent/test_run.py:73`, which comments "this is the DECAYED value used to rank/filter" for exactly this reason.
9. **No decay/reinforcement logic exists in `agent_loop.py` at all.** `MemoryAgent.__init__` and `.run()` are both bare `pass` (`agent/agent_loop.py:13,25`) — the entire lifecycle described here lives solely in `MemoryStore`, with no orchestration layer yet wired up to call it from a live agent turn.

---

## 6. Did not find

- No `T_cap` / per-event reinforcement cap anywhere in the repo (grepped `cap|clamp|min(|max(` repo-wide; only hits are unrelated docstrings/variable names, none in `memory_store.py`).
- No `R_max` / total-reinforcement or total-strength ceiling anywhere.
- No `base_strength` field or concept distinct from `h7_score` in the metadata schema (`memory_store.py:76-79`: metadata keys are exactly `h7_score`, `reinforcement`, `last_retrieved`, `created_at` — nothing else).
- No stepped/scheduled decay job (cron, background thread, periodic task) — decay is purely computed-on-read, every time, from `time.time()` at the call site.
- No collapse/split implementation (Layer 3 in docs/SYSTEM_DESIGN.md) anywhere in `agent/` — out of scope for this file but confirmed absent, consistent with the build order in docs/STAGES.md (Stage 2 = memory store only).
- No code that resets or ever modifies `h7_score` after initial write.
- No explicit upper bound (`<= 1.0` or similar) enforced on `h7_score` or `alive` in this file.
