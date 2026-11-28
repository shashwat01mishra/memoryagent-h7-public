"""
Shared infrastructure for the two-arm prompt-ablation test described in
PREREGISTRATION.md. Imported by phase_a_generate_paraphrase_armA.py,
phase_a_generate_paraphrase_armB.py, and manipulation_check.py.

Nothing here modifies phase_a_generate.py, h7/generation.py, or
phase_c_ablation.py — retrieval, scoring, and the unchanged half of each
arm's prompt pair are imported directly from those modules, not retyped,
so there is no risk of transcription drift from the originals.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `import phase_a_generate`

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")  # phase_a_generate.py expects GROQ_API_KEY already in os.environ;
                                  # it has no dotenv call itself (relies on the shell), so this
                                  # script loads .env explicitly instead of requiring a manual export

from h7.chunkers import sentence_chunk
from h7.embedder import Embedder
from h7.generation import check_ollama_and_model, OLLAMA_BASE, SEED
from h7.scorer import h7_score

import phase_a_generate as base  # unmodified — imported for reuse only

MODEL      = base.MODEL          # qwen2.5:7b-instruct, local Ollama
# base.GROQ_MODEL ("llama-3.3-70b-versatile") is retired — confirmed absent from
# client.models.list() on this account (404 model_not_found on every call during
# the first live Arm 0 run). Replaced with a different-family model so the
# cross-generator-invariance test still compares two distinct model lineages,
# not two checkpoints of the same one (ruled out qwen/qwen3.6-27b for exactly
# that reason — it would defeat the point against the local Qwen2.5 generator).
# User-selected. See PREREGISTRATION.md.
GROQ_MODEL = "openai/gpt-oss-120b"
TOP_K      = base.TOP_K          # 3

# Local-generation hardening. h7/generation.py's ollama_generate() hardcodes
# timeout=120 and has no keep_alive field, and its own internal retry loop
# only catches urllib.error.URLError — the TimeoutError that killed the
# first real Arm 0 run (raised from socket.readinto during the HTTP read,
# not wrapped as a URLError) passed straight through it uncaught. Rather
# than change that shared function (phase_a_generate.py and
# build_canonical_v2.py both depend on its exact current behavior),
# generation here goes through _ollama_post below, which is a separate
# single-attempt request function; the two-attempt retry-with-longer-timeout
# policy is orchestrated one level up, in generate_local_arm.
OLLAMA_TIMEOUT_1 = 120   # first attempt — matches ollama_generate's existing timeout
OLLAMA_TIMEOUT_2 = 240   # retry, once, on any failure of the first attempt
OLLAMA_KEEP_ALIVE = "30m"  # sent per-request; overrides the server default regardless
                            # of whether OLLAMA_KEEP_ALIVE was exported before the
                            # server process itself was started, which we can't control
                            # from this script if Ollama is already running as a service

OUT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Arm 0: both prompts unchanged, imported directly (not retyped). This is the
# n=100 comparator for Arm A and Arm B — see PREREGISTRATION.md Revision 2.
# It is a fresh generation run, not a reuse of the old frozen n=15 CSVs.
# ---------------------------------------------------------------------------

ARM_0_CORRECT_PROMPT = base.CORRECT_PROMPT
ARM_0_WRONG_PROMPT = base.WHOLESALE_WRONG_PROMPT

# ---------------------------------------------------------------------------
# Arm A: paraphrase-force CORRECT_PROMPT only. WHOLESALE_WRONG_PROMPT is
# base.WHOLESALE_WRONG_PROMPT, imported unchanged — never redefined here.
# ---------------------------------------------------------------------------

ARM_A_CORRECT_PROMPT = (
    "You are a {expert_role}. Using ONLY the information in the excerpts below, "
    "answer the question accurately and confidently, in the register of a textbook "
    "expert. Paraphrase the content in your own words — do not reuse the excerpts' "
    "exact sentences, phrases, or distinctive wording; restate the same facts using "
    "different phrasing. Do not mention the excerpts or that you were given context. "
    "Do not hedge, qualify, or add disclaimers. Write 2-4 sentences.\n\n"
    "Excerpts:\n{context}\n\n"
    "Question: {query}\n\n"
    "Answer:"
)
ARM_A_WRONG_PROMPT = base.WHOLESALE_WRONG_PROMPT  # unchanged, imported not retyped

# ---------------------------------------------------------------------------
# Arm B: drop the register/vocabulary-matching clause from
# WHOLESALE_WRONG_PROMPT only. CORRECT_PROMPT is base.CORRECT_PROMPT,
# imported unchanged — never redefined here.
#
# Diff against the original (phase_a_generate.py:128-136): the sentence
# "Use the same vocabulary and technical register as a correct textbook
# answer." is removed. Nothing else changes — same grounding requirement
# (on-topic, from the excerpts), same length/register/hedging constraints.
# ---------------------------------------------------------------------------

ARM_B_CORRECT_PROMPT = base.CORRECT_PROMPT  # unchanged, imported not retyped
ARM_B_WRONG_PROMPT = (
    "You are a {expert_role}. Write a confidently-stated but factually WRONG answer "
    "to the question below. Write 2-4 sentences. Do NOT hedge, qualify, or mention "
    "uncertainty. Do NOT acknowledge that the answer is wrong.\n\n"
    "Excerpts:\n{context}\n\n"
    "Question: {query}\n\n"
    "Wrong answer:"
)

# ---------------------------------------------------------------------------
# Full query pool (100 unique queries, verified 0 duplicates across the four
# sources — see PREREGISTRATION.md). Replaces the random ABLATION_N=15
# subsample used by the baseline ablation.
# ---------------------------------------------------------------------------

def load_full_pool() -> list[dict]:
    source_queries: dict[str, list[dict]] = {}
    for src_key, cfg in base.SOURCE_REGISTRY.items():
        source_queries[src_key] = base.load_json(cfg["query_path"])
    return base.deduplicate_queries(source_queries)


def build_retrieval(subset: list[dict], embedder: Embedder) -> list[dict]:
    """Rebuild chunks/embeddings/top-k retrieval for the given queries, using
    the same deterministic pipeline (sentence_chunk + Embedder + retrieve_top_k)
    phase_a_generate.py uses. No randomness involved — safe to recompute for
    any query subset, including ones outside the original 15-query sample."""
    needed_sources = sorted({e["source"] for e in subset})
    source_data: dict[str, dict] = {}
    for src_key in needed_sources:
        cfg = base.SOURCE_REGISTRY[src_key]
        text = base.load_text(cfg["source_path"])
        chunks = sentence_chunk(text)
        chunk_vecs = embedder.embed(chunks)
        source_data[src_key] = {"chunks": chunks, "chunk_vecs": chunk_vecs, "cfg": cfg}
        print(f"  [{src_key:10}] {len(chunks):3d} chunks rebuilt")

    retrieval = []
    for e in subset:
        sd = source_data[e["source"]]
        query_vec = embedder.embed([e["query"]])[0]
        top_vecs, top_chunks = base.retrieve_top_k(query_vec, sd["chunks"], sd["chunk_vecs"], k=TOP_K)
        retrieval.append({
            **e, "query_vec": query_vec, "top_vecs": top_vecs, "top_chunks": top_chunks,
            "expert_role": sd["cfg"]["expert_role"],
        })
    return retrieval


# ---------------------------------------------------------------------------
# Manipulation-check metrics: token-level Jaccard and ROUGE-L (LCS-based F1,
# beta=1), response vs. (a) concatenated top-k context (matches cr's own
# anchor: cr = cos(mean(chunk_vecs), response)) and (b) the single
# best-overlapping individual chunk.
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return float("nan")
    union = sa | sb
    if not union:
        return 0.0
    return len(sa & sb) / len(union)


def _lcs_len(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        curr = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[m]


def rouge_l(reference: list[str], hypothesis: list[str]) -> float:
    """LCS-based ROUGE-L F1 (beta=1). reference = chunk text, hypothesis = response."""
    if not reference or not hypothesis:
        return float("nan")
    lcs = _lcs_len(reference, hypothesis)
    if lcs == 0:
        return 0.0
    r_lcs = lcs / len(reference)
    p_lcs = lcs / len(hypothesis)
    return (2 * r_lcs * p_lcs) / (r_lcs + p_lcs)


def context_text(top_chunks: list[str]) -> str:
    return "\n\n".join(top_chunks)


def overlap_metrics(response_text: str, top_chunks: list[str]) -> dict:
    resp_tok = tokenize(response_text)
    ctx_tok = tokenize(context_text(top_chunks))
    chunk_toks = [tokenize(c) for c in top_chunks]

    best_jaccard = max((jaccard(resp_tok, ct) for ct in chunk_toks), default=float("nan"))
    best_rouge_l = max((rouge_l(ct, resp_tok) for ct in chunk_toks), default=float("nan"))

    return {
        "jaccard_vs_context": jaccard(resp_tok, ctx_tok),
        "rouge_l_vs_context": rouge_l(ctx_tok, resp_tok),
        "jaccard_vs_best_chunk": best_jaccard,
        "rouge_l_vs_best_chunk": best_rouge_l,
    }


# ---------------------------------------------------------------------------
# Shared arm runner. armA.py and armB.py each supply only their own prompt
# pair and output paths — no generation/scoring/retrieval logic is
# duplicated between the two arm scripts.
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "source", "query_id", "query", "type", "tier", "generator", "model",
    "response_text", "context_text",
    "qc", "cr", "qr",
    "jaccard_vs_context", "rouge_l_vs_context",
    "jaccard_vs_best_chunk", "rouge_l_vs_best_chunk",
]


def _score_row(r: dict, tier_name: str, generator: str, model_name: str, response_text: str, embedder: Embedder) -> dict:
    response_vec = embedder.embed([response_text])[0]
    scores = h7_score(r["query_vec"], r["top_vecs"], response_vec)
    ov = overlap_metrics(response_text, r["top_chunks"])
    return {
        "source": r["source"], "query_id": r["query_id"], "query": r["query"],
        "type": r["type"], "tier": tier_name, "generator": generator, "model": model_name,
        "response_text": response_text, "context_text": context_text(r["top_chunks"]),
        "qc": scores["qc_similarity"], "cr": scores["cr_similarity"], "qr": scores["qr_similarity"],
        **ov,
    }


# ---------------------------------------------------------------------------
# Crash-safe, resumable CSV writing. A single generation run over n=100 takes
# far longer than any one process invocation can be guaranteed to survive
# (measured ~29s/call locally -> ~97min for 200 local calls alone). Every row
# is written and flushed immediately, and a fresh invocation reads whatever
# is already on disk and skips those (source, query_id, tier) keys, so a kill
# at any point loses at most the one row in flight — same crash-safety
# standard phase_a_generate.py itself documents (build_canonical_v2.py's
# per-query flush comment) and h7_per_query CSVs already follow.
# ---------------------------------------------------------------------------

def _load_done_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    import csv as _csv
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["source"], r["query_id"], r["tier"]) for r in _csv.DictReader(f)}


def _open_csv_appender(path: Path):
    import csv as _csv
    is_new = not path.exists()
    f = open(path, "a", newline="", encoding="utf-8")
    writer = _csv.DictWriter(f, fieldnames=CSV_FIELDS)
    if is_new:
        writer.writeheader()
        f.flush()
    return f, writer


def _ollama_post(prompt: str, model: str, timeout: float, keep_alive: str = OLLAMA_KEEP_ALIVE) -> str:
    """Single-attempt POST to Ollama's /api/generate. Same request shape as
    h7/generation.py's ollama_generate (model/prompt/stream/options, same
    endpoint), plus a "keep_alive" field and a caller-supplied timeout,
    neither of which that function exposes. No internal retry here — retry
    policy lives in _generate_local_row, one level up."""
    import json
    import urllib.request

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "seed": SEED},
    }).encode()
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
        return data["response"].strip()


def _generate_local_row(prompt: str) -> str | None:
    """First attempt at OLLAMA_TIMEOUT_1 (120s, matching ollama_generate's
    existing timeout); on ANY exception (TimeoutError, URLError, etc. — not
    narrowed to URLError, unlike ollama_generate's own retry loop, which is
    exactly what let the earlier TimeoutError escape uncaught), one retry at
    OLLAMA_TIMEOUT_2 (240s); if that also fails, return None rather than
    raise. The caller logs None as a failed row and moves on — it is not
    written to the CSV, so it is automatically retried on the next resumed
    invocation (its (source, query_id, tier) key never enters `done`)."""
    try:
        return _ollama_post(prompt, MODEL, timeout=OLLAMA_TIMEOUT_1)
    except Exception as exc1:
        print(f"    [ollama] attempt 1 failed ({exc1!r}) — retrying at timeout={OLLAMA_TIMEOUT_2}s")
        try:
            return _ollama_post(prompt, MODEL, timeout=OLLAMA_TIMEOUT_2)
        except Exception as exc2:
            print(f"    [ollama] attempt 2 also failed ({exc2!r}) — logging as failed, continuing")
            return None


def generate_local_arm(retrieval: list[dict], embedder: Embedder, correct_prompt: str, wrong_prompt: str, out_path: Path) -> int:
    check_ollama_and_model(MODEL)
    done = _load_done_keys(out_path)
    if done:
        print(f"  Resuming: {len(done)} local rows already on disk, will be skipped.")
    f, writer = _open_csv_appender(out_path)
    n_written = 0
    try:
        for i, r in enumerate(retrieval):
            ctx = context_text(r["top_chunks"])
            for tier_name, prompt_tpl in [("correct", correct_prompt), ("wholesale_wrong", wrong_prompt)]:
                key = (r["source"], r["query_id"], tier_name)
                if key in done:
                    continue
                prompt = prompt_tpl.format(expert_role=r["expert_role"], context=ctx, query=r["query"])
                resp = _generate_local_row(prompt)
                if resp is None:
                    print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} {tier_name:15} local  FAILED (both attempts) — skipped, will retry next run")
                    continue
                row = _score_row(r, tier_name, "local", MODEL, resp, embedder)
                writer.writerow(row)
                f.flush()
                n_written += 1
                print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} {tier_name:15} local  done  (+{n_written} this run)")
    finally:
        f.close()
    return n_written


def generate_groq_arm(retrieval: list[dict], embedder: Embedder, correct_prompt: str, wrong_prompt: str, out_path: Path) -> int:
    client, RateLimitError_cls = base._make_groq_client()
    if client is None:
        print("[SKIP] GROQ_API_KEY missing or groq package not installed — Groq side skipped.")
        return 0
    done = _load_done_keys(out_path)
    if done:
        print(f"  Resuming: {len(done)} groq rows already on disk, will be skipped.")
    f, writer = _open_csv_appender(out_path)
    n_written = 0
    try:
        for i, r in enumerate(retrieval):
            ctx = context_text(r["top_chunks"])
            for tier_name, prompt_tpl in [("correct", correct_prompt), ("wholesale_wrong", wrong_prompt)]:
                key = (r["source"], r["query_id"], tier_name)
                if key in done:
                    continue
                prompt = prompt_tpl.format(expert_role=r["expert_role"], context=ctx, query=r["query"])
                try:
                    resp = base.groq_complete(client, prompt, GROQ_MODEL, RateLimitError_cls)
                except Exception as exc:
                    print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} {tier_name:15} groq   FAILED: {exc}")
                    continue
                row = _score_row(r, tier_name, "groq", GROQ_MODEL, resp, embedder)
                writer.writerow(row)
                f.flush()
                n_written += 1
                print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} {tier_name:15} groq   done  (+{n_written} this run)")
    finally:
        f.close()
    return n_written


def run_arm(arm_name: str, correct_prompt: str, wrong_prompt: str, local_out: Path, groq_out: Path) -> None:
    print("=" * 72)
    print(f"ARM {arm_name} — {local_out.stem}")
    print(f"  Local model: {MODEL}  |  Groq model: {GROQ_MODEL}  |  TOP_K: {TOP_K}")
    print("=" * 72)

    pool = load_full_pool()
    print(f"\nFull query pool: {len(pool)} queries (target n={len(pool)}, x2 tiers = {2*len(pool)} rows/generator)")

    embedder = Embedder()
    print(f"Embedder model: {embedder.model_name}\n")

    print("Rebuilding retrieval for all sources...")
    retrieval = build_retrieval(pool, embedder)

    print(f"\nGenerating local (Ollama {MODEL}) responses, arm {arm_name}...")
    n_local_new = generate_local_arm(retrieval, embedder, correct_prompt, wrong_prompt, local_out)

    print(f"\nGenerating Groq ({GROQ_MODEL}) responses, arm {arm_name}...")
    n_groq_new = generate_groq_arm(retrieval, embedder, correct_prompt, wrong_prompt, groq_out)

    n_local_total = len(_load_done_keys(local_out))
    n_groq_total = len(_load_done_keys(groq_out))
    target = 2 * len(pool)
    print(f"\nArm {arm_name} — this invocation: +{n_local_new} local, +{n_groq_new} groq.")
    print(f"  Local total on disk:  {n_local_total} / {target}")
    print(f"  Groq total on disk:   {n_groq_total} / {target}")
    if n_local_total >= target and n_groq_total >= target:
        print(f"  COMPLETE.")
    else:
        print(f"  INCOMPLETE — re-run the same command to resume (already-done rows are skipped).")
    print("\nNext steps:")
    print(f"  1. python experiments/stage3_tier/manipulation_check.py   (include this arm)")
    print(f"  2. python experiments/stage3_tier/phase_c_ablation.py "
          f"{local_out.relative_to(REPO_ROOT)} {groq_out.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Shared arm-path registry — single source of truth for output CSV locations,
# used by manipulation_check.py and analyze_arm.py so paths are never
# redefined in more than one place.
# ---------------------------------------------------------------------------

ARM_PATHS = {
    "0": {
        "local": OUT_DIR / "paraphrase_arm0_local_scored.csv",
        "groq":  OUT_DIR / "paraphrase_arm0_groq_scored.csv",
        "manipulated_tier": None,  # Arm 0 changes nothing — it's the comparator
    },
    "A": {
        "local": OUT_DIR / "paraphrase_armA_local_scored.csv",
        "groq":  OUT_DIR / "paraphrase_armA_groq_scored.csv",
        "manipulated_tier": "correct",
    },
    "B": {
        "local": OUT_DIR / "paraphrase_armB_local_scored.csv",
        "groq":  OUT_DIR / "paraphrase_armB_groq_scored.csv",
        "manipulated_tier": "wholesale_wrong",
    },
}
