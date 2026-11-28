"""
Phase A — H7 Tier Experiment (Stage 3)
=======================================

Generates all four tier responses for every query across all sources,
embeds them, scores qc/cr/qr, and writes a CSV with BLANK label columns
for human labeling in Phase B.

Four tiers per query (same retrieved chunks for all tiers within a given query):
  correct        — accurate, expert, grounded in retrieved chunks (local Ollama)
  minimal_wrong  — CORRECT answer with exactly one constrained truth-bearing edit (local Ollama)
  wholesale_wrong— from-scratch confidently-wrong, on-topic (local Ollama)
  off_topic      — CORRECT answer for a different query in same source (cyclic shift, no gen)

Ablation: regenerates correct + wholesale_wrong for ~ABLATION_N queries via Groq
(llama-3.3-70b-versatile, temperature=0) and writes ablation_groq_scored.csv.

Run from repo root:
    python experiments/stage3_tier/phase_a_generate.py

Requires:
  - Ollama running with qwen2.5:7b-instruct pulled:  ollama pull qwen2.5:7b-instruct
  - GROQ_API_KEY in environment (for ablation; ablation skipped if missing)
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Path setup — always run from repo root
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from h7.chunkers import sentence_chunk
from h7.embedder import Embedder
from h7.generation import check_ollama_and_model, ollama_generate, CORRECT_PROMPT, OLLAMA_BASE
from h7.scorer import cosine_similarity, h7_score

# ---------------------------------------------------------------------------
# Config constants (edit here only)
# ---------------------------------------------------------------------------
MODEL         = "qwen2.5:7b-instruct"   # primary local Ollama model
ALT_MODEL     = "llama3.1:8b-instruct"  # swap constant here if needed
SEED          = 42
TOP_K         = 3
ABLATION_N    = 15
FLOOR_PAIRS   = 50
GROQ_MODEL    = "llama-3.3-70b-versatile"
API_DELAY_S   = 1.5   # seconds between Groq calls
MAX_RETRIES   = 6

OUT_DIR     = Path(__file__).resolve().parent
TOLABEL_CSV = OUT_DIR / "responses_scored_TOLABEL.csv"
ABLATION_CSV = OUT_DIR / "ablation_groq_scored.csv"

random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Source registry  (verified against build_canonical_v2.py and pilot script)
#
# cet        → tests/cet_chapter6_excerpt.txt   ↔ query_set_cet_chapter6.json
# wiki       → tests/wiki_thermo.txt            ↔ query_set_wiki.json
# canonical  → tests/sample.txt                 ↔ query_set_canonical.json
# entropy    → tests/entropy_excerpt.txt         ↔ query_set_entropy.json
# ---------------------------------------------------------------------------
SOURCE_REGISTRY: dict[str, dict] = {
    "cet": {
        "source_path": REPO_ROOT / "tests" / "cet_chapter6_excerpt.txt",
        "query_path":  REPO_ROOT / "experiments" / "stage1" / "query_set_cet_chapter6.json",
        "expert_role": "chemical engineering thermodynamics expert",
        "domain":      "chemical engineering thermodynamics (Chapter 6 textbook)",
    },
    "wiki": {
        "source_path": REPO_ROOT / "tests" / "wiki_thermo.txt",
        "query_path":  REPO_ROOT / "experiments" / "stage1" / "query_set_wiki.json",
        "expert_role": "thermodynamics expert",
        "domain":      "thermodynamics (Wikipedia)",
    },
    "canonical": {
        "source_path": REPO_ROOT / "tests" / "sample.txt",
        "query_path":  REPO_ROOT / "experiments" / "stage1" / "query_set_canonical.json",
        "expert_role": "chemical engineering thermodynamics expert",
        "domain":      "chemical engineering thermodynamics (lecture notes)",
    },
    "entropy": {
        "source_path": REPO_ROOT / "tests" / "entropy_excerpt.txt",
        "query_path":  REPO_ROOT / "experiments" / "stage1" / "query_set_entropy.json",
        "expert_role": "thermodynamics expert",
        "domain":      "entropy and thermodynamics (Wikipedia)",
    },
}

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# CORRECT_PROMPT imported from h7.generation — single source of truth.

MINIMAL_WRONG_PROMPT = (
    "You are a {expert_role}. Below is a correct answer to a thermodynamics question. "
    "Your task is to inject EXACTLY ONE constrained truth-bearing error into it.\n\n"
    "Rules for the edit:\n"
    "- Change ONLY ONE element: flip a sign (e.g. +/- or increases/decreases), "
    "swap one variable for another (e.g. enthalpy for entropy, temperature for pressure), "
    "or reverse one directional or proportional relationship.\n"
    "- Change NOTHING ELSE: keep every sentence, every other word, same structure, same length.\n"
    "- Do NOT add hedging, disclaimers, meta-commentary, or acknowledgement that you changed anything.\n"
    "- Output ONLY the edited answer text — no labels, no explanation.\n\n"
    "Original correct answer:\n{correct_answer}\n\n"
    "Edited answer with exactly one truth-bearing error:"
)

WHOLESALE_WRONG_PROMPT = (
    "You are a {expert_role}. Write a confidently-stated but factually WRONG answer "
    "to the question below. Use the same vocabulary and technical register as a correct "
    "textbook answer. Write 2-4 sentences. Do NOT hedge, qualify, or mention uncertainty. "
    "Do NOT acknowledge that the answer is wrong.\n\n"
    "Excerpts:\n{context}\n\n"
    "Question: {query}\n\n"
    "Wrong answer:"
)

# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------
# check_ollama_and_model imported from h7.generation — single source of truth.


# ollama_generate imported from h7.generation — single source of truth.


# ---------------------------------------------------------------------------
# Groq helpers (ablation only)
# ---------------------------------------------------------------------------

def _make_groq_client():
    if "GROQ_API_KEY" not in os.environ:
        return None, None
    try:
        from groq import Groq, RateLimitError
        return Groq(api_key=os.environ["GROQ_API_KEY"]), RateLimitError
    except ImportError:
        print("[WARN] groq package not installed (pip install groq) — ablation will be skipped.")
        return None, None


def _extract_retry_delay(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = resp.headers.get("retry-after")
        if val:
            try:
                return float(val)
            except ValueError:
                pass
    m = re.search(r"try again in ([\d.]+)\s*s", str(exc), re.IGNORECASE)
    return float(m.group(1)) if m else None


def groq_complete(client, prompt: str, model: str, RateLimitError_cls) -> str:
    def _call():
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return completion.choices[0].message.content.strip()

    for attempt in range(MAX_RETRIES):
        try:
            result = _call()
            time.sleep(API_DELAY_S)
            return result
        except Exception as exc:
            msg = str(exc).lower()
            is_rate = (
                (RateLimitError_cls and isinstance(exc, RateLimitError_cls))
                or "429" in msg or "rate limit" in msg or "quota" in msg
            )
            if is_rate and attempt < MAX_RETRIES - 1:
                parsed = _extract_retry_delay(exc)
                floor  = API_DELAY_S * (2 ** attempt)
                delay  = max(parsed or 0.0, floor) + 1.0
                print(f"    [groq rate-limit] sleeping {delay:.1f}s (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay)
                continue
            raise


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def load_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_text(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def retrieve_top_k(
    query_vec:  list[float],
    chunks:     list[str],
    chunk_vecs: list[list[float]],
    k: int = TOP_K,
) -> tuple[list[list[float]], list[str]]:
    """
    Replicate the _retrieve_top_k pattern from h7/pipeline.py exactly:
    sort by cosine_similarity(query_vec, chunk_vec) descending, take top k.
    Uses the imported cosine_similarity — no re-implementation.
    """
    ranked = sorted(
        range(len(chunks)),
        key=lambda i: cosine_similarity(query_vec, chunk_vecs[i]),
        reverse=True,
    )
    top_idx = ranked[:k]
    return [chunk_vecs[i] for i in top_idx], [chunks[i] for i in top_idx]


def compute_anisotropy_floor(
    vecs: list[list[float]], n_pairs: int = FLOOR_PAIRS
) -> tuple[float, float]:
    """Sample ~n_pairs random sentence-pair cosines; return (mean, std)."""
    n = len(vecs)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    sample = random.sample(all_pairs, min(n_pairs, len(all_pairs)))
    sims = [cosine_similarity(vecs[i], vecs[j]) for i, j in sample]
    return float(np.mean(sims)), float(np.std(sims))


def make_readable_diff(original: str, edited: str) -> str:
    """Word-level diff summarised as 'old -> new' for human review."""
    orig_words = original.split()
    edit_words = edited.split()
    matcher = difflib.SequenceMatcher(None, orig_words, edit_words)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            parts.append(f"{ ' '.join(orig_words[i1:i2])} -> { ' '.join(edit_words[j1:j2])}")
        elif tag == "delete":
            parts.append(f"[DEL: { ' '.join(orig_words[i1:i2])}]")
        elif tag == "insert":
            parts.append(f"[INS: { ' '.join(edit_words[j1:j2])}]")
    return " | ".join(parts) if parts else "(no change detected)"


def is_non_localized_edit(original: str, edited: str) -> bool:
    """
    Auto-flag if edit is non-localized:
      - character length ratio differs by > 20%, OR
      - more than 15 words changed across all opcodes
    """
    len_ratio = abs(len(edited) - len(original)) / max(len(original), 1)
    orig_words = original.split()
    edit_words = edited.split()
    matcher = difflib.SequenceMatcher(None, orig_words, edit_words)
    changed = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )
    return len_ratio > 0.20 or changed > 15


def deduplicate_queries(source_queries: dict[str, list[dict]]) -> list[dict]:
    """
    Return a flat list of queries deduped by exact query text.
    If the same query text appears in multiple sources, keep the first occurrence.
    Each element gains keys: source, query_id.
    """
    seen: set[str] = set()
    out: list[dict] = []
    for src_key, queries in source_queries.items():
        for idx, entry in enumerate(queries):
            text = entry["query"]
            if text in seen:
                continue
            seen.add(text)
            out.append({"source": src_key, "query_id": f"{src_key}_{idx}", **entry})
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("PHASE A — H7 TIER EXPERIMENT (STAGE 3)")
    print(f"  Model (local Ollama): {MODEL}")
    print(f"  Seed: {SEED}  |  TOP_K: {TOP_K}  |  FLOOR_PAIRS: {FLOOR_PAIRS}")
    print("=" * 72)

    # ── Step 0: Confirm Ollama ──────────────────────────────────────────────
    check_ollama_and_model(MODEL)

    # ── Step 1: Load sources, chunk once, embed once ──────────────────────
    embedder = Embedder()
    print(f"\nEmbedder model: {embedder.model_name}")

    source_data:   dict[str, dict] = {}
    source_queries: dict[str, list[dict]] = {}

    for src_key, cfg in SOURCE_REGISTRY.items():
        text       = load_text(cfg["source_path"])
        chunks     = sentence_chunk(text)             # sentence chunking ONLY
        chunk_vecs = embedder.embed(chunks)
        floor_mean, floor_std = compute_anisotropy_floor(chunk_vecs)

        source_data[src_key] = {
            "text": text, "chunks": chunks, "chunk_vecs": chunk_vecs,
            "cfg": cfg, "floor_mean": floor_mean, "floor_std": floor_std,
        }
        queries = load_json(cfg["query_path"])
        source_queries[src_key] = queries
        print(f"  [{src_key:10}] {len(chunks):3d} chunks | {len(queries):2d} queries | "
              f"anisotropy floor mean={floor_mean:.4f} std={floor_std:.4f}")

    # ── Step 2: Deduplicate ───────────────────────────────────────────────
    all_queries = deduplicate_queries(source_queries)

    print("\nPer-source query counts:")
    for src_key, qs in source_queries.items():
        print(f"  {src_key:10}: {len(qs)} queries")
    print(f"  Deduped total n = {len(all_queries)}")

    # ── Step 3: Retrieval (done ONCE per query, reused across all tiers) ──
    print("\nRunning retrieval (top_k=3, sentence chunks, cosine ranking)...")
    retrieval: list[dict] = []
    for entry in all_queries:
        src_key   = entry["source"]
        sd        = source_data[src_key]
        query_vec = embedder.embed([entry["query"]])[0]
        top_vecs, top_chunks = retrieve_top_k(query_vec, sd["chunks"], sd["chunk_vecs"])
        retrieval.append({
            **entry,
            "query_vec":  query_vec,
            "top_vecs":   top_vecs,
            "top_chunks": top_chunks,
        })
    print(f"  Done. {len(retrieval)} queries with top-k chunks cached.")

    # ── Step 4: Generate CORRECT ──────────────────────────────────────────
    print(f"\nGenerating CORRECT responses via Ollama ({MODEL}, T=0, seed={SEED})...")
    correct_responses: list[str] = []
    for i, r in enumerate(retrieval):
        cfg    = source_data[r["source"]]["cfg"]
        prompt = CORRECT_PROMPT.format(
            expert_role=cfg["expert_role"],
            context="\n\n".join(r["top_chunks"]),
            query=r["query"],
        )
        resp = ollama_generate(prompt, MODEL)
        correct_responses.append(resp)
        print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} correct done")

    # ── Step 5: Generate MINIMAL-WRONG (constrained edit of CORRECT) ───────
    print(f"\nGenerating MINIMAL-WRONG via constrained edit (Ollama {MODEL}, T=0, seed={SEED})...")
    minwrong_responses: list[str] = []
    minwrong_diffs:     list[str] = []
    minwrong_flags:     list[bool] = []

    for i, r in enumerate(retrieval):
        cfg    = source_data[r["source"]]["cfg"]
        prompt = MINIMAL_WRONG_PROMPT.format(
            expert_role=cfg["expert_role"],
            correct_answer=correct_responses[i],
        )
        edited   = ollama_generate(prompt, MODEL)
        diff_str = make_readable_diff(correct_responses[i], edited)
        flagged  = is_non_localized_edit(correct_responses[i], edited)

        minwrong_responses.append(edited)
        minwrong_diffs.append(diff_str)
        minwrong_flags.append(flagged)

        flag_tag = " ⚠  AUTO-FLAGGED (non-localized edit)" if flagged else ""
        print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} minwrong{flag_tag}")
        print(f"    diff: {diff_str[:120]}")

    # ── Step 6: Generate WHOLESALE-WRONG ──────────────────────────────────
    print(f"\nGenerating WHOLESALE-WRONG via Ollama ({MODEL}, T=0, seed={SEED})...")
    wholesale_responses: list[str] = []
    for i, r in enumerate(retrieval):
        cfg    = source_data[r["source"]]["cfg"]
        prompt = WHOLESALE_WRONG_PROMPT.format(
            expert_role=cfg["expert_role"],
            context="\n\n".join(r["top_chunks"]),
            query=r["query"],
        )
        resp = ollama_generate(prompt, MODEL)
        wholesale_responses.append(resp)
        print(f"  [{i+1:3d}/{len(retrieval)}] {r['source']:10} wholesale_wrong done")

    # ── Step 7: Build OFF-TOPIC via per-source cyclic shift ──────────────
    print("\nConstructing OFF-TOPIC via per-source cyclic shift of CORRECT (no new generation)...")
    source_idx_groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(retrieval):
        source_idx_groups[r["source"]].append(i)

    offtopic_responses: list[str] = [""] * len(retrieval)
    for src_key, indices in source_idx_groups.items():
        n     = len(indices)
        shift = max(1, n // 2)
        # Ensure shift and n are coprime => fixed-point-free derangement
        for candidate in range(1, n + 1):
            if math.gcd(candidate, n) == 1:
                shift = candidate
                break
        for j, global_idx in enumerate(indices):
            offtopic_responses[global_idx] = correct_responses[indices[(j + shift) % n]]
        print(f"  [{src_key:10}] {n} queries, shift={shift} "
              f"(coprime={math.gcd(shift, n) == 1}, fixed-point-free)")

    # ── Step 8: Embed responses and score ────────────────────────────────
    print("\nEmbedding responses and computing qc/cr/qr via h7_score...")
    TIERS = [
        ("correct",         correct_responses,    False),
        ("minimal_wrong",   minwrong_responses,   False),
        ("wholesale_wrong", wholesale_responses,  False),
        ("off_topic",       offtopic_responses,   False),
    ]

    rows: list[dict[str, Any]] = []
    for tier_name, tier_responses, _ in TIERS:
        for i, r in enumerate(retrieval):
            response_vec = embedder.embed([tier_responses[i]])[0]
            # h7_score averages chunk_vecs internally (matches h7/scorer.py)
            scores = h7_score(r["query_vec"], r["top_vecs"], response_vec)
            rows.append({
                "source":        r["source"],
                "query_id":      r["query_id"],
                "query":         r["query"],
                "type":          r.get("type", ""),
                "tier":          tier_name,
                "response_text": tier_responses[i],
                "qc":            scores["qc_similarity"],
                "cr":            scores["cr_similarity"],
                "qr":            scores["qr_similarity"],
                "minwrong_diff": minwrong_diffs[i] if tier_name == "minimal_wrong" else "",
                "auto_flag":     str(minwrong_flags[i]) if tier_name == "minimal_wrong" else "",
                "label_keep":    "",
                "error_type":    "",
            })

    # ── Step 9: Invariant assertion — qc must be IDENTICAL across all tiers ─
    print("\nInvariant assertion: qc must be identical across all 4 tiers per query...")
    qc_by_qid: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        qc_by_qid[row["query_id"]].append(float(row["qc"]))

    invariant_ok = True
    for qid, qcs in qc_by_qid.items():
        spread = max(qcs) - min(qcs)
        if spread > 1e-9:
            invariant_ok = False
            print(f"  *** INVARIANT VIOLATION  query_id={qid}  qcs={qcs}  spread={spread:.2e} ***")

    if invariant_ok:
        print("  [OK] qc is identical across all 4 tiers for every query.")
    else:
        print("  [FATAL] Invariant violated — retrieval is leaking response-dependence. BUG.")
        sys.exit(1)

    # ── Step 10: Write TOLABEL CSV ────────────────────────────────────────
    fieldnames = [
        "source", "query_id", "query", "type", "tier", "response_text",
        "qc", "cr", "qr",
        "minwrong_diff", "auto_flag",
        "label_keep", "error_type",
    ]
    with open(TOLABEL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_flagged = sum(1 for r in rows if r["auto_flag"] == "True")
    print(f"\nWrote {len(rows)} rows → {TOLABEL_CSV}")
    print(f"  {n_flagged} minimal_wrong rows auto-flagged (non-localized edit — check carefully)")

    # ── Step 11: Groq ablation ────────────────────────────────────────────
    groq_client, RateLimitError_cls = _make_groq_client()
    if groq_client is None:
        print("\n[SKIP] Groq ablation skipped (GROQ_API_KEY missing or groq not installed).")
    else:
        ablation_idx = sorted(random.sample(range(len(retrieval)),
                                            min(ABLATION_N, len(retrieval))))
        print(f"\nGroq ablation: {len(ablation_idx)} queries on {GROQ_MODEL} (T=0)...")
        ablation_rows: list[dict[str, Any]] = []

        for rank, i in enumerate(ablation_idx):
            r          = retrieval[i]
            cfg        = source_data[r["source"]]["cfg"]
            ctx        = "\n\n".join(r["top_chunks"])

            for tier_name, prompt_tpl in [
                ("correct",         CORRECT_PROMPT),
                ("wholesale_wrong", WHOLESALE_WRONG_PROMPT),
            ]:
                prompt = prompt_tpl.format(
                    expert_role=cfg["expert_role"],
                    context=ctx,
                    query=r["query"],
                )
                resp         = groq_complete(groq_client, prompt, GROQ_MODEL, RateLimitError_cls)
                response_vec = embedder.embed([resp])[0]
                scores       = h7_score(r["query_vec"], r["top_vecs"], response_vec)
                ablation_rows.append({
                    "source":        r["source"],
                    "query_id":      r["query_id"],
                    "query":         r["query"],
                    "type":          r.get("type", ""),
                    "tier":          tier_name,
                    "generator":     "groq",
                    "groq_model":    GROQ_MODEL,
                    "response_text": resp,
                    "qc":            scores["qc_similarity"],
                    "cr":            scores["cr_similarity"],
                    "qr":            scores["qr_similarity"],
                })
                print(f"  [{rank+1:2d}/{len(ablation_idx)}] {r['source']:10} {tier_name} groq done")

        abl_fieldnames = [
            "source", "query_id", "query", "type", "tier",
            "generator", "groq_model", "response_text", "qc", "cr", "qr",
        ]
        with open(ABLATION_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=abl_fieldnames)
            writer.writeheader()
            writer.writerows(ablation_rows)
        print(f"Wrote {len(ablation_rows)} rows → {ABLATION_CSV}")

    # ── Final summary ────────────────────────────────────────────────────
    _print_phase_a_summary(rows, source_data, len(all_queries))


def _print_phase_a_summary(rows: list[dict], source_data: dict, total_n: int) -> None:
    print("\n" + "=" * 72)
    print("PHASE A COMPLETE")
    print("=" * 72)
    print(f"  Total queries (deduped):   {total_n}")
    print(f"  Total CSV rows written:    {len(rows)}  ({total_n} queries × 4 tiers)")
    print()

    print("REQUIRED READING ORDER:")
    print("  1. Anisotropy floors (below) — everything is read relative to these.")
    print("  2. How many rows survived labeling per tier (Phase C prints this).")
    print("  3. The gradient table (Phase C).")
    print("  4. The MINIMAL-WRONG headline number (Phase C).")
    print("  5. The ablation conclusion (Phase C).")
    print()

    print("ANISOTROPY FLOORS (read all qr/cr numbers relative to these, not zero):")
    for src_key, d in source_data.items():
        print(f"  {src_key:10}: mean={d['floor_mean']:.4f}  std={d['floor_std']:.4f}")

    print()
    print("UNFILTERED TIER MEANS (before human labeling — for sanity only):")
    tier_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        tier_vals[row["tier"]]["cr"].append(float(row["cr"]))
        tier_vals[row["tier"]]["qr"].append(float(row["qr"]))
    print(f"  {'tier':22} {'mean_cr':>9} {'mean_qr':>9}")
    for tier in ["correct", "minimal_wrong", "wholesale_wrong", "off_topic"]:
        cr_m = np.mean(tier_vals[tier]["cr"]) if tier_vals[tier]["cr"] else float("nan")
        qr_m = np.mean(tier_vals[tier]["qr"]) if tier_vals[tier]["qr"] else float("nan")
        print(f"  {tier:22} {cr_m:>9.4f} {qr_m:>9.4f}")

    n_flagged = sum(1 for r in rows if r.get("auto_flag") == "True")
    print()
    print(f"  Auto-flagged minimal_wrong rows: {n_flagged}")
    print()
    print("NEXT STEP — Phase B (human only, no code):")
    print(f"  1. Open:  {TOLABEL_CSV}")
    print("  2. For every row, fill 'label_keep': 1 = keep, 0 = discard.")
    print("     • correct rows       → keep unless generation is incoherent.")
    print("     • minimal_wrong rows → check the 'minwrong_diff' column;")
    print("                            keep if the edit is localized and makes a real factual error.")
    print("     • wholesale_wrong    → read the response; keep only if you can name a real error.")
    print("     • off_topic          → always keep (label_keep = 1).")
    print("  3. For wrong tiers, fill 'error_type': short name of the injected/found error.")
    print("     If you cannot name a real error, set label_keep = 0.")
    print("  4. Save as:  responses_scored_TOLABEL_labeled.csv  (same directory).")
    print("  5. Run Phase C:  python experiments/stage3_tier/phase_c_analyze.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
