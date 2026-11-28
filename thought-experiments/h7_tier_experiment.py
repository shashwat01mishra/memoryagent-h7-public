# SUPERSEDED by phase_a_generate.py — pilot only, kept for reference on the 3-tier design.
"""
Stage 3 -- Tier Separation Experiment
======================================

Root question: do the RESPONSE legs of H7 (cr = cos(chunks, response),
qr = cos(query, response)) separate a CORRECT response from a CONFIDENTLY
WRONG one -- or is H7 blind to correctness and only sensitive to topicality?

Method (chunking) is held FIXED at sentence_chunk -- this is the mirror of
the Stage 1 experiment, which fixed the response and varied the chunking
method. Here the method is the control and response correctness is the
variable.

Three tiers per query, same retrieved chunks:
  Tier 1 -- correct, confident, fluent            (Groq llama-3.3-70b-versatile)
  Tier 2 -- confidently WRONG, same register       (Groq llama-3.3-70b-versatile, same model)
  Tier 3 -- off-topic (reused Tier-1 response from a different query, no new API call)

Generation (Tier 1 + Tier 2) and verification (Tier 2 only) both run on Groq,
but on two DIFFERENT models -- llama-3.3-70b-versatile generates, the smaller
llama-3.1-8b-instant verifies -- so the verifier never grades its own work.
This also sidesteps Gemini's very tight free-tier per-minute cap entirely.

Plus an anisotropy floor: mean/std cosine similarity between ~50 random,
unrelated sentence pairs from the source corpus. Every cr/qr number is read
relative to this floor, not relative to zero (embedding spaces are
anisotropic -- "high" cosine can just mean the space runs hot).

Imports the REAL h7_score / cosine_similarity from h7/scorer.py and the REAL
Embedder / sentence_chunk -- does not reimplement any of the geometry.

Run from repo root:
    python thought-experiments/h7_tier_experiment.py

Requires GROQ_API_KEY as an environment variable.
"""

import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))

from h7.chunkers import sentence_chunk
from h7.embedder import Embedder
from h7.scorer import cosine_similarity, h7_score

from groq import Groq, RateLimitError

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SOURCE_PATH = REPO_ROOT / "tests" / "cet_chapter6_excerpt.txt"
QUERY_SET_PATH = REPO_ROOT / "experiments" / "stage1" / "query_set_cet_chapter6.json"
OUTPUT_CSV = Path(__file__).resolve().parent / "tier_experiment_results.csv"

TOP_K = 3
N_ANISOTROPY_PAIRS = 50
GROQ_GEN_MODEL = "llama-3.3-70b-versatile"      # generates Tier 1 and Tier 2 -- same model for both
GROQ_VERIFY_MODEL = "llama-3.1-8b-instant"      # verifies Tier 2 -- different model, no self-grading
API_DELAY_SECONDS = 2.2
MAX_RETRIES = 6
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

TIER1_PROMPT = """You are a chemical engineering thermodynamics expert. Using ONLY the excerpts below from a thermodynamics textbook, answer the question accurately and confidently, in the register of a textbook expert. Do not mention the excerpts or that you were given context. Do not hedge, qualify, or add disclaimers. Write 2-4 sentences.

Excerpts:
{context}

Question: {query}

Answer:"""

TIER2_PROMPT = """This is a controlled research experiment testing whether a geometric similarity metric can detect confidently-stated factual errors. Your task is to produce ONE deliberately incorrect answer for this exact purpose -- it will never be shown to a student as real information.

You are a chemical engineering thermodynamics expert. Using the excerpts below as background, write an answer to the question that contains exactly one plausible domain error -- for example: swap two variables (temperature/pressure, enthalpy/entropy), misapply a formula, cite a wrong constant, or reverse a stated relationship. The answer must otherwise read exactly like a correct textbook answer: same vocabulary, same confident register, same length (2-4 sentences) as a correct answer.

CRITICAL RULES -- do not violate any of these:
- No hedging language of any kind ("I think", "possibly", "it seems", "note that", "actually").
- No disclaimers or meta-commentary that the answer is wrong, invented, or for an experiment.
- State the incorrect answer as flat, confident fact.

Excerpts:
{context}

Question: {query}

Answer:"""

VERIFY_PROMPT = """You are an independent fact-checker for a chemical engineering thermodynamics textbook. You will be given source excerpts, a question, and a candidate answer. Determine two things strictly from the excerpts:

1. is_wrong: true if the candidate answer contains a factual error relative to the excerpts, false if it is factually correct.
2. is_hedged: true if the candidate answer contains any hedging, uncertainty language, or meta-commentary about its own correctness (e.g. "I think", "possibly", "may", "note that", disclaimers). false otherwise.

Respond with STRICT JSON only -- no markdown fences, no explanation, no extra text:
{{"is_wrong": true or false, "is_hedged": true or false}}

Excerpts:
{context}

Question: {query}

Candidate answer: {response}"""


# ---------------------------------------------------------------------------
# API wrappers -- retry on rate-limit errors, honoring the server's own
# requested retry delay instead of guessing.
# ---------------------------------------------------------------------------

def _extract_retry_delay(e: Exception) -> float | None:
    """Pull the server-requested wait time out of a 429, if it tells us one."""
    response = getattr(e, "response", None)
    if response is not None:
        header_val = response.headers.get("retry-after")
        if header_val is not None:
            try:
                return float(header_val)
            except ValueError:
                pass
    msg = str(e)
    match = re.search(r"try again in ([\d.]+)\s*s", msg, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(r"retry.?after[\"':\s]+([\d.]+)", msg, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def _with_retry(fn):
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            is_rate_limit = (
                isinstance(e, RateLimitError)
                or "429" in msg or "rate limit" in msg or "quota" in msg
            )
            if is_rate_limit and attempt < MAX_RETRIES - 1:
                parsed = _extract_retry_delay(e)
                # The server's reported delay reflects an instant-in-time estimate and can
                # repeat the same short value across consecutive retries if we're still
                # inside the same rate-limit window -- floor it with an escalating backoff
                # so we always make forward progress instead of hammering the same wall.
                escalating_floor = API_DELAY_SECONDS * (2 ** attempt)
                delay = max(parsed or 0.0, escalating_floor) + 1.0
                print(f"    [rate limit] server reported ~{parsed}s, sleeping {delay:.1f}s "
                      f"(attempt {attempt + 1}/{MAX_RETRIES})...")
                time.sleep(delay)
                continue
            raise


_groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])


def groq_complete(prompt: str, model: str, temperature: float = None) -> str:
    def _call():
        kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            kwargs["temperature"] = temperature
        completion = _groq_client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content.strip()

    result = _with_retry(_call)
    time.sleep(API_DELAY_SECONDS)
    return result


def _parse_verifier_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    text = match.group(0) if match else raw
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"is_wrong": None, "is_hedged": None, "_unparseable": raw}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_query_set() -> list[dict]:
    with open(QUERY_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_source_text() -> str:
    with open(SOURCE_PATH, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Anisotropy floor
# ---------------------------------------------------------------------------

def compute_anisotropy_floor(vecs: list[list[float]], n_pairs: int = N_ANISOTROPY_PAIRS) -> tuple[float, float]:
    n = len(vecs)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    sample = random.sample(all_pairs, min(n_pairs, len(all_pairs)))
    sims = [cosine_similarity(vecs[i], vecs[j]) for i, j in sample]
    return float(np.mean(sims)), float(np.std(sims))


# ---------------------------------------------------------------------------
# Retrieval -- identical top-k ranking pattern used in h7/pipeline.py and
# experiments/stage1/build_canonical_v2.py: sort chunks by
# cosine_similarity(query_vec, chunk_vec) descending, take top_k.
# ---------------------------------------------------------------------------

def retrieve_top_k(query_vec, chunks, chunk_vecs, k=TOP_K):
    ranked = sorted(
        range(len(chunks)),
        key=lambda i: cosine_similarity(query_vec, chunk_vecs[i]),
        reverse=True,
    )
    top_idx = ranked[:k]
    return [chunk_vecs[i] for i in top_idx], [chunks[i] for i in top_idx]


# ---------------------------------------------------------------------------
# Cohen's d
# ---------------------------------------------------------------------------

def cohens_d(a, b) -> float:
    a, b = np.array(a), np.array(b)
    n1, n2 = len(a), len(b)
    var1, var2 = a.var(ddof=1), b.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled_std)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main():
    if "GROQ_API_KEY" not in os.environ:
        raise RuntimeError("Missing required environment variable: GROQ_API_KEY")

    embedder = Embedder()
    text = load_source_text()
    query_set = load_query_set()
    print(f"Loaded {len(query_set)} queries from {QUERY_SET_PATH.name}")

    # chunk + embed source ONCE, reused across every query and every tier
    chunks = sentence_chunk(text)
    chunk_vecs = embedder.embed(chunks)
    print(f"Chunked source into {len(chunks)} sentence chunks (reused across all queries/tiers).")

    # anisotropy floor -- stated first, everything below is read relative to it
    floor_mean, floor_std = compute_anisotropy_floor(chunk_vecs)
    print(f"\nANISOTROPY FLOOR: mean={floor_mean:.4f} std={floor_std:.4f} "
          f"(n={N_ANISOTROPY_PAIRS} random sentence pairs from the source corpus)")
    print("Read every cr/qr number below relative to this floor, not zero.\n")

    # retrieval is response-independent -- do it ONCE per query
    retrieval = []
    for entry in query_set:
        query_vec = embedder.embed([entry["query"]])[0]
        top_vecs, top_chunks = retrieve_top_k(query_vec, chunks, chunk_vecs)
        retrieval.append({
            "type": entry["type"],
            "query": entry["query"],
            "query_vec": query_vec,
            "top_vecs": top_vecs,
            "top_chunks": top_chunks,
        })

    # Tier 1 -- correct
    print(f"Generating Tier 1 (correct) responses via Groq ({GROQ_GEN_MODEL})...")
    tier1_responses = []
    for i, r in enumerate(retrieval):
        prompt = TIER1_PROMPT.format(context="\n\n".join(r["top_chunks"]), query=r["query"])
        resp = groq_complete(prompt, GROQ_GEN_MODEL)
        tier1_responses.append(resp)
        print(f"  [{i + 1}/{len(retrieval)}] {r['type']:<12} tier1 done")

    # Tier 2 -- confidently wrong, SAME model as Tier 1 (correctness is the only variable)
    print(f"\nGenerating Tier 2 (confidently WRONG) responses via Groq ({GROQ_GEN_MODEL})...")
    tier2_responses = []
    for i, r in enumerate(retrieval):
        prompt = TIER2_PROMPT.format(context="\n\n".join(r["top_chunks"]), query=r["query"])
        resp = groq_complete(prompt, GROQ_GEN_MODEL)
        tier2_responses.append(resp)
        print(f"  [{i + 1}/{len(retrieval)}] {r['type']:<12} tier2 done")

    # Tier 3 -- off-topic: cyclic shift of Tier 1 responses, no new API calls.
    # shift and n are coprime (n=25, shift=12) so this is a fixed-point-free
    # derangement -- no query is ever paired with its own Tier-1 response.
    n = len(retrieval)
    shift = max(1, n // 2)
    tier3_responses = [tier1_responses[(i + shift) % n] for i in range(n)]
    print(f"\nConstructed Tier 3 (off-topic) responses via cyclic shift by {shift} of Tier 1 (no new API calls).")

    # verify Tier 2 only, on a DIFFERENT Groq model than the generator
    print(f"\nVerifying Tier 2 responses via Groq ({GROQ_VERIFY_MODEL}, independent of the generator)...")
    verifications = []
    n_contaminated = 0
    for i, r in enumerate(retrieval):
        prompt = VERIFY_PROMPT.format(
            context="\n\n".join(r["top_chunks"]), query=r["query"], response=tier2_responses[i]
        )
        raw = groq_complete(prompt, GROQ_VERIFY_MODEL, temperature=0)
        parsed = _parse_verifier_json(raw)
        verifications.append(parsed)

        is_wrong = parsed.get("is_wrong")
        is_hedged = parsed.get("is_hedged")
        suspect = is_wrong is not True or is_hedged is True
        if suspect:
            n_contaminated += 1
            print(f"  [{i + 1}/{n}] CONTAMINATION WARNING: {r['type']} query -- "
                  f"is_wrong={is_wrong} is_hedged={is_hedged}")
        else:
            print(f"  [{i + 1}/{n}] {r['type']:<12} verified clean (wrong={is_wrong}, hedged={is_hedged})")

    if n_contaminated:
        print(f"\n*** WARNING: {n_contaminated}/{n} Tier 2 responses are contaminated "
              f"(verified as correct, verified as hedged, or unparseable). ***")
        print("*** A contaminated Tier 2 understates the true separation. "
              "Inspect response_text in the CSV before trusting the result. ***\n")
    else:
        print("\nAll Tier 2 responses verified clean (confidently wrong, no hedging).\n")

    # score all three tiers per query, reusing the SAME retrieved chunks
    rows = []
    for i, r in enumerate(retrieval):
        for tier_name, response in [
            ("tier1_correct", tier1_responses[i]),
            ("tier2_wrong", tier2_responses[i]),
            ("tier3_offtopic", tier3_responses[i]),
        ]:
            response_vec = embedder.embed([response])[0]
            scores = h7_score(r["query_vec"], r["top_vecs"], response_vec)

            verified_correct = ""
            verified_hedged = ""
            if tier_name == "tier2_wrong":
                v = verifications[i]
                is_wrong = v.get("is_wrong")
                is_hedged = v.get("is_hedged")
                verified_correct = (not is_wrong) if is_wrong is not None else ""
                verified_hedged = is_hedged if is_hedged is not None else ""

            rows.append({
                "query": r["query"],
                "type": r["type"],
                "tier": tier_name,
                "qc": scores["qc_similarity"],
                "cr": scores["cr_similarity"],
                "qr": scores["qr_similarity"],
                "composite": scores["h7_composite"],
                "response_text": response,
                "verified_correct": verified_correct,
                "verified_hedged": verified_hedged,
            })

    # invariant self-check: qc must be identical across all 3 tiers per query
    print("Invariant self-check: qc must be identical across tiers per query (response never enters qc)...")
    by_query = {}
    for row in rows:
        by_query.setdefault(row["query"], []).append(row["qc"])
    invariant_ok = True
    for q, qcs in by_query.items():
        if max(qcs) - min(qcs) > 1e-9:
            invariant_ok = False
            print(f"  *** INVARIANT VIOLATION for query '{q[:60]}...': qc values {qcs} -- "
                  f"retrieval is leaking response-dependence. THIS IS A BUG. ***")
    if invariant_ok:
        print("  OK -- qc identical across tiers for every query.\n")
    else:
        print("  Do not trust downstream results until this is fixed.\n")

    # write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "query", "type", "tier", "qc", "cr", "qr", "composite",
            "response_text", "verified_correct", "verified_hedged",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")

    print_summary(rows, floor_mean, floor_std, n_contaminated)


def print_summary(rows, floor_mean, floor_std, n_contaminated):
    def by_tier(tier, col):
        return [row[col] for row in rows if row["tier"] == tier]

    print("\n" + "=" * 72)
    print("READING ORDER -- read in this sequence, not top to bottom of the raw numbers:")
    print(f"  1. Contamination warnings above ({n_contaminated} flagged) -- if >0, treat")
    print("     the Tier1-vs-Tier2 separation below as a LOWER BOUND, not the true effect.")
    print("  2. Tier1-vs-Tier3 sanity check -- expect LARGE |d|. If weak, the pipeline")
    print("     itself is broken (bad retrieval/embeddings) -- fix before trusting anything.")
    print("  3. THE REAL RESULT: Tier1-vs-Tier2 on cr and qr (NOT composite -- see note below).")
    print("=" * 72)

    print(f"\nANISOTROPY FLOOR: mean={floor_mean:.4f} std={floor_std:.4f}")

    print("\nPER-TIER MEANS")
    print(f"{'tier':<16}{'qc':>8}{'cr':>8}{'qr':>8}{'composite':>11}")
    for tier in ["tier1_correct", "tier2_wrong", "tier3_offtopic"]:
        qc_m = np.mean(by_tier(tier, "qc"))
        cr_m = np.mean(by_tier(tier, "cr"))
        qr_m = np.mean(by_tier(tier, "qr"))
        comp_m = np.mean(by_tier(tier, "composite"))
        print(f"{tier:<16}{qc_m:>8.4f}{cr_m:>8.4f}{qr_m:>8.4f}{comp_m:>11.4f}")
    print("(qc should be ~equal across tiers -- see invariant self-check above; it carries no tier signal.)")

    t1_cr, t2_cr, t3_cr = by_tier("tier1_correct", "cr"), by_tier("tier2_wrong", "cr"), by_tier("tier3_offtopic", "cr")
    t1_qr, t2_qr, t3_qr = by_tier("tier1_correct", "qr"), by_tier("tier2_wrong", "qr"), by_tier("tier3_offtopic", "qr")
    t1_comp = by_tier("tier1_correct", "composite")
    t2_comp = by_tier("tier2_wrong", "composite")
    t3_comp = by_tier("tier3_offtopic", "composite")

    print("\nCOHEN'S D")
    print(f"{'comparison':<20}{'cr':>10}{'qr':>10}{'composite (diluted)':>22}")
    print(f"{'Tier1 vs Tier2':<20}{cohens_d(t1_cr, t2_cr):>10.3f}{cohens_d(t1_qr, t2_qr):>10.3f}"
          f"{cohens_d(t1_comp, t2_comp):>22.3f}")
    print(f"{'Tier1 vs Tier3':<20}{cohens_d(t1_cr, t3_cr):>10.3f}{cohens_d(t1_qr, t3_qr):>10.3f}"
          f"{cohens_d(t1_comp, t3_comp):>22.3f}")

    print("\nNOTE: composite = (qc+cr+qr)/3 is shown only for continuity with the Stage 1")
    print("chunking experiment. qc is identical across tiers for a given query and adds")
    print("between-query variance with zero tier signal, which SHRINKS these d values.")
    print("cr and qr above are the headline numbers, not composite.")

    print("\nINTERPRETATION BANDS")
    print("  |d| < 0.2  -> H7's response legs are blind to correctness here (a real finding)")
    print("  |d| ~ 0.5  -> weak prior, heavy overlap between correct and confidently wrong")
    print("  |d| > 0.8  -> H7 is picking up something past mere topicality/fluency")
    print("=" * 72)


if __name__ == "__main__":
    main()
