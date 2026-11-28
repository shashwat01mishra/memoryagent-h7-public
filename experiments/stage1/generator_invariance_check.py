"""
Stage 1 redo — generator invariance spot-check (F3/F8 step 2).

Question: does the sentence>semantic / sentence>recursive ordering found
with qwen2.5:7b-instruct (local Ollama) hold up with a second, unrelated
generator? Mirrors the check Stage 3 ran before trusting its cr/qr
asymmetry (Qwen-7B-local vs Llama-70B-Groq).

Holds the prompt template, retrieval (top-3 chunks), and chunk embeddings
IDENTICAL to the canonical run (h7/generation.py's CORRECT_PROMPT) — the
generator is the only thing that changes. Reuses groq_complete's retry
logic from thought-experiments/h7_tier_experiment.py (that file is marked
dead/superseded, but the Groq calling code is still the reference impl).

Selects ~4 queries per query type (16 total) from across the three docs,
deterministic (seed 42), regenerates sentence/semantic/recursive responses
via Groq llama-3.3-70b-versatile (temp=0, matching the canonical run's
temp=0), and writes results/generator_invariance_groq.csv.

Run from experiments/stage1/:
    python generator_invariance_check.py
"""

from __future__ import annotations
import csv
import json
import os
import random
import re
import sys
import time
import pathlib

sys.path.append(str(pathlib.Path(".").resolve().parent.parent))

import numpy as np
from dotenv import load_dotenv
load_dotenv(pathlib.Path("../../.env"))

from groq import Groq, RateLimitError

from h7.embedder import Embedder
from h7.chunkers import sentence_chunk, recursive_chunk, semantic_chunk
from h7.generation import CORRECT_PROMPT
from h7.scorer import cosine_similarity, h7_score

random.seed(42)
np.random.seed(42)

GROQ_MODEL = "llama-3.3-70b-versatile"
API_DELAY_SECONDS = 2.2
MAX_RETRIES = 6
TOP_K = 3
METHOD_NAMES = ["sentence", "recursive", "semantic"]  # naive excluded — not part of the F3/F8 comparisons

DOCS = {
    "canonical": {
        "path":        "../../tests/sample.txt",
        "query_file":  "query_set_canonical.json",
        "expert_role": "chemical engineering thermodynamics expert",
    },
    "wiki": {
        "path":        "../../tests/wiki_thermo.txt",
        "query_file":  "query_set_wiki.json",
        "expert_role": "thermodynamics expert",
    },
    "cet": {
        "path":        "../../tests/cet_chapter6_excerpt.txt",
        "query_file":  "query_set_cet_chapter6.json",
        "expert_role": "chemical engineering thermodynamics expert",
    },
}

_groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])


def _extract_retry_delay(e):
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
    return None


def groq_generate(prompt: str, model: str) -> str:
    for attempt in range(MAX_RETRIES):
        try:
            completion = _groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            result = completion.choices[0].message.content.strip()
            time.sleep(API_DELAY_SECONDS)
            return result
        except Exception as e:
            msg = str(e).lower()
            is_rate_limit = isinstance(e, RateLimitError) or "429" in msg or "rate limit" in msg
            if is_rate_limit and attempt < MAX_RETRIES - 1:
                delay = max(_extract_retry_delay(e) or 0.0, API_DELAY_SECONDS * (2 ** attempt)) + 1.0
                print(f"    [rate limit] sleeping {delay:.1f}s (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(delay)
                continue
            raise
    raise RuntimeError(f"Groq generate failed after {MAX_RETRIES} retries")


# ---------------------------------------------------------------------------
# Load docs, queries, rebuild chunks/embeddings (deterministic, same as canonical run)
# ---------------------------------------------------------------------------

embedder = Embedder()

doc_texts, doc_queries = {}, {}
for doc_name, cfg in DOCS.items():
    with open(cfg["path"], "r", encoding="utf-8") as f:
        doc_texts[doc_name] = f.read()
    with open(cfg["query_file"], "r", encoding="utf-8") as f:
        doc_queries[doc_name] = json.load(f)

all_chunks, method_embeddings = {}, {}
for doc_name, text in doc_texts.items():
    chunks = {
        "sentence":  sentence_chunk(text),
        "recursive": recursive_chunk(text),
        "semantic":  semantic_chunk(text, embedder),
    }
    all_chunks[doc_name] = chunks
    method_embeddings[doc_name] = {
        m: [np.array(e) for e in embedder.embed(chunks[m])] for m in METHOD_NAMES
    }

# ---------------------------------------------------------------------------
# Stratified subset: ~4 queries per type, spread across docs, deterministic
# ---------------------------------------------------------------------------

QTYPES = ["definition", "procedure", "concept", "comparison"]
candidates = {qt: [] for qt in QTYPES}
for doc_name, queries in doc_queries.items():
    for i, entry in enumerate(queries):
        candidates[entry["type"]].append((doc_name, i, entry))

subset = []
for qt in QTYPES:
    pool = candidates[qt]
    random.shuffle(pool)
    n_take = 4
    subset.extend(pool[:n_take])

print(f"Subset: {len(subset)} queries across {len(QTYPES)} types")
for doc_name, i, entry in subset:
    print(f"  {doc_name:<10} q{i:<3} {entry['type']:<11} {entry['query'][:60]}")

# ---------------------------------------------------------------------------
# Generate with Groq, score, write CSV
# ---------------------------------------------------------------------------

OUT_CSV = pathlib.Path("results") / "generator_invariance_groq.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

CSV_FIELDS = ["doc", "query_id", "type", "query", "method", "generator", "qc", "cr", "qr", "composite"]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as csv_f:
    writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS)
    writer.writeheader()

    for doc_name, i, entry in subset:
        qtype = entry["type"]
        query = entry["query"]
        expert_role = DOCS[doc_name]["expert_role"]
        query_vec = np.array(embedder.embed([query])[0])

        for m in METHOD_NAMES:
            chunks = all_chunks[doc_name][m]
            chunk_vecs = method_embeddings[doc_name][m]
            ranked = sorted(
                range(len(chunk_vecs)),
                key=lambda idx: cosine_similarity(query_vec, chunk_vecs[idx]),
                reverse=True,
            )
            top_idx = ranked[:TOP_K]
            top_vecs = [chunk_vecs[j] for j in top_idx]
            top_chunks = [chunks[j] for j in top_idx]

            prompt = CORRECT_PROMPT.format(
                expert_role=expert_role,
                context="\n\n".join(top_chunks),
                query=query,
            )
            response = groq_generate(prompt, GROQ_MODEL)
            response_vec = np.array(embedder.embed([response])[0])

            scores = h7_score(query_vec, top_vecs, response_vec)
            writer.writerow({
                "doc": doc_name, "query_id": i, "type": qtype, "query": query,
                "method": m, "generator": "groq_llama70b",
                "qc": scores["qc_similarity"], "cr": scores["cr_similarity"],
                "qr": scores["qr_similarity"], "composite": scores["h7_composite"],
            })
            csv_f.flush()
            print(f"  [{doc_name}/q{i} {qtype:<11} {m:<9}] composite={scores['h7_composite']:.4f}")

print(f"\nDone. Wrote {len(subset) * len(METHOD_NAMES)} rows to {OUT_CSV.resolve()}")
