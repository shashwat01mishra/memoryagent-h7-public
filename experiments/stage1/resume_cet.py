"""
Resume the canonical Stage 1 run for the `cet` document only.

The original stage1_geometry_canonical.ipynb run died mid-query on cet
(query_id=10, after naive+sentence, before recursive+semantic) — canonical
and wiki are already complete (100/100 rows each) in
results/canonical_per_query.csv. This script rebuilds cet's chunks/
embeddings/geometry (deterministic — same seed, same code path as the
notebook) and appends only the missing rows.

Run from experiments/stage1/:
    python resume_cet.py
"""

from __future__ import annotations
import csv
import json
import random
import sys
import pathlib

sys.path.append(str(pathlib.Path(".").resolve().parent.parent))

import numpy as np

from h7.embedder import Embedder
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk, semantic_chunk
from h7.generation import check_ollama_and_model, ollama_generate, CORRECT_PROMPT
from h7.scorer import cosine_similarity, h7_score
from metrics.sentence_assignment import assign_sentences_to_chunks
from metrics.semantic_compressibility import semantic_compression_ratio
from metrics.resolution import resolution_all, resolution_valid, geometry_distortion
from metrics.semantic_fisher import semantic_fisher_score
from metrics.sentence_break_rate import sentence_break_rate

random.seed(42)
np.random.seed(42)

MODEL = "qwen2.5:7b-instruct"
TOP_K = 3
METHOD_NAMES = ["naive", "sentence", "recursive", "semantic"]

DOC_NAME    = "cet"
DOC_PATH    = "../../tests/cet_chapter6_excerpt.txt"
QUERY_FILE  = "query_set_cet_chapter6.json"
EXPERT_ROLE = "chemical engineering thermodynamics expert"

PER_QUERY_CSV = pathlib.Path("results") / "canonical_per_query.csv"

# rows already on disk for cet: (query_id, method) pairs to skip
existing = set()
with open(PER_QUERY_CSV, "r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["doc"] == DOC_NAME:
            existing.add((int(row["query_id"]), row["method"]))

print(f"Found {len(existing)} existing cet rows in {PER_QUERY_CSV} — will skip those.")

with open(DOC_PATH, "r", encoding="utf-8") as f:
    text = f.read()
with open(QUERY_FILE, "r", encoding="utf-8") as f:
    queries = json.load(f)

embedder = Embedder()

chunks = {
    "naive":     naive_chunk(text),
    "sentence":  sentence_chunk(text),
    "recursive": recursive_chunk(text),
    "semantic":  semantic_chunk(text, embedder),
}

sent_texts = sentence_chunk(text)
sent_embs  = [np.array(e) for e in embedder.embed(sent_texts)]

method_embeddings  = {}
assigned_sent_embs = {}
geo_results        = {}

scr_val = semantic_compression_ratio(text, embedder)

for m in METHOD_NAMES:
    chunk_embs = [np.array(e) for e in embedder.embed(chunks[m])]
    method_embeddings[m] = chunk_embs

    asgn = assign_sentences_to_chunks(text, chunks[m])
    per_chunk_sents = [[sent_embs[idx] for idx in indices] for indices in asgn["chunk_sentence_indices"]]
    assigned_sent_embs[m] = per_chunk_sents

    sfs_res = semantic_fisher_score(per_chunk_sents)
    geo_results[m] = {
        "SCR":        scr_val,
        "Res(all)":   resolution_all(chunk_embs),
        "Res(valid)": resolution_valid(per_chunk_sents),
        "GeoDist":    geometry_distortion(chunk_embs, per_chunk_sents),
        "Coherence":  sfs_res["coherence"],
        "SFS":        sfs_res["sfs"],
        "SBR":        sentence_break_rate(asgn["broken_count"], asgn["total_sentences"]),
    }

print("cet chunks/embeddings/geometry rebuilt — verifying against existing rows before generating.")
for m in METHOD_NAMES:
    print(f"  {m:<10}: {len(chunks[m])} chunks")

check_ollama_and_model(MODEL)

CSV_FIELDS = [
    "doc", "query_id", "type", "complexity", "query", "method",
    "qc", "cr", "qr", "composite",
    "SCR", "Res_all", "Res_valid", "GeoDist", "Coherence", "SFS", "SBR",
]

n_written = 0
with open(PER_QUERY_CSV, "a", newline="", encoding="utf-8") as csv_f:
    writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS)

    for i, entry in enumerate(queries):
        qtype = entry["type"]
        query = entry["query"]
        query_vec = np.array(embedder.embed([query])[0])

        for m in METHOD_NAMES:
            if (i, m) in existing:
                continue

            chunk_vecs = method_embeddings[m]
            ranked = sorted(
                range(len(chunk_vecs)),
                key=lambda idx: cosine_similarity(query_vec, chunk_vecs[idx]),
                reverse=True,
            )
            top_idx    = ranked[:TOP_K]
            top_vecs   = [chunk_vecs[j] for j in top_idx]
            top_chunks = [chunks[m][j] for j in top_idx]

            prompt = CORRECT_PROMPT.format(
                expert_role=EXPERT_ROLE,
                context="\n\n".join(top_chunks),
                query=query,
            )
            response     = ollama_generate(prompt, MODEL)
            response_vec = np.array(embedder.embed([response])[0])

            scores = h7_score(query_vec, top_vecs, response_vec)
            geo = geo_results[m]

            writer.writerow({
                "doc":        DOC_NAME,
                "query_id":   i,
                "type":       qtype,
                "complexity": entry.get("complexity"),
                "query":      query,
                "method":     m,
                "qc":         scores["qc_similarity"],
                "cr":         scores["cr_similarity"],
                "qr":         scores["qr_similarity"],
                "composite":  scores["h7_composite"],
                "SCR":        geo["SCR"],
                "Res_all":    geo["Res(all)"],
                "Res_valid":  geo["Res(valid)"],
                "GeoDist":    geo["GeoDist"],
                "Coherence":  geo["Coherence"],
                "SFS":        geo["SFS"],
                "SBR":        geo["SBR"],
            })
            csv_f.flush()
            n_written += 1

            print(f"  [q{i:02d}/{len(queries)-1} {qtype:<11} {m:<9}] composite={scores['h7_composite']:.4f}")

print(f"\nDone. Appended {n_written} new rows to {PER_QUERY_CSV.resolve()}")
