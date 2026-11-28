"""
Build experiments/stage1/stage1_geometry_canonical.ipynb (two-document version).

Run from the project root:
    python experiments/stage1/build_canonical_v2.py
"""

import pathlib
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

# ---------------------------------------------------------------------------
# Cell sources
# ---------------------------------------------------------------------------

BANNER = (
    "Canonical Stage 1 extension. "
    "25 queries x 4 chunkers x 2 documents. "
    "Compare against stage1_geometry.ipynb (pilot, 8 queries, CET only)."
)

S0_MD = (
    "# Section 0 — Setup\n"
    "Imports, constants, embedder initialization. "
    "Load both documents and print environment versions."
)

S0_CODE = r"""
from __future__ import annotations
import sys
import pathlib
sys.path.append(str(pathlib.Path(".").resolve().parent.parent))

import csv
import json
import random
import numpy as np
import scipy.stats
from collections import defaultdict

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

MODEL = "qwen2.5:7b-instruct"  # local Ollama, matches Stage 3's driver — see h7/generation.py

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

doc_texts = {}
doc_queries = {}
for doc_name, cfg in DOCS.items():
    with open(cfg["path"], "r", encoding="utf-8") as f:
        doc_texts[doc_name] = f.read()
    with open(cfg["query_file"], "r", encoding="utf-8") as f:
        doc_queries[doc_name] = json.load(f)

embedder = Embedder()

import sentence_transformers
print(f"Python: {sys.version.split(' ')[0]}")
print(f"numpy: {np.__version__}")
print(f"sentence-transformers: {sentence_transformers.__version__}")
print(f"scipy: {scipy.__version__}")
print()
for doc_name in DOCS:
    print(f"  {doc_name:10}: {len(doc_texts[doc_name])} chars | {len(doc_queries[doc_name])} queries")
""".lstrip()

S1_MD = (
    "# Section 1 — Chunking\n"
    "Run all four methods on both documents. "
    "Print chunk counts as a table: rows = methods, columns = documents."
)

S1_CODE = r"""
METHOD_NAMES = ["naive", "sentence", "recursive", "semantic"]

all_chunks = {}  # all_chunks[doc_name][method_name] = list[str]

for doc_name, text in doc_texts.items():
    all_chunks[doc_name] = {
        "naive":     naive_chunk(text),
        "sentence":  sentence_chunk(text),
        "recursive": recursive_chunk(text),
        "semantic":  semantic_chunk(text, embedder),
    }

doc_names = list(DOCS.keys())
print(f"{'Method':<12}" + "".join(f"  {d.upper():>12}" for d in doc_names))
print("-" * (12 + 14 * len(doc_names)))
for m in METHOD_NAMES:
    row = f"{m:<12}"
    for d in doc_names:
        row += f"  {len(all_chunks[d][m]):>12}"
    print(row)
""".lstrip()

S2_MD = (
    "# Section 2 — Embeddings & Assignment\n"
    "For each (document, method) pair: embed chunk texts, get sentence spans, "
    "assign sentence-level embeddings to chunks. "
    "Results stored in nested dicts keyed by (doc_name, method_name)."
)

S2_CODE = r"""
# sentence embeddings per document (needed for sentence assignment)
doc_sentence_embeddings = {}
for doc_name, text in doc_texts.items():
    sents = sentence_chunk(text)
    doc_sentence_embeddings[doc_name] = [np.array(e) for e in embedder.embed(sents)]

# per-(doc, method) storage
method_embeddings   = {}   # method_embeddings[doc][method] = list[np.ndarray]
assigned_sent_embs  = {}   # assigned_sent_embs[doc][method] = list[list[np.ndarray]]
assignments         = {}   # assignments[doc][method] = assign dict

for doc_name, text in doc_texts.items():
    method_embeddings[doc_name]  = {}
    assigned_sent_embs[doc_name] = {}
    assignments[doc_name]        = {}
    sent_embs = doc_sentence_embeddings[doc_name]

    for m in METHOD_NAMES:
        chunks    = all_chunks[doc_name][m]
        chunk_embs = [np.array(e) for e in embedder.embed(chunks)]
        method_embeddings[doc_name][m] = chunk_embs

        asgn = assign_sentences_to_chunks(text, chunks)
        assignments[doc_name][m] = asgn

        per_chunk_sents = []
        for indices in asgn["chunk_sentence_indices"]:
            per_chunk_sents.append([sent_embs[idx] for idx in indices])
        assigned_sent_embs[doc_name][m] = per_chunk_sents

print("Embeddings ready.")
for doc_name in doc_names:
    print(f"\n  {doc_name.upper()}:")
    for m in METHOD_NAMES:
        a = assignments[doc_name][m]
        print(
            f"    {m:<10}: {len(method_embeddings[doc_name][m]):>3} chunk vecs | "
            f"{a['total_sentences']:>3} sentences | {a['broken_count']:>3} broken"
        )
""".lstrip()

S3_MD = "# Section 3 — Metric Computation"

S3A_MD = (
    "## 3a — Document-level geometry metrics\n"
    "SCR, Res(all), Res(valid), GeoDist, SFS, SBR computed once per "
    "(document, method) pair. Independent of query."
)

S3A_CODE = r'''
def fmt(v):
    """Format float; shows 'nan' for NaN."""
    try:
        return "nan" if np.isnan(float(v)) else f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)

geo_results = {}  # geo_results[doc][method] = dict of metric values

for doc_name, text in doc_texts.items():
    scr_val = semantic_compression_ratio(text, embedder)
    geo_results[doc_name] = {}

    for m in METHOD_NAMES:
        chunk_vecs   = method_embeddings[doc_name][m]
        asgn_sents   = assigned_sent_embs[doc_name][m]
        a            = assignments[doc_name][m]
        sfs_res      = semantic_fisher_score(asgn_sents)

        geo_results[doc_name][m] = {
            "SCR":        scr_val,
            "Res(all)":   resolution_all(chunk_vecs),
            "Res(valid)": resolution_valid(asgn_sents),
            "GeoDist":    geometry_distortion(chunk_vecs, asgn_sents),
            "Coherence":  sfs_res["coherence"],
            "SFS":        sfs_res["sfs"],
            "SFS_reason": sfs_res.get("reason"),
            "SBR":        sentence_break_rate(a["broken_count"], a["total_sentences"]),
        }

for doc_name in doc_names:
    print(f"\n=== {doc_name.upper()} — Geometry Metrics ===")
    hdr = f"{'Method':<11}| {'SCR':>7} | {'Res(all)':>9} | {'Res(valid)':>10} | {'GeoDist':>8} | {'Coherence':>9} | {'SFS':>8} | {'SBR':>6}"
    print(hdr)
    print("-" * len(hdr))
    for m in METHOD_NAMES:
        r = geo_results[doc_name][m]
        print(
            f"{m:<11}| {fmt(r['SCR']):>7} | {fmt(r['Res(all)']):>9} | "
            f"{fmt(r['Res(valid)']):>10} | {fmt(r['GeoDist']):>8} | "
            f"{fmt(r['Coherence']):>9} | {fmt(r['SFS']):>8} | {fmt(r['SBR']):>6}"
        )
        if r["SFS_reason"]:
            print(f"  -> SFS_reason: {r['SFS_reason']}")
'''.lstrip()

S3B_MD = (
    "## 3b — H7 across 25 queries × 2 documents\n\n"
    "Query sets are document-specific:\n"
    "- CET queries from `tests/test_query_types.py` → `query_set_canonical.json`\n"
    "- Wikipedia queries from `tests/test_wiki_h7.py` → `query_set_wiki.json`\n\n"
    "Type labels were assigned by the project author in those source files following "
    "the TE-004 type definitions. No relabeling performed here.\n\n"
    "Pre-computed chunk embeddings are reused across all queries — "
    "only the query and response vectors are embedded per call.\n\n"
    "Every (doc, query, method) row is written to "
    "`results/canonical_per_query.csv` and flushed immediately after scoring, "
    "so a crash mid-run loses at most one row and the raw data behind any "
    "pooled mean is always reconstructable — same standard Stage 3 already set."
)

S3B_CODE = r"""
TOP_K = 3

check_ollama_and_model(MODEL)

PER_QUERY_CSV = pathlib.Path("results") / "canonical_per_query.csv"
PER_QUERY_CSV.parent.mkdir(parents=True, exist_ok=True)

CSV_FIELDS = [
    "doc", "query_id", "type", "complexity", "query", "method",
    "qc", "cr", "qr", "composite",
    "SCR", "Res_all", "Res_valid", "GeoDist", "Coherence", "SFS", "SBR",
]

h7_per_query = {}  # h7_per_query[doc_name] = list of row dicts

with open(PER_QUERY_CSV, "w", newline="", encoding="utf-8") as csv_f:
    writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS)
    writer.writeheader()

    for doc_name in doc_names:
        queries     = doc_queries[doc_name]
        expert_role = DOCS[doc_name]["expert_role"]
        rows        = []

        print(
            f"\nComputing H7: {doc_name.upper()} | {len(queries)} queries x {len(METHOD_NAMES)} methods "
            f"(real generation via Ollama {MODEL}) ..."
        )

        for i, entry in enumerate(queries):
            qtype = entry["type"]
            query = entry["query"]

            query_vec = np.array(embedder.embed([query])[0])
            row = {"type": qtype, "complexity": entry.get("complexity"), "query": query}

            for m in METHOD_NAMES:
                chunks     = all_chunks[doc_name][m]
                chunk_vecs = method_embeddings[doc_name][m]
                ranked = sorted(
                    range(len(chunk_vecs)),
                    key=lambda idx: cosine_similarity(query_vec, chunk_vecs[idx]),
                    reverse=True,
                )
                top_idx    = ranked[:TOP_K]
                top_vecs   = [chunk_vecs[j] for j in top_idx]
                top_chunks = [chunks[j] for j in top_idx]

                prompt = CORRECT_PROMPT.format(
                    expert_role=expert_role,
                    context="\n\n".join(top_chunks),
                    query=query,
                )
                response     = ollama_generate(prompt, MODEL)
                response_vec = np.array(embedder.embed([response])[0])

                scores = h7_score(query_vec, top_vecs, response_vec)
                row[m] = scores["h7_composite"]

                geo = geo_results[doc_name][m]
                writer.writerow({
                    "doc":        doc_name,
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

            rows.append(row)

            if (i + 1) % 5 == 0 or i == len(queries) - 1:
                print(
                    f"  [{i+1:02d}/{len(queries)}] {qtype:<12} "
                    f"naive={row['naive']:.4f}  sent={row['sentence']:.4f}  "
                    f"rec={row['recursive']:.4f}  sem={row['semantic']:.4f}"
                )

        h7_per_query[doc_name] = rows
        print(f"  Done. {len(rows)} rows.")

print(f"\nPer-query rows written to: {PER_QUERY_CSV.resolve()}")
""".lstrip()

S4_MD = (
    "# Section 4 — Results Tables\n\n"
    "One table per document. H7 = mean across 25 queries for that document. "
    "Geometry metrics are document-level (query-independent). "
    "NaN shown explicitly."
)

S4_CODE = r"""
results = {}  # results[doc][method] = merged dict

for doc_name in doc_names:
    results[doc_name] = {}
    rows = h7_per_query[doc_name]

    for m in METHOD_NAMES:
        vals = [row[m] for row in rows if not np.isnan(row[m])]
        mean_h7 = float(np.mean(vals)) if vals else float("nan")
        results[doc_name][m] = {**geo_results[doc_name][m], "H7": mean_h7}

hdr = (
    f"{'Method':<11}| {'H7':>7} | {'SCR':>7} | {'Res(all)':>9} | "
    f"{'Res(valid)':>10} | {'GeoDist':>8} | {'SFS':>8} | {'SBR':>6}"
)
sep = "-" * len(hdr)

for doc_name in doc_names:
    print(f"\n=== {doc_name.upper()} Document ===")
    print(hdr)
    print(sep)
    for m in METHOD_NAMES:
        r = results[doc_name][m]
        print(
            f"{m:<11}| {fmt(r['H7']):>7} | {fmt(r['SCR']):>7} | "
            f"{fmt(r['Res(all)']):>9} | {fmt(r['Res(valid)']):>10} | "
            f"{fmt(r['GeoDist']):>8} | {fmt(r['SFS']):>8} | {fmt(r['SBR']):>6}"
        )
""".lstrip()

S5_MD = (
    "# Section 5 — RQ1: Does Res(valid) predict H7?\n\n"
    "Pearson r(Res(valid), H7) per document and pooled. "
    "Methods with NaN Res(valid) are excluded and named explicitly."
)

S5_CODE = r"""
def pearson_report(label, method_list, res_vals, h7_vals, nan_names):
    if nan_names:
        print(f"  [{label}] Methods excluded (Res(valid)=NaN): {nan_names}")
    if len(method_list) >= 2:
        corr, pval = scipy.stats.pearsonr(res_vals, h7_vals)
        print(
            f"  [{label}] Pearson r over {len(method_list)} methods "
            f"[{', '.join(method_list)}]: r={corr:.4f}, p={pval:.4f}"
        )
    else:
        print(f"  [{label}] Cannot compute Pearson r: only {len(method_list)} valid method(s).")

print("=== RQ1: Pearson r(Res(valid), H7) ===")

pooled_res = []
pooled_h7  = []
pooled_nan = []

for doc_name in doc_names:
    valid = [m for m in METHOD_NAMES if not np.isnan(results[doc_name][m]["Res(valid)"])]
    nans  = [m for m in METHOD_NAMES if     np.isnan(results[doc_name][m]["Res(valid)"])]
    res_v = [results[doc_name][m]["Res(valid)"] for m in valid]
    h7_v  = [results[doc_name][m]["H7"]         for m in valid]
    pearson_report(doc_name, valid, res_v, h7_v, nans)
    pooled_res.extend(res_v)
    pooled_h7.extend(h7_v)
    pooled_nan.extend([f"{doc_name}/{m}" for m in nans])

print()
pooled_valid_pairs = [
    (m, doc_name)
    for doc_name in doc_names
    for m in METHOD_NAMES
    if not np.isnan(results[doc_name][m]["Res(valid)"])
]
pooled_labels = [f"{d}/{m}" for m, d in pooled_valid_pairs]
pearson_report("POOLED", pooled_labels, pooled_res, pooled_h7, pooled_nan)
""".lstrip()

S6_MD = (
    "# Section 6 — RQ2: Does SFS predict semantic gain?\n\n"
    "Per document: semantic gain = H7(semantic) - max(H7 over other three methods). "
    "Reports SFS for all four methods per document. "
    "States whether highest-SFS matches highest-H7, per document and pooled."
)

S6_CODE = r"""
print("=== RQ6: Semantic Gain and SFS ===\n")

for doc_name in doc_names:
    r = results[doc_name]
    baseline = {m: r[m]["H7"] for m in ["naive", "sentence", "recursive"]}
    max_b_m  = max(baseline, key=baseline.get)
    max_b_v  = baseline[max_b_m]
    gain     = r["semantic"]["H7"] - max_b_v

    print(f"--- {doc_name.upper()} ---")
    print(f"  H7 per method: " + " | ".join(f"{m}={fmt(r[m]['H7'])}" for m in METHOD_NAMES))
    print(f"  Max baseline : {max_b_v:.4f} ({max_b_m})")
    print(f"  Semantic Gain: {gain:+.4f}")
    print()

    print("  SFS per method:")
    for m in METHOD_NAMES:
        sfs    = r[m]["SFS"]
        reason = r[m]["SFS_reason"]
        suffix = f"  (reason: {reason})" if reason else ""
        print(f"    {m:<11}: {fmt(sfs)}{suffix}")

    sfs_valid = {m: r[m]["SFS"] for m in METHOD_NAMES if not np.isnan(r[m]["SFS"])}
    if sfs_valid:
        top_sfs = max(sfs_valid, key=sfs_valid.get)
        top_h7  = max(METHOD_NAMES, key=lambda m: r[m]["H7"])
        print(f"  Highest SFS : {top_sfs} ({sfs_valid[top_sfs]:.4f})")
        print(f"  Highest H7  : {top_h7} ({r[top_h7]['H7']:.4f})")
        print(f"  SFS == H7   : {top_sfs == top_h7}")
    else:
        print("  No valid SFS values.")
    print()

# pooled: rank methods by sum of H7 across both docs
pooled_h7_sum  = {m: sum(results[d][m]["H7"] for d in doc_names) for m in METHOD_NAMES}
pooled_sfs_sum = {m: sum(results[d][m]["SFS"] for d in doc_names if not np.isnan(results[d][m]["SFS"])) for m in METHOD_NAMES}
top_pooled_h7  = max(pooled_h7_sum,  key=pooled_h7_sum.get)
sfs_pool_valid = {m: v for m, v in pooled_sfs_sum.items() if v > 0}
top_pooled_sfs = max(sfs_pool_valid, key=sfs_pool_valid.get) if sfs_pool_valid else "N/A"
print(f"--- POOLED (sum of H7 across both docs) ---")
print(f"  Highest H7 (pooled) : {top_pooled_h7}")
print(f"  Highest SFS (pooled): {top_pooled_sfs}")
print(f"  SFS == H7 (pooled)  : {top_pooled_sfs == top_pooled_h7}")
""".lstrip()

S7_MD = (
    "# Section 7 — RQ3: Query-type stratification\n\n"
    "Mean H7 per chunker per query type. "
    "N = number of queries per type. "
    "Dominant method = highest mean H7 for that type. "
    "Shown per document then pooled across both documents."
)

S7_CODE = r"""
QTYPES = ["definition", "procedure", "concept", "comparison"]

def type_table(label, rows_by_doc):
    type_scores = defaultdict(lambda: defaultdict(list))
    for rows in rows_by_doc:
        for row in rows:
            for m in METHOD_NAMES:
                if not np.isnan(row[m]):
                    type_scores[row["type"]][m].append(row[m])

    hdr = (
        f"{'Type':<12} {'N':>3} | {'Naive':>8} | {'Sentence':>9} | "
        f"{'Recursive':>10} | {'Semantic':>9} | Dominant"
    )
    print(f"\n=== {label} ===")
    print(hdr)
    print("-" * len(hdr))

    for qt in QTYPES:
        n = len(type_scores[qt]["naive"])
        means = {m: (float(np.mean(type_scores[qt][m])) if type_scores[qt][m] else float("nan"))
                 for m in METHOD_NAMES}
        valid = {m: v for m, v in means.items() if not np.isnan(v)}
        dom   = max(valid, key=lambda m: valid[m]).upper() if valid else "N/A"
        print(
            f"{qt:<12} {n:>3} | "
            f"{fmt(means['naive']):>8} | "
            f"{fmt(means['sentence']):>9} | "
            f"{fmt(means['recursive']):>10} | "
            f"{fmt(means['semantic']):>9} | "
            f"{dom}"
        )

for doc_name in doc_names:
    type_table(doc_name.upper(), [h7_per_query[doc_name]])

type_table("POOLED (both documents)", [h7_per_query[d] for d in doc_names])
""".lstrip()

S8_MD = """\
# Section 8 — Findings

F7: TODO — [fill after reviewing results tables and Pearson correlations]

F8: TODO — [fill after reviewing semantic gain and SFS per document]

F9: TODO — [fill after reviewing query-type breakdown across both documents]\
"""

# ---------------------------------------------------------------------------
# Assemble notebook
# ---------------------------------------------------------------------------

nb = new_notebook()
nb.cells = [
    new_markdown_cell(BANNER),
    new_markdown_cell(S0_MD),
    new_code_cell(S0_CODE),
    new_markdown_cell(S1_MD),
    new_code_cell(S1_CODE),
    new_markdown_cell(S2_MD),
    new_code_cell(S2_CODE),
    new_markdown_cell(S3_MD),
    new_markdown_cell(S3A_MD),
    new_code_cell(S3A_CODE),
    new_markdown_cell(S3B_MD),
    new_code_cell(S3B_CODE),
    new_markdown_cell(S4_MD),
    new_code_cell(S4_CODE),
    new_markdown_cell(S5_MD),
    new_code_cell(S5_CODE),
    new_markdown_cell(S6_MD),
    new_code_cell(S6_CODE),
    new_markdown_cell(S7_MD),
    new_code_cell(S7_CODE),
    new_markdown_cell(S8_MD),
]

nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {
    "name": "python",
    "version": "3.12.4",
}

out_path = pathlib.Path(__file__).parent / "stage1_geometry_canonical.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Notebook written: {out_path}")
