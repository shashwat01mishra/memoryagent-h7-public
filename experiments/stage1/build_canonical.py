"""
Build experiments/stage1/stage1_geometry_canonical.ipynb programmatically,
then execute it in-place.

Run from the project root:
    python experiments/stage1/build_canonical.py
"""
import pathlib
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

# ---------------------------------------------------------------------------
# Cell sources
# ---------------------------------------------------------------------------

BANNER = """\
This is the canonical Stage 1 extension — 25 queries, four chunkers, \
full metric suite. Compare against stage1_geometry.ipynb (pilot, 8 queries).\
"""

S0_MD = "# Section 0 — Setup\nImports, constants, embedder initialization. Load document and environment versions."

S0_CODE = '''\
from __future__ import annotations
import sys
import pathlib
sys.path.append(str(pathlib.Path(".").resolve().parent.parent))

import json
import random
import numpy as np
import scipy.stats
from collections import defaultdict

from h7.embedder import Embedder
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk, semantic_chunk
from h7.scorer import cosine_similarity, h7_score
from metrics.sentence_assignment import assign_sentences_to_chunks
from metrics.semantic_compressibility import semantic_compression_ratio
from metrics.resolution import resolution_all, resolution_valid, geometry_distortion
from metrics.semantic_fisher import semantic_fisher_score
from metrics.sentence_break_rate import sentence_break_rate

# Same seed as pilot
random.seed(42)
np.random.seed(42)

with open("../../tests/sample.txt", "r", encoding="utf-8") as f:
    text = f.read()

embedder = Embedder()

import sentence_transformers
print(f"Python: {sys.version.split(\' \')[0]}")
print(f"numpy: {np.__version__}")
print(f"sentence-transformers: {sentence_transformers.__version__}")
'''

S1_MD = "# Section 1 — Chunking\nRun all four methods on the document and verify counts."

S1_CODE = '''\
methods = {
    "naive":     naive_chunk(text),
    "sentence":  sentence_chunk(text),
    "recursive": recursive_chunk(text),
    "semantic":  semantic_chunk(text, embedder),
}

for name, chunks in methods.items():
    print(f"{name:10}: {len(chunks)} chunks")
'''

S2_MD = "# Section 2 — Embeddings\nEmbed chunk texts, get sentence spans, and assign sentence-level embeddings to each chunk."

S2_CODE = '''\
sentences = sentence_chunk(text)
sentence_embeddings = [np.array(e) for e in embedder.embed(sentences)]

method_embeddings = {}
assigned_sentence_embeddings = {}
assignments = {}

for name, chunks in methods.items():
    chunk_embs = [np.array(e) for e in embedder.embed(chunks)]
    method_embeddings[name] = chunk_embs

    assignment = assign_sentences_to_chunks(text, chunks)
    assignments[name] = assignment

    assigned_sents = []
    for indices in assignment["chunk_sentence_indices"]:
        assigned_sents.append([sentence_embeddings[idx] for idx in indices])
    assigned_sentence_embeddings[name] = assigned_sents

print("Embeddings ready.")
for name in methods:
    a = assignments[name]
    print(f"  {name:10}: {len(method_embeddings[name])} chunk vecs | "
          f"{a[\'total_sentences\']} sentences | {a[\'broken_count\']} broken")
'''

S3_MD = "# Section 3 — Metric Computation"

S3A_MD = "## 3a — Document-level geometry metrics\nSCR, Res(all), Res(valid), GeoDist, SFS, SBR — each computed once per chunking method against the full document."

S3A_CODE = '''\
def fmt(v):
    """Format a float value for display; shows \'nan\' for NaN inputs."""
    try:
        return "nan" if np.isnan(float(v)) else f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)

scr_val = semantic_compression_ratio(text, embedder)

geo_results = {}

for name in methods:
    chunk_vecs = method_embeddings[name]
    assigned_sents = assigned_sentence_embeddings[name]
    a = assignments[name]

    sfs_res = semantic_fisher_score(assigned_sents)

    geo_results[name] = {
        "SCR":       scr_val,
        "Res(all)":  resolution_all(chunk_vecs),
        "Res(valid)": resolution_valid(assigned_sents),
        "GeoDist":   geometry_distortion(chunk_vecs, assigned_sents),
        "SFS":       sfs_res["sfs"],
        "SFS_reason": sfs_res.get("reason"),
        "SBR":       sentence_break_rate(a["broken_count"], a["total_sentences"]),
    }

hdr = f"{'Method':<11}| {'SCR':<7}| {'Res(all)':<9}| {'Res(valid)':<11}| {'GeoDist':<9}| {'SFS':<8}| {'SBR'}"
print(hdr)
print("-" * len(hdr))
for name in methods:
    r = geo_results[name]
    print(
        f"{name:<11}| {fmt(r[\'SCR\']):<7}| {fmt(r[\'Res(all)\']):<9}| "
        f"{fmt(r[\'Res(valid)\']):<11}| {fmt(r[\'GeoDist\']):<9}| "
        f"{fmt(r[\'SFS\']):<8}| {fmt(r[\'SBR\'])}"
    )
    if r["SFS_reason"]:
        print(f"  → SFS_reason: {r[\'SFS_reason\']}")
'''

S3B_MD = """\
## 3b — H7 across 25 queries

Query type labels are taken verbatim from `tests/test_query_types.py`, \
which is the canonical source for the 25-query set. No relabeling was \
performed — type labels in that file were assigned by the project author \
following the TE-004 type definitions (definition / procedure / concept / comparison). \
The full labelled set is independently stored in `query_set_canonical.json`.\
"""

S3B_CODE = '''\
with open("query_set_canonical.json", "r", encoding="utf-8") as f:
    query_set = json.load(f)

# One template response per query type (same as test_query_types.py).
RESPONSES = {
    "definition": (
        "This term refers to a specific thermodynamic property or quantity "
        "defined in the study of heat transfer and equations of state."
    ),
    "procedure": (
        "The procedure involves an iterative method where an initial guess is "
        "refined using mean heat capacity until the temperature converges within tolerance."
    ),
    "concept": (
        "This follows from the fundamental assumptions of thermodynamics, including "
        "the phase rule, ideal gas behavior, and the temperature-dependence of state functions."
    ),
    "comparison": (
        "These two concepts differ in how they relate to temperature change, phase behavior, "
        "and the conditions under which they apply in thermodynamic systems."
    ),
}

TOP_K = 3
h7_per_query = []

print(f"Computing H7 over {len(query_set)} queries x {len(methods)} methods "
      "(reusing pre-computed chunk embeddings) ...")

for i, entry in enumerate(query_set):
    qtype    = entry["type"]
    query    = entry["query"]
    response = RESPONSES[qtype]

    query_vec    = np.array(embedder.embed([query])[0])
    response_vec = np.array(embedder.embed([response])[0])

    row = {"type": qtype, "complexity": entry["complexity"], "query": query}

    for name in methods:
        chunk_vecs = method_embeddings[name]
        ranked = sorted(
            range(len(chunk_vecs)),
            key=lambda idx: cosine_similarity(query_vec, chunk_vecs[idx]),
            reverse=True,
        )
        top_vecs = [chunk_vecs[j] for j in ranked[:TOP_K]]
        scores = h7_score(query_vec, top_vecs, response_vec)
        row[name] = scores["h7_composite"]

    h7_per_query.append(row)

    if (i + 1) % 5 == 0 or i == len(query_set) - 1:
        print(
            f"  [{i+1:02d}/{len(query_set)}] {qtype:<12} "
            f"naive={row[\'naive\']:.4f}  sent={row[\'sentence\']:.4f}  "
            f"rec={row[\'recursive\']:.4f}  sem={row[\'semantic\']:.4f}"
        )

print(f"\\nDone. {len(h7_per_query)} rows.")
'''

S4_MD = """\
# Section 4 — Results Table

One row per chunking method. H7 is the mean across all 25 queries. \
Geometry metrics (SCR, Res, GeoDist, SFS, SBR) are document-level \
(computed once, independent of query). NaN values are shown explicitly.\
"""

S4_CODE = '''\
mean_h7 = {}
for name in methods:
    vals = [row[name] for row in h7_per_query if not np.isnan(row[name])]
    mean_h7[name] = float(np.mean(vals)) if vals else float("nan")

results = {}
for name in methods:
    results[name] = {**geo_results[name], "H7": mean_h7[name]}

hdr = (f"{'Method':<11}| {'H7':>7} | {'SCR':>7} | {'Res(all)':>9} | "
       f"{'Res(valid)':>10} | {'GeoDist':>8} | {'SFS':>8} | {'SBR':>6}")
print(hdr)
print("-" * len(hdr))
for name in methods:
    r = results[name]
    print(
        f"{name:<11}| {fmt(r[\'H7\']):>7} | {fmt(r[\'SCR\']):>7} | "
        f"{fmt(r[\'Res(all)\']):>9} | {fmt(r[\'Res(valid)\']):>10} | "
        f"{fmt(r[\'GeoDist\']):>8} | {fmt(r[\'SFS\']):>8} | {fmt(r[\'SBR\']):>6}"
    )
'''

S5_MD = """\
# Section 5 — RQ1: Does Res(valid) predict H7?

Pearson correlation between Res(valid) and mean H7 across the four chunking methods. \
If any method returns NaN for Res(valid), it is excluded and reported explicitly.\
"""

S5_CODE = '''\
valid_names = [n for n in methods if not np.isnan(results[n]["Res(valid)"])]
nan_names   = [n for n in methods if     np.isnan(results[n]["Res(valid)"])]

if nan_names:
    print(f"Methods excluded (Res(valid) = NaN): {nan_names}")

if len(valid_names) >= 2:
    res_vals = [results[n]["Res(valid)"] for n in valid_names]
    h7_vals  = [results[n]["H7"]         for n in valid_names]
    corr, pval = scipy.stats.pearsonr(res_vals, h7_vals)
    print(
        f"Pearson r(Res(valid), H7) over {len(valid_names)} methods "
        f"[{\', \'.join(valid_names)}]: r={corr:.4f},  p={pval:.4f}"
    )
else:
    print(f"Cannot compute Pearson r: only {len(valid_names)} method(s) with valid Res(valid).")
'''

S6_MD = """\
# Section 6 — RQ2: Does SFS predict semantic gain?

Semantic gain = H7(semantic) − max(H7(naive), H7(sentence), H7(recursive)). \
Reports SFS for all four methods and whether the highest-SFS method matches the highest-H7 method.\
"""

S6_CODE = '''\
baseline_h7 = {n: results[n]["H7"] for n in ["naive", "sentence", "recursive"]}
max_baseline    = max(baseline_h7.values())
max_baseline_m  = max(baseline_h7, key=baseline_h7.get)
semantic_gain   = results["semantic"]["H7"] - max_baseline

print("H7 per method:")
for name in methods:
    print(f"  {name:<11}: {fmt(results[name][\'H7\'])}")
print(f"Max baseline H7 : {max_baseline:.4f} ({max_baseline_m})")
print(f"Semantic Gain   : {semantic_gain:.4f}")
print()

print("SFS per method:")
for name in methods:
    sfs    = results[name]["SFS"]
    reason = results[name]["SFS_reason"]
    suffix = f"  → reason: {reason}" if reason else ""
    print(f"  {name:<11}: {fmt(sfs)}{suffix}")

sfs_valid = {n: results[n]["SFS"] for n in methods if not np.isnan(results[n]["SFS"])}
if sfs_valid:
    highest_sfs = max(sfs_valid, key=sfs_valid.get)
    highest_h7  = max(methods,   key=lambda n: results[n]["H7"])
    print(f"\\nHighest SFS method : {highest_sfs} ({sfs_valid[highest_sfs]:.4f})")
    print(f"Highest H7  method : {highest_h7} ({results[highest_h7][\'H7\']:.4f})")
    print(f"Highest-SFS == Highest-H7 : {highest_sfs == highest_h7}")
else:
    print("No valid SFS values.")
'''

S7_MD = """\
# Section 7 — RQ3: H7 by query type

Mean H7 per chunking method per query type. N = count of queries per type. \
Dominant method is the one with the highest mean H7 for that type.\
"""

S7_CODE = '''\
type_method_scores = defaultdict(lambda: defaultdict(list))
for row in h7_per_query:
    for name in methods:
        if not np.isnan(row[name]):
            type_method_scores[row["type"]][name].append(row[name])

QTYPES = ["definition", "procedure", "concept", "comparison"]

hdr = (f"{'Query Type':<12} {'N':>3} | {'Naive':>8} | {'Sentence':>9} | "
       f"{'Recursive':>10} | {'Semantic':>9} | Dominant")
print(hdr)
print("-" * len(hdr))

for qtype in QTYPES:
    n = len(type_method_scores[qtype]["naive"])
    means = {}
    for name in methods:
        vals = type_method_scores[qtype][name]
        means[name] = float(np.mean(vals)) if vals else float("nan")

    valid_means = {m: v for m, v in means.items() if not np.isnan(v)}
    dominant = max(valid_means, key=lambda m: valid_means[m]).upper() if valid_means else "N/A"

    print(
        f"{qtype:<12} {n:>3} | "
        f"{fmt(means[\'naive\']):>8} | "
        f"{fmt(means[\'sentence\']):>9} | "
        f"{fmt(means[\'recursive\']):>10} | "
        f"{fmt(means[\'semantic\']):>9} | "
        f"{dominant}"
    )
'''

S8_MD = """\
# Section 8 — Findings

F7: [fill after reviewing results table and Pearson correlation]

F8: [fill after reviewing semantic gain and SFS comparison]

F9: [fill after reviewing query-type breakdown table]\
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

nb_path = pathlib.Path(__file__).parent / "stage1_geometry_canonical.ipynb"

with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Notebook written to {nb_path}")
