"""
Append Section 9 (CET Chapter 6 Excerpt) to stage1_geometry_canonical.ipynb,
then execute the full notebook from scratch.

Run from the project root:
    python experiments/stage1/append_ch6.py
"""
import pathlib
import nbformat
from nbformat.v4 import new_markdown_cell, new_code_cell

NB_PATH = pathlib.Path("experiments/stage1/stage1_geometry_canonical.ipynb")

# ── Read existing notebook and reset execution state ────────────────────────
with open(NB_PATH, encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == "code":
        cell.execution_count = None
        cell.outputs = []

# ── New cells for Section 9 ─────────────────────────────────────────────────

S9_HEADER_MD = """\
# Section 9 — CET Chapter 6 Excerpt

`tests/cet_chapter6_excerpt.txt` (8 434 chars, 1 219 words, 60 sentences).
Query set: `query_set_cet_chapter6.json` — 6 definition, 6 comparison, 6 procedure, 7 concept.
Third document in the canonical Stage 1 experiment.\
"""

S9_VALIDITY_MD = """\
**NOTE:** H7 scores in this section use a simulated fixed response, not a real
LLM-generated response. `cos(Q,C)` is the only valid term — it varies by chunking
strategy and reflects retrieval relevance. `cos(C,R)` and `cos(Q,R)` are corrupted
by the fixed response and should not be interpreted independently.
See `experiments/stage1/h7-validity-note.md`.

The geometry metrics (ResolutionScore, SFS, ChunkCoherence, SBR) are **fully valid**
and are the primary results of this section.\
"""

S9A_CODE = '''\
# ── Section 9a: Load document and run chunkers ─────────────────────────────
with open("../../tests/cet_chapter6_excerpt.txt", "r", encoding="utf-8") as f:
    ch6_text = f.read()

with open("query_set_cet_chapter6.json", "r", encoding="utf-8") as f:
    ch6_queries = json.load(f)

CH6_RESPONSES = {
    "definition": (
        "This term is defined in thermodynamics as a specific function or property "
        "that characterizes the state of a system at equilibrium."
    ),
    "procedure": (
        "The procedure involves applying mathematical operations to the fundamental "
        "property relations, using PVT data and the compressibility factor."
    ),
    "concept": (
        "This follows from the structure of the fundamental property relations and "
        "the properties of exact differentials in thermodynamic systems."
    ),
    "comparison": (
        "These differ in their natural variables, their mathematical forms, "
        "and the types of thermodynamic calculations to which they are best suited."
    ),
}

CH6_TOP_K = 3
CH6_QTYPES = ["definition", "comparison", "procedure", "concept"]

ch6_chunks = {
    "naive":     naive_chunk(ch6_text),
    "sentence":  sentence_chunk(ch6_text),
    "recursive": recursive_chunk(ch6_text),
    "semantic":  semantic_chunk(ch6_text, embedder),
}

print(f"Document: {len(ch6_text)} chars | {len(ch6_queries)} queries")
print()
print("Chunk Counts:")
print(f"{'Method':<11} | {'Chunks':>6}")
print("-" * 22)
for m in METHOD_NAMES:
    print(f"{m:<11} | {len(ch6_chunks[m]):>6}")
'''

S9B_CODE = '''\
# ── Section 9b: Embeddings and sentence assignment ──────────────────────────
ch6_sent_texts = sentence_chunk(ch6_text)
ch6_sent_embs  = [np.array(e) for e in embedder.embed(ch6_sent_texts)]

ch6_method_embs   = {}
ch6_assigned_embs = {}
ch6_assignments   = {}

for m in METHOD_NAMES:
    chunk_embs = [np.array(e) for e in embedder.embed(ch6_chunks[m])]
    ch6_method_embs[m] = chunk_embs

    asgn = assign_sentences_to_chunks(ch6_text, ch6_chunks[m])
    ch6_assignments[m] = asgn

    per_chunk_sents = []
    for indices in asgn["chunk_sentence_indices"]:
        per_chunk_sents.append([ch6_sent_embs[idx] for idx in indices])
    ch6_assigned_embs[m] = per_chunk_sents

print("Embeddings ready.")
for m in METHOD_NAMES:
    a = ch6_assignments[m]
    print(
        f"  {m:<10}: {len(ch6_method_embs[m]):>3} chunk vecs | "
        f"{a['total_sentences']:>3} sentences | {a['broken_count']:>3} broken"
    )
'''

S9C_CODE = '''\
# ── Section 9c: Geometry metrics ────────────────────────────────────────────
ch6_scr = semantic_compression_ratio(ch6_text, embedder)
ch6_geo = {}

for m in METHOD_NAMES:
    sfs_res = semantic_fisher_score(ch6_assigned_embs[m])
    a       = ch6_assignments[m]
    ch6_geo[m] = {
        "SCR":        ch6_scr,
        "Res(all)":   resolution_all(ch6_method_embs[m]),
        "Res(valid)": resolution_valid(ch6_assigned_embs[m]),
        "GeoDist":    geometry_distortion(ch6_method_embs[m], ch6_assigned_embs[m]),
        "SFS":        sfs_res["sfs"],
        "SFS_reason": sfs_res.get("reason"),
        "SBR":        sentence_break_rate(a["broken_count"], a["total_sentences"]),
    }

# ── Section 9d: H7 per query ─────────────────────────────────────────────────
ch6_h7_rows = []
print(f"Computing H7: CET Ch6 | {len(ch6_queries)} queries x {len(METHOD_NAMES)} methods ...")

for i, entry in enumerate(ch6_queries):
    qtype    = entry["type"]
    query    = entry["query"]
    response = CH6_RESPONSES[qtype]

    query_vec    = np.array(embedder.embed([query])[0])
    response_vec = np.array(embedder.embed([response])[0])

    row = {"type": qtype, "query": query}
    for m in METHOD_NAMES:
        ranked = sorted(
            range(len(ch6_method_embs[m])),
            key=lambda idx, _m=m: cosine_similarity(query_vec, ch6_method_embs[_m][idx]),
            reverse=True,
        )
        top_vecs = [ch6_method_embs[m][j] for j in ranked[:CH6_TOP_K]]
        scores   = h7_score(query_vec, top_vecs, response_vec)
        row[m]   = scores["h7_composite"]

    ch6_h7_rows.append(row)
    if (i + 1) % 5 == 0 or i == len(ch6_queries) - 1:
        print(
            f"  [{i+1:02d}/{len(ch6_queries)}] {qtype:<12} "
            f"naive={row['naive']:.4f}  sent={row['sentence']:.4f}  "
            f"rec={row['recursive']:.4f}  sem={row['semantic']:.4f}"
        )

print(f"\\nDone. {len(ch6_h7_rows)} rows.")
'''

S9D_CODE = '''\
# ── Section 9e: Results table ────────────────────────────────────────────────
mean_h7_ch6 = {}
for m in METHOD_NAMES:
    vals = [row[m] for row in ch6_h7_rows if not np.isnan(row[m])]
    mean_h7_ch6[m] = float(np.mean(vals)) if vals else float("nan")

ch6_results = {m: {**ch6_geo[m], "H7": mean_h7_ch6[m]} for m in METHOD_NAMES}

print("=== CET Chapter 6 Excerpt (tests/cet_chapter6_excerpt.txt) ===")
print()
hdr = (
    f"{'Method':<11}| {'H7':>7} | {'SCR':>7} | {'Res(all)':>9} | "
    f"{'Res(valid)':>10} | {'GeoDist':>8} | {'SFS':>8} | {'SBR':>6}"
)
print(hdr)
print("-" * len(hdr))
for m in METHOD_NAMES:
    r = ch6_results[m]
    print(
        f"{m:<11}| {fmt(r['H7']):>7} | {fmt(r['SCR']):>7} | "
        f"{fmt(r['Res(all)']):>9} | {fmt(r['Res(valid)']):>10} | "
        f"{fmt(r['GeoDist']):>8} | {fmt(r['SFS']):>8} | {fmt(r['SBR']):>6}"
    )
print()

# ── Chunk counts ─────────────────────────────────────────────────────────────
print("Chunk Counts:")
print(f"{'Method':<11} | {'Chunks':>6}")
print("-" * 22)
for m in METHOD_NAMES:
    print(f"{m:<11} | {len(ch6_chunks[m]):>6}")
print()

# ── Per-type H7 ──────────────────────────────────────────────────────────────
ch6_type_scores = defaultdict(lambda: defaultdict(list))
for row in ch6_h7_rows:
    for m in METHOD_NAMES:
        if not np.isnan(row[m]):
            ch6_type_scores[row["type"]][m].append(row[m])

print("Per-type H7 (cos(Q,C) proxy — fixed response corrupts cos(C,R) and cos(Q,R)):")
hdr2 = (
    f"{'Type':<12} {'N':>3} | {'Naive':>8} | {'Sentence':>9} | "
    f"{'Recursive':>10} | {'Semantic':>9} | Dominant"
)
print(hdr2)
print("-" * len(hdr2))
for qt in CH6_QTYPES:
    n = len(ch6_type_scores[qt]["naive"])
    means = {
        m: float(np.mean(ch6_type_scores[qt][m])) if ch6_type_scores[qt][m] else float("nan")
        for m in METHOD_NAMES
    }
    valid = {m: v for m, v in means.items() if not np.isnan(v)}
    dom   = max(valid, key=lambda m: valid[m]).upper() if valid else "N/A"
    print(
        f"{qt:<12} {n:>3} | {fmt(means['naive']):>8} | {fmt(means['sentence']):>9} | "
        f"{fmt(means['recursive']):>10} | {fmt(means['semantic']):>9} | {dom}"
    )
print()

# ── NaN inventory ─────────────────────────────────────────────────────────────
print("NaN Inventory:")
nan_found = False
for m in METHOD_NAMES:
    r = ch6_results[m]
    for metric in ["H7", "SCR", "Res(all)", "Res(valid)", "GeoDist", "SFS", "SBR"]:
        val = r.get(metric)
        try:
            if val is not None and np.isnan(float(val)):
                reason = r.get("SFS_reason", "N/A")
                print(f"  {m:<11} | {metric:<12} | SFS_reason: {reason}")
                nan_found = True
        except (TypeError, ValueError):
            pass
if not nan_found:
    print("  None")
'''

S9E_CODE = '''\
# ── Section 9f: Prediction vs Result Template ────────────────────────────────
dom_per_type = {}
for qt in CH6_QTYPES:
    means = {
        m: float(np.mean(ch6_type_scores[qt][m])) if ch6_type_scores[qt][m] else float("nan")
        for m in METHOD_NAMES
    }
    valid = {m: v for m, v in means.items() if not np.isnan(v)}
    dom_per_type[qt] = max(valid, key=lambda m: valid[m]) if valid else "N/A"

scr_val      = ch6_results["naive"]["SCR"]
sfs_reliable = scr_val > 0.35

sfs_valid    = {m: ch6_results[m]["SFS"] for m in METHOD_NAMES if not np.isnan(ch6_results[m]["SFS"])}
sfs_ranking  = sorted(sfs_valid, key=sfs_valid.get, reverse=True)
h7_ranking   = sorted(METHOD_NAMES, key=lambda m: ch6_results[m]["H7"], reverse=True)

sfs_rank_str = " > ".join(sfs_ranking) if sfs_ranking else "N/A (all NaN)"
h7_rank_str  = " > ".join(h7_ranking)

if len(sfs_ranking) >= 2:
    h7_valid_order = [m for m in h7_ranking if m in sfs_valid]
    sfs_h7_match   = (
        "yes"     if sfs_ranking == h7_valid_order else
        "partial" if sfs_ranking[0] == h7_valid_order[0] else
        "no"
    )
else:
    sfs_h7_match = "insufficient SFS values"

naive_n = len(ch6_chunks["naive"])
sent_n  = len(ch6_chunks["sentence"])
granularity_match = abs(naive_n - sent_n) <= 2
doc_len_effect    = granularity_match

predictions = {
    "definition": "semantic",
    "comparison": "semantic",
    "procedure":  "recursive/sentence",
    "concept":    "sentence/neutral",
}

print("=== Prediction vs Result Template (CET Chapter 6 Excerpt) ===")
print()
print(f"{'Prediction (TE-004 + two-doc findings)':<45}  Actual result")
print("-" * 72)
for qt in ["definition", "comparison", "procedure", "concept"]:
    pred   = predictions[qt]
    actual = dom_per_type.get(qt, "N/A").upper()
    print(f"{qt:<15} -> {pred:<28}  {actual}")

print()
print(f"SCR value                                         : {fmt(scr_val)}")
print(f"SFS reliable? (SCR > 0.35)                       : {'yes' if sfs_reliable else 'no'}")
print(f"SFS ranking (high to low, NaN excluded)          : {sfs_rank_str}")
print(f"H7 ranking  (high to low)                        : {h7_rank_str}")
print(f"SFS matches H7 ranking?                          : {sfs_h7_match}")
print()
print(f"Naive vs sentence granularity (|diff| <= 2)?      : {'yes' if granularity_match else 'no'} ({naive_n} naive vs {sent_n} sentence)")
print(f"Document-length effect triggered?                  : {'yes' if doc_len_effect else 'no'}")
print()
print("Pattern vs two-document findings:")
for qt, pred_m in [("procedure", "recursive"), ("definition", "semantic"), ("comparison", "semantic")]:
    actual = dom_per_type.get(qt, "N/A")
    rep    = "yes" if actual.lower() == pred_m.lower() else "no"
    print(f"  {qt:<12} -> {pred_m} replicated?   {rep} (actual: {actual.upper()})")
reliable_str = "confirmed" if sfs_reliable else "disconfirmed/inconclusive"
print(f"  SFS threshold (SCR > 0.35 -> reliable)?       {reliable_str}")
'''

# ── Append cells ────────────────────────────────────────────────────────────
new_cells = [
    new_markdown_cell(S9_HEADER_MD),
    new_markdown_cell(S9_VALIDITY_MD),
    new_code_cell(S9A_CODE),
    new_code_cell(S9B_CODE),
    new_code_cell(S9C_CODE),
    new_code_cell(S9D_CODE),
    new_code_cell(S9E_CODE),
]

nb.cells.extend(new_cells)

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Notebook updated ({len(nb.cells)} cells): {NB_PATH}")
