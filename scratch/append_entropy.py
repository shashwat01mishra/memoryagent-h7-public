import json
import os

NB_PATH = "experiments/stage1/stage1_geometry_canonical.ipynb"
with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

def add_md(text):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [text]})

def add_code(text):
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [text]})

add_md("=== Entropy Excerpt (tests/entropy_excerpt.txt) ===")
add_code("""
# Entropy Section
from __future__ import annotations
import sys
import pathlib
if str(pathlib.Path(".").resolve().parent.parent) not in sys.path:
    sys.path.append(str(pathlib.Path(".").resolve().parent.parent))

import json
import numpy as np
from collections import defaultdict
from h7.embedder import Embedder
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk, semantic_chunk
from metrics.sentence_assignment import assign_sentences_to_chunks
from metrics.semantic_compressibility import semantic_compression_ratio
from metrics.resolution import resolution_all, resolution_valid, geometry_distortion
from metrics.semantic_fisher import semantic_fisher_score
from metrics.sentence_break_rate import sentence_break_rate
from h7.pipeline import run_h7_experiment

METHOD_NAMES = ["naive", "sentence", "recursive", "semantic"]
embedder = Embedder()

with open("../../tests/entropy_excerpt.txt", "r", encoding="utf-8") as f:
    entropy_text = f.read()

with open("query_set_entropy.json", "r", encoding="utf-8") as f:
    entropy_queries = json.load(f)

# Dummy responses
entropy_responses = {
    "definition": "This term refers to a specific thermodynamic property or quantity defined in the study of macroscopic and microscopic physical variables.",
    "procedure": "The procedure involves relating physical properties such as temperature, pressure, and heat transfer to determine the state and the entropy change.",
    "concept": "This follows from the fundamental definitions of thermodynamics, linking macroscopic observations to microscopic statistical motions.",
    "comparison": "These two approaches differ in their scale-macroscopic vs microscopic-but unify in describing the same underlying physical phenomenon."
}

entropy_chunks = {
    "naive": naive_chunk(entropy_text),
    "sentence": sentence_chunk(entropy_text),
    "recursive": recursive_chunk(entropy_text),
    "semantic": semantic_chunk(entropy_text, embedder)
}

print("Method     | Chunks")
print("-" * 25)
for m in METHOD_NAMES:
    print(f"{m:<10} | {len(entropy_chunks[m])}")

entropy_sents = sentence_chunk(entropy_text)
entropy_sent_embs = [np.array(e) for e in embedder.embed(entropy_sents)]

entropy_method_embs = {}
entropy_assigned = {}
entropy_asgn = {}

for m in METHOD_NAMES:
    c = entropy_chunks[m]
    entropy_method_embs[m] = [np.array(e) for e in embedder.embed(c)]
    asgn = assign_sentences_to_chunks(entropy_text, c)
    entropy_asgn[m] = asgn
    
    per_chunk = []
    for indices in asgn["chunk_sentence_indices"]:
        per_chunk.append([entropy_sent_embs[idx] for idx in indices])
    entropy_assigned[m] = per_chunk

entropy_scr = semantic_compression_ratio(entropy_text, embedder)

entropy_metrics = {}
nan_inventory = []

for m in METHOD_NAMES:
    res_all = resolution_all(entropy_method_embs[m])
    res_valid = resolution_valid(entropy_assigned[m])
    geodist = geometry_distortion(entropy_method_embs[m], entropy_assigned[m])
    
    sfs_res = semantic_fisher_score(entropy_assigned[m])
    
    if isinstance(sfs_res, dict):
        sfs_val = sfs_res["sfs"]
        sfs_reason = sfs_res.get("reason")
    else:
        sfs_val = sfs_res
        sfs_reason = None
        
    entropy_metrics[m] = {
        "Res(all)": res_all,
        "Res(valid)": res_valid,
        "GeoDist": geodist,
        "SFS": sfs_val
    }
    
    if np.isnan(res_all): nan_inventory.append(f"{m} | Res(all) | <no reason>")
    if np.isnan(res_valid): nan_inventory.append(f"{m} | Res(valid) | <no reason>")
    if np.isnan(geodist): nan_inventory.append(f"{m} | GeoDist | <no reason>")
    if np.isnan(sfs_val): nan_inventory.append(f"{m} | SFS | {sfs_reason}")

entropy_h7 = {m: defaultdict(list) for m in METHOD_NAMES}
for q in entropy_queries:
    q_text = q["query"]
    q_type = q["type"]
    resp = entropy_responses[q_type]
    
    res = run_h7_experiment(entropy_text, q_text, resp, embedder=embedder, include_semantic=True)
    for m in METHOD_NAMES:
        if m in res:
            entropy_h7[m][q_type].append(res[m]["scores"]["h7_composite"])

print("\\nMethod     | H7     | SCR    | Res(all) | Res(valid) | GeoDist | SFS    | SBR  ")
print("-" * 79)
for m in METHOD_NAMES:
    all_h7 = []
    for qt in entropy_h7[m]:
        all_h7.extend(entropy_h7[m][qt])
    mean_h7 = np.mean(all_h7) if all_h7 else np.nan
    
    scr = entropy_scr
    res_all = entropy_metrics[m]["Res(all)"]
    res_valid = entropy_metrics[m]["Res(valid)"]
    geodist = entropy_metrics[m]["GeoDist"]
    sfs = entropy_metrics[m]["SFS"]
    
    broken = entropy_asgn[m]["broken_count"]
    total = entropy_asgn[m]["total_sentences"]
    sbr = sentence_break_rate(broken, total)
    
    print(f"{m:<10} | {mean_h7:<6.4f} | {scr:<6.4f} | {res_all:<8.4f} | {res_valid:<10.4f} | {geodist:<7.4f} | {sfs:<6.4f} | {sbr:<5.4f}")

print("\\nType        N  | Naive | Sentence | Recursive | Semantic | Dominant")
print("-" * 69)
types = ["definition", "comparison", "procedure", "concept"]
for qt in types:
    means = {}
    n = 0
    for m in METHOD_NAMES:
        vals = entropy_h7[m][qt]
        means[m] = np.mean(vals) if vals else np.nan
        n = len(vals)
    dom = max(means, key=means.get)
    print(f"{qt:<10} {n:<2} | {means['naive']:<5.4f} | {means['sentence']:<8.4f} | {means['recursive']:<9.4f} | {means['semantic']:<8.4f} | {dom}")

print("\\nNaN Inventory:")
for item in nan_inventory:
    print(item)
""")

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
