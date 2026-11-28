import json

notebook = {
 "cells": [],
 "metadata": {},
 "nbformat": 4,
 "nbformat_minor": 5
}

def add_markdown(text):
    notebook["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [text]})

def add_code(code):
    notebook["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code]})

add_markdown("# Section 0 — Setup\nImports, constants, embedder initialization. Load document and environment versions.")
add_code("""from __future__ import annotations
import sys
import pathlib
sys.path.append(str(pathlib.Path(".").resolve().parent.parent))

import numpy as np
import scipy.stats
import random

from h7.embedder import Embedder
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk, semantic_chunk
from h7.pipeline import run_h7_experiment
from metrics.sentence_assignment import assign_sentences_to_chunks
from metrics.semantic_compressibility import semantic_compressibility
from metrics.resolution import resolution_all, resolution_valid, geometry_distortion
from metrics.semantic_fisher import semantic_fisher_score
from metrics.sentence_break_rate import sentence_break_rate

# Set random seed
random.seed(42)
np.random.seed(42)

# Load document
with open("../../tests/sample.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Initialize Embedder
embedder = Embedder()

# Environment versions
import sys
import sentence_transformers
print(f"Python: {sys.version.split(' ')[0]}")
print(f"numpy: {np.__version__}")
print(f"sentence-transformers: {sentence_transformers.__version__}")
""")

add_markdown("# Section 1 — Chunking\nRun all four methods on the document and verify counts.")
add_code("""methods = {
    "naive":     naive_chunk(text),
    "sentence":  sentence_chunk(text),
    "recursive": recursive_chunk(text),
    "semantic":  semantic_chunk(text, embedder),
}

for name, chunks in methods.items():
    print(f"{name:10}: {len(chunks)} chunks")
""")

add_markdown("# Section 2 — Embeddings\nEmbed chunk texts, get sentence spans, and assign sentence-level embeddings to each chunk.")
add_code("""# Get all sentences and their embeddings
sentences = sentence_chunk(text)
sentence_embeddings = embedder.embed(sentences)

method_embeddings = {}
assigned_sentence_embeddings = {}
assignments = {}

for name, chunks in methods.items():
    # Embed chunks
    chunk_embeddings = embedder.embed(chunks)
    method_embeddings[name] = [np.array(e) for e in chunk_embeddings]
    
    # Assign sentences to chunks
    # Note: assign_sentences_to_chunks signature is (doc_text, chunk_texts)
    assignment = assign_sentences_to_chunks(text, chunks)
    assignments[name] = assignment
    
    # Get sentence-level embeddings per chunk
    assigned_sentences = []
    for indices in assignment["chunk_sentence_indices"]:
        chunk_sents = [np.array(sentence_embeddings[idx]) for idx in indices]
        assigned_sentences.append(chunk_sents)
        
    assigned_sentence_embeddings[name] = assigned_sentences
""")

add_markdown("# Section 3 — Metric Computation\nCompute H7, SCR, Resolution, Geometry Distortion, SFS, and SBR.")
add_code("""# Compute SCR (document-level, computed once)
from metrics.semantic_compressibility import semantic_compression_ratio
scr_val = semantic_compression_ratio(text, embedder)

results = {}

# Use a default query and response for H7
query = "What is the iterative procedure for finding final temperature given enthalpy change?"
response = "To find final temperature, make an initial guess, substitute into mean heat capacity relation, and compute updated temperature. Repeat until convergence."

for name, chunks in methods.items():
    results[name] = {}
    
    # H7
    h7_res = run_h7_experiment(
        text=text,
        query=query,
        response=response,
        embedder=embedder,
        include_semantic=(name == "semantic")
    )
    # The pipeline runs all methods, but we just extract the one we want
    if name in h7_res:
        results[name]["H7"] = h7_res[name]["scores"]["h7_composite"]
    else:
        results[name]["H7"] = np.nan
        
    results[name]["SCR"] = scr_val
    
    chunk_vecs = method_embeddings[name]
    assigned_sents = assigned_sentence_embeddings[name]
    assignment = assignments[name]
    
    results[name]["Res(all)"] = resolution_all(chunk_vecs)
    results[name]["Res(valid)"] = resolution_valid(assigned_sents)
    results[name]["GeoDist"] = geometry_distortion(chunk_vecs, assigned_sents)
    
    sfs_res = semantic_fisher_score(assigned_sents)
    results[name]["SFS"] = sfs_res["sfs"] if isinstance(sfs_res, dict) else np.nan
    
    broken = assignment["broken_count"]
    total = assignment["total_sentences"]
    results[name]["SBR"] = sentence_break_rate(broken, total)
    # NOTE: semantic and recursive chunks may have nonzero SBR due to join/overlap artifacts.
""")

add_markdown("# Section 4 — Results Table\nClean table of all computed metrics.")
add_code("""print(f"{'Method':<11}| {'H7':<7}| {'SCR':<7}| {'Res(all)':<9}| {'Res(valid)':<11}| {'GeoDist':<8}| {'SFS':<7}| {'SBR':<5}")
print("-" * 75)

for name in methods.keys():
    r = results[name]
    print(f"{name:<11}| {r['H7']:<7.4f}| {r['SCR']:<7.4f}| {r['Res(all)']:<9.4f}| {r['Res(valid)']:<11.4f}| {r['GeoDist']:<8.4f}| {r['SFS']:<7.4f}| {r['SBR']:<5.4f}")
""")

add_markdown("# Section 5 — Research Question 1\n*Does ResolutionScore predict H7?*\n\nIf correlation > 0.8, ResolutionScore is a useful label-free proxy for retrieval quality.")
add_code("""h7_vals = []
res_vals = []
for name in methods.keys():
    h7_vals.append(results[name]["H7"])
    res_vals.append(results[name]["Res(valid)"])
    
if not np.isnan(h7_vals).any() and not np.isnan(res_vals).any():
    corr, _ = scipy.stats.pearsonr(res_vals, h7_vals)
    print(f"Pearson correlation between Res(valid) and H7: {corr:.4f}")
else:
    print("Cannot compute correlation due to NaN values.")
""")

add_markdown("# Section 6 — Research Question 2\n*Does SFS predict semantic gain?*\n\nIf semantic_gain > 0 and SFS(semantic) is the highest SFS, the Fisher criterion is detecting what makes retrieval work.")
add_code("""max_baseline_h7 = max(results["naive"]["H7"], results["sentence"]["H7"], results["recursive"]["H7"])
semantic_gain = results["semantic"]["H7"] - max_baseline_h7

print(f"Semantic Gain: {semantic_gain:.4f}")
print(f"SFS(semantic): {results['semantic']['SFS']:.4f}")

# Check if it's the highest
sfs_vals = {name: results[name]["SFS"] for name in methods.keys()}
highest_sfs_method = max(sfs_vals, key=sfs_vals.get)
print(f"Highest SFS is achieved by: {highest_sfs_method} ({sfs_vals[highest_sfs_method]:.4f})")
""")

add_markdown("# Section 7 — Research Question 3\n*Does SCR correlate with query-type benefit?*\n\nIf definition/comparison queries favor semantic chunking and procedure queries favor sentence/recursive, SCR as a routing signal is validated.")
add_code("""queries = [
    ("definition", "What is sensible heat?"),
    ("definition", "What is latent heat?"),
    ("comparison", "How does sensible heat differ from latent heat?"),
    ("comparison", "Compare ideal and real gas properties."),
    ("procedure", "What is the iterative procedure for finding final temperature given enthalpy change?"),
    ("procedure", "How do you calculate final temperature from enthalpy change using the mean heat capacity relation?"),
    ("concept", "Why do ideal-gas internal energy, enthalpy, and heat capacities depend only on temperature?"),
    ("concept", "Explain the concept of mean heat capacity.")
]

from collections import defaultdict
grouped_results = defaultdict(lambda: defaultdict(list))

for q_type, q_text in queries:
    # Use a dummy response based on query text
    dummy_resp = q_text.replace("What", "This is").replace("How", "You can")
    h7_res = run_h7_experiment(text, q_text, dummy_resp, embedder=embedder, include_semantic=True)
    
    for method in methods.keys():
        if method in h7_res:
            grouped_results[q_type][method].append(h7_res[method]["scores"]["h7_composite"])

print(f"{'Query Type':<15}| {'Naive':<8}| {'Sentence':<9}| {'Recursive':<10}| {'Semantic':<8}")
print("-" * 55)
for q_type in grouped_results.keys():
    means = {m: np.mean(grouped_results[q_type][m]) for m in methods.keys()}
    print(f"{q_type:<15}| {means['naive']:<8.4f}| {means['sentence']:<9.4f}| {means['recursive']:<10.4f}| {means['semantic']:<8.4f}")
""")

add_markdown("# Section 8 — Findings\nSummary of what the numbers showed.\n\nF7: [fill after running]\nF8: [fill after running]\nF9: [fill after running]")

with open("experiments/stage1/stage1_geometry.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)
