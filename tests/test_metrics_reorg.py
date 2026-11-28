import sys
sys.path.append('.')

import numpy as np
from h7.scorer import cosine_similarity, h7_score
from metrics import (
    compute_h7,
    compute_qc,
    compute_cr,
    compute_qr,
    local_heterogeneity,
    global_heterogeneity,
    max_distance_pair,
    semantic_compressibility,
    semantic_compression_ratio,
    average,
    best_method,
    aggregate_by_query_type,
    aggregate_by_complexity,
    aggregate_query_type_by_complexity,
    rank_frequencies
)

# ── test vector math ──────────────────────────────────────────────────
query_vec = [1.0, 0.0, 0.0]
chunk_vecs = [[1.0, 0.1, 0.0], [0.9, -0.1, 0.0]]
response_vec = [1.0, 0.05, 0.0]

print("1. Testing H7 metrics...")
qc_legacy = h7_score(query_vec, chunk_vecs, response_vec)
assert compute_h7(query_vec, chunk_vecs, response_vec) == qc_legacy["h7_composite"]
assert compute_qc(query_vec, chunk_vecs) == qc_legacy["qc_similarity"]
assert compute_cr(chunk_vecs, response_vec) == qc_legacy["cr_similarity"]
assert compute_qr(query_vec, response_vec) == qc_legacy["qr_similarity"]
print("   -> H7 metrics match legacy!")

print("2. Testing Heterogeneity metrics...")
mock_vecs = [
    [1.0, 0.0, 0.0],
    [0.9, 0.1, 0.0],
    [0.8, 0.2, 0.0]
]
local_het = local_heterogeneity(mock_vecs)
global_het = global_heterogeneity(mock_vecs)

# compute legacy way:
legacy_local = sum([1 - cosine_similarity(mock_vecs[i-1], mock_vecs[i]) for i in range(1, len(mock_vecs))]) / 2
legacy_centroid = np.mean(mock_vecs, axis=0).tolist()
legacy_global = sum([1 - cosine_similarity(v, legacy_centroid) for v in mock_vecs]) / 3

assert abs(local_het - legacy_local) < 1e-4
assert abs(global_het - legacy_global) < 1e-4

mock_sentences = ["Sent A", "Sent B", "Sent C"]
max_pair = max_distance_pair(mock_sentences, mock_vecs)
assert max_pair["index_before"] == 1
assert max_pair["index_after"] == 2
print("   -> Heterogeneity metrics match legacy logic!")

print("3. Testing Semantic Compressibility metrics...")
assert semantic_compressibility(3, 10) == 0.3
assert semantic_compression_ratio(3, 10) == 0.7
print("   -> Compressibility metrics are correct!")

print("4. Testing Aggregation metrics...")
results = [
    {"query_type": "definition", "complexity": "single", "scores": {"naive": 0.5, "sentence": 0.6}, "ranking": [("sentence", 0.6), ("naive", 0.5)]},
    {"query_type": "definition", "complexity": "multi", "scores": {"naive": 0.4, "sentence": 0.5}, "ranking": [("sentence", 0.5), ("naive", 0.4)]},
    {"query_type": "procedure", "complexity": "multi", "scores": {"naive": 0.7, "sentence": 0.6}, "ranking": [("naive", 0.7), ("sentence", 0.6)]}
]

agg_type = aggregate_by_query_type(results)
assert agg_type["definition"]["naive"] == 0.45
assert agg_type["definition"]["sentence"] == 0.55

agg_complexity = aggregate_by_complexity(results)
assert agg_complexity["multi"]["naive"] == 0.55

agg_type_comp = aggregate_query_type_by_complexity(results)
assert agg_type_comp[("definition", "single")]["sentence"] == 0.6

freqs = rank_frequencies(results)
assert freqs["SENTENCE > NAIVE"] == 2
assert freqs["NAIVE > SENTENCE"] == 1

assert best_method({"naive": 0.5, "sentence": 0.8}) == "SENTENCE"
print("   -> Aggregation metrics are correct!")

print("\nALL TESTS PASSED SUCCESSFULLY!")
