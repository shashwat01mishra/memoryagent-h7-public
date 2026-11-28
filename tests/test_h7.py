import sys
sys.path.append('.')

import numpy as np
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk
from h7.embedder import Embedder
from h7.scorer import cosine_similarity, h7_score

# ── load document and query ──────────────────────────────────────────
with open('tests/sample.txt', 'r') as f:
    text = f.read()

query = "What is the iterative procedure for finding final temperature given enthalpy change?"

# simulated response — replace with real LLM output in Stage 3
response = """To find the final temperature given enthalpy change, an iterative 
procedure is used. First, make an initial guess for the final temperature. 
Second, substitute that guess into the mean heat capacity relation. 
Third, use the computed mean heat capacity to calculate an updated temperature. 
Repeat until the value converges within acceptable tolerance."""

# ── embed everything ─────────────────────────────────────────────────
embedder = Embedder()

query_vec    = embedder.embed([query])[0]
response_vec = embedder.embed([response])[0]

# ── chunk three ways ─────────────────────────────────────────────────
naive_chunks     = naive_chunk(text, chunk_size=200)
sentence_chunks  = sentence_chunk(text)
recursive_chunks = recursive_chunk(text, chunk_size=200, overlap=20)

# ── retrieve top-3 chunks per method (by cosine similarity to query) ─
def retrieve_top_k(query_vec, chunks, k=3):
    vecs = embedder.embed(chunks)
    scores = [(cosine_similarity(query_vec, v), c, v)
              for v, c in zip(vecs, chunks)]
    scores.sort(key=lambda x: x[0], reverse=True)
    top = scores[:k]
    print(f"\n  Top chunk: \"{top[0][1][:80]}...\"")
    return [s[2] for s in top]  # return vectors only

# ── compute H7 for each method ───────────────────────────────────────
print("\n" + "="*55)
print("H7 SCORES BY CHUNKING METHOD")
print("="*55)

for method_name, chunks in [
    ("Naive",     naive_chunks),
    ("Sentence",  sentence_chunks),
    ("Recursive", recursive_chunks)
]:
    print(f"\n── {method_name} ({len(chunks)} chunks) ──")
    top_k_vecs = retrieve_top_k(query_vec, chunks, k=3)
    score = h7_score(query_vec, top_k_vecs, response_vec)

    print(f"  Query  ↔ Chunks:    {score['qc_similarity']}")
    print(f"  Chunks ↔ Response:  {score['cr_similarity']}")
    print(f"  Query  ↔ Response:  {score['qr_similarity']}")
    print(f"  H7 Composite:       {score['h7_composite']}  ← the number that matters")

print("\n" + "="*55)