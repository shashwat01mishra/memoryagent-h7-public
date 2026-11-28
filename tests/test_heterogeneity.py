import sys
sys.path.append('.')

from h7.embedder import Embedder
from h7.chunkers import naive_chunk, sentence_chunk, recursive_chunk, semantic_chunk
from h7.scorer import document_heterogeneity

embedder = Embedder()

for name, path in [("CET notes", "tests/sample.txt"), ("Wikipedia", "tests/wiki_thermo.txt")]:
    with open(path) as f:
        text = f.read()

    het = document_heterogeneity(text, embedder)

    n_naive     = len(naive_chunk(text))
    n_sentence  = len(sentence_chunk(text))
    n_recursive = len(recursive_chunk(text))
    n_sem05     = len(semantic_chunk(text, embedder, threshold=0.5))
    n_sem07     = len(semantic_chunk(text, embedder, threshold=0.7))

    print(f"\n{'='*50}")
    print(f"DOCUMENT: {name}")
    print(f"{'='*50}")
    print(f"Local heterogeneity (consecutive):  {het['local_heterogeneity']}")
    print(f"Global heterogeneity (vs centroid): {het['global_heterogeneity']}")
    print(f"Max local distance:                 {het['max_local_distance']}")
    print(f"Min local distance:                 {het['min_local_distance']}")
    print(f"Sentences:                          {het['n_sentences']}")
    print(f"\nChunk counts:")
    print(f"  Naive:         {n_naive}")
    print(f"  Sentence:      {n_sentence}")
    print(f"  Recursive:     {n_recursive}")
    print(f"  Semantic(0.5): {n_sem05}")
    print(f"  Semantic(0.7): {n_sem07}")
    print(f"\nSemantic/Sentence ratio (0.5): {n_sem05/n_sentence:.2f}")
    print(f"Semantic/Sentence ratio (0.7): {n_sem07/n_sentence:.2f}")

# find the maximum distance sentence pair in CET notes
with open('tests/sample.txt') as f:
    cet_text = f.read()

from h7.chunkers import sentence_chunk
from h7.scorer import cosine_similarity

sentences = sentence_chunk(cet_text)
vecs = embedder.embed(sentences)

max_dist = 0
max_i = 0
for i in range(1, len(vecs)):
    dist = 1 - cosine_similarity(vecs[i-1], vecs[i])
    if dist > max_dist:
        max_dist = dist
        max_i = i

print(f"\nMax distance pair (distance={max_dist:.4f}):")
print(f"  BEFORE: [{max_i-1}] {sentences[max_i-1]}")
print(f"  AFTER:  [{max_i}]   {sentences[max_i]}")