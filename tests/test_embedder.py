import sys
sys.path.append('.')

from h7.embedder import Embedder

embedder = Embedder()

texts = [
    "What is the iterative procedure for finding final temperature?",
    "To determine final temperature given enthalpy change, an iterative procedure is used.",
    "Purification through distillation involves latent heat of vaporization."
]

vecs = embedder.embed(texts)

print(f"Number of embeddings: {len(vecs)}")
print(f"Embedding dimension: {len(vecs[0])}")
print(f"First 5 values of vec[0]: {vecs[0][:5]}")